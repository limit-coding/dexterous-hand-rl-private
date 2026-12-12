"""Fixed-palm GMH15 cube task for the upstream SimToolReal SAPG trainer.

The seven-input mode follows measured unloaded joint paths. Both control modes
use identical ideal position servos so their comparison isolates action coupling.
"""
import os
import itertools
import json
from pathlib import Path

import numpy as np
from isaacgym import gymapi, gymtorch
import torch

from isaacgymenvs.tasks.base.vec_task import VecTask
from isaacgymenvs.tasks.simtoolreal.utils import tolerance_curriculum
from isaacgymenvs.utils.torch_jit_utils import quat_apply, quat_mul
from isaacgymenvs.tasks.gmh15_cube_terms import (
    DENSE_DEFAULTS, axis_angle_quat, chordal_error, dense_reward_terms, geodesic_angle,
    signed_rotation_about, validate_goal_tolerances)

TERM_NAMES = ("rot_dense", "rot_progress", "success", "drop", "position",
              "action_rate", "joint_velocity")


class GMH15Cube(VecTask):
    def __init__(self, cfg, rl_device, sim_device, graphics_device_id, headless,
                 virtual_screen_capture=False, force_render=False):
        self.cfg = cfg
        self.control = cfg["env"]["control"]
        if self.control not in ("measured7", "independent15"):
            raise ValueError(self.control)
        env_cfg = cfg["env"]
        # Defaults reproduce the first-round task so saved configs evaluate unchanged.
        self.reward_mode = env_cfg.get("rewardMode", "legacy")
        self.goal_switch = env_cfg.get("goalSwitch", "pre_action")
        self.action_mode = env_cfg.get("actionMode", "delta")
        self.augmented_state = env_cfg.get("augmentedState", False)
        # proprio: Aero-style actor input (joints, motor targets, last action), no cube pose.
        self.obs_mode = env_cfg.get("obsMode", "full")
        self.spin_axis_list = list(env_cfg.get("spinAxis", [0, 0, 1]))
        for value, allowed in ((self.reward_mode, ("legacy", "dense", "spin")),
                               (self.obs_mode, ("full", "proprio")),
                               (self.goal_switch, ("pre_action", "immediate")),
                               (self.action_mode, ("delta", "residual"))):
            if value not in allowed:
                raise ValueError(f"{value} not in {allowed}")
        self.reward_weights = {k: float(env_cfg.get(k, v)) for k, v in DENSE_DEFAULTS.items()}
        self.hold_steps = env_cfg.get("holdSteps", 20)
        target_tolerance_degrees = env_cfg.get("targetToleranceDegrees", 10)
        if self.reward_mode == "dense":
            validate_goal_tolerances(env_cfg["targetDegrees"], target_tolerance_degrees,
                                     env_cfg.get("initialToleranceDegrees", target_tolerance_degrees),
                                     env_cfg.get("evalToleranceDegrees") or 0)
        cfg["env"]["numActions"] = 7 if self.control == "measured7" else 15
        num_acts = cfg["env"]["numActions"]
        # proprio = 15 joint positions + 7 motor targets + actions (current target offset) + last action.
        cfg["env"]["numObservations"] = 115 if self.obs_mode == "full" else 15 + 7 + 2 * num_acts
        # Critic always receives the full task observation plus privileged terms.
        cfg["env"]["numStates"] = 115 + 22 + (3 if self.augmented_state else 0)
        self.max_episode_length = cfg["env"]["episodeLength"]
        self.asset_dir = Path(os.environ["GMH15_PAD_ASSETS"]).resolve()
        self.control_data = json.loads((self.asset_dir / "control.json").read_text())
        super().__init__(cfg, rl_device, sim_device, graphics_device_id, headless,
                         virtual_screen_capture, force_render)
        self.root_states = gymtorch.wrap_tensor(
            self.gym.acquire_actor_root_state_tensor(self.sim)).view(self.num_envs, 2, 13)
        self.dof_states = gymtorch.wrap_tensor(
            self.gym.acquire_dof_state_tensor(self.sim)).view(self.num_envs, 15, 2)
        self.rigid_states = gymtorch.wrap_tensor(
            self.gym.acquire_rigid_body_state_tensor(self.sim)).view(self.num_envs, -1, 13)
        self.contact_forces = gymtorch.wrap_tensor(
            self.gym.acquire_net_contact_force_tensor(self.sim)).view(self.num_envs, -1, 3)
        self.lower = self.tensor(self.dof_props["lower"])
        self.upper = self.tensor(self.dof_props["upper"])
        self.canonical_names = [f"right_thumb_joint_{i}" for i in range(3)] + [
            f"right_{finger}_joint_{i}"
            for finger in ("index", "middle", "ring", "pinky") for i in range(3)]
        self.canonical_indices = torch.tensor(
            [self.dof_names.index(name) for name in self.canonical_names], device=self.device)
        self.inverse_indices = torch.argsort(self.canonical_indices)
        path = self.tensor(self.control_data["finger_path_degrees"])
        self.path_s, self.path_joints = path[:, 0].contiguous(), path[:, 1:] * np.pi / 180
        self.initial_closure = self.tensor(self.control_data["initial_closure"])
        self.initial_joints = self.closure_to_joints(self.initial_closure.unsqueeze(0))[0]
        self.cube_position = self.tensor(self.control_data["cube_position"])
        self.palm_position = self.tensor([0, 0, .22])
        self.keypoint_offsets = self.tensor(list(itertools.product((-.027, .027), repeat=3)))
        self.targets = self.initial_joints.repeat(self.num_envs, 1)
        self.motor_targets = self.initial_closure.repeat(self.num_envs, 1)
        self.actions = torch.zeros((self.num_envs, self.num_acts), device=self.device)
        self.goal_quat = torch.zeros((self.num_envs, 4), device=self.device)
        self.goal_position = self.cube_position.repeat(self.num_envs, 1)
        self.hold = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.successes = torch.zeros_like(self.hold)
        self.prev_episode_successes = torch.zeros_like(self.hold, dtype=torch.float32)
        self.initial_tolerance = np.deg2rad(cfg["env"].get("initialToleranceDegrees", 10))
        self.success_tolerance = self.initial_tolerance
        self.target_tolerance = np.deg2rad(target_tolerance_degrees)
        self.curriculum_steps = 0
        self.last_curriculum_update = 0
        self.closest_keypoint = torch.zeros(self.num_envs, device=self.device)
        self.goal_reset = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        zeros = torch.zeros(self.num_envs, device=self.device)
        self.angle_error = zeros.clone()
        self.prev_chord = zeros.clone()
        self.goal_axis = torch.zeros((self.num_envs, 3), device=self.device)
        self.spin_axis = torch.nn.functional.normalize(self.tensor(self.spin_axis_list), dim=0)
        # Optional fixed world axis for every goal: successive goals keep turning the cube
        # the same way (continuous rotation); dense reward and observations are unchanged.
        self.require_still = bool(cfg["env"].get("goalRequireStill", True))
        self.axis_spin_scale = float(cfg["env"].get("axisSpinScale", 0.0))
        goal_axis = cfg["env"].get("goalAxis")
        self.fixed_goal_axis = None if goal_axis is None else torch.nn.functional.normalize(
            self.tensor(list(goal_axis)), dim=0)
        self.spin_action_rate = float(cfg["env"].get("spinActionRateScale", 1.0))
        self.spin_drop = float(cfg["env"].get("spinDropPenalty", 100.0))
        self.control_dt = float(cfg["sim"]["dt"]) * int(cfg["env"]["controlFrequencyInv"])
        # Without these the policy learns to fling the cube: a free-flying cube spins fast,
        # and the drop penalty is smaller than the rotation earned on the way out.
        max_rate = cfg["env"].get("spinMaxRate")  # rad/s cap on the rewarded rotation rate
        self.spin_max_step = float("inf") if max_rate is None else float(max_rate) * self.control_dt
        self.spin_radius = float(cfg["env"].get("spinPositionRadius", float("inf")))  # m
        # Soft alternative to the hard radius: per-second cost per metre beyond a free radius.
        self.spin_position_scale = float(cfg["env"].get("spinPositionScale", 0.0))
        self.spin_position_free = float(cfg["env"].get("spinPositionFreeRadius", 0.01))
        scale = cfg["env"].get("residualScale", .25)
        scale = np.asarray(list(scale) if hasattr(scale, "__len__") else [scale], dtype=np.float32).reshape(-1)
        if scale.size == 1:
            scale = np.repeat(scale, self.num_acts)
        if scale.size != self.num_acts:
            raise ValueError(f"residualScale needs 1 or {self.num_acts} values, got {scale.size}")
        self.residual_scale = self.tensor(scale)
        self.prev_cube_quat = torch.zeros((self.num_envs, 4), device=self.device)
        self.prev_actions = torch.zeros_like(self.actions)
        # Per-env running sums, reported per finished episode by RLGPUAlgoObserver.
        self.episode_terms = {}
        self.refresh()
        self.reset_idx(torch.arange(self.num_envs, device=self.device))
        self.compute_observations()

    def tensor(self, value):
        return torch.tensor(np.asarray(value), dtype=torch.float32, device=self.device)

    def create_sim(self):
        self.sim_params.up_axis = gymapi.UP_AXIS_Z
        self.sim = super().create_sim(self.device_id, self.graphics_device_id,
                                     self.physics_engine, self.sim_params)
        plane = gymapi.PlaneParams()
        plane.normal = gymapi.Vec3(0, 0, 1)
        self.gym.add_ground(self.sim, plane)
        options = gymapi.AssetOptions()
        options.fix_base_link = True
        self.split_pads = os.environ.get("GMH15_PAD_SEPARATE") == "1"
        options.collapse_fixed_joints = not self.split_pads
        options.disable_gravity = False
        options.use_physx_armature = True
        options.armature = .0001
        options.thickness = .0001
        options.default_dof_drive_mode = gymapi.DOF_MODE_POS
        hand = self.gym.load_asset(self.sim, str(self.asset_dir), "gmh15.urdf", options)
        self.dof_names = self.gym.get_asset_dof_names(hand)
        if len(self.dof_names) != 15:
            raise RuntimeError(f"Expected 15 GMH15 hinges, got {self.dof_names}")
        names = self.gym.get_asset_rigid_body_names(hand)
        self.tip_indices = [names.index(f"right_{finger}_link_2")
                            for finger in ("thumb", "index", "middle", "ring", "pinky")]
        # One shared bit per adjacent pair suppresses exactly those pairs.
        # Fixed tactile/camera links have already been merged into their parent.
        filters = dict.fromkeys(names, 0)
        edges = []
        for finger in ("thumb", "index", "middle", "ring", "pinky"):
            chain = ["right_palm_link"] + [f"right_{finger}_link_{i}" for i in range(3)]
            edges.extend(zip(chain[:-1], chain[1:]))
        for bit, (a, b) in enumerate(edges):
            filters[a] |= 1 << bit
            filters[b] |= 1 << bit
        fingers = ("thumb","index","middle","ring","pinky")
        self.pad_indices = []
        if self.split_pads:
            fixed = {f"right_{f}_tactile_link_0": f"right_{f}_link_2" for f in fingers}
            fixed["right_index_camera_link_0"] = "right_palm_link"
            assert len(names)==22 and all(child in names for child in fixed), names
            for child,parent in fixed.items():
                filters[child] = filters[parent]
            self.pad_indices = [names.index(f"right_{f}_tactile_link_0") for f in fingers]
        else:
            assert len(names)==16, names
        self.pad_body_names = list(names)
        props = self.gym.get_asset_rigid_shape_properties(hand)
        ranges = self.gym.get_asset_rigid_body_shape_indices(hand)
        for name, shape_range in zip(names, ranges):
            for i in range(shape_range.start, shape_range.start + shape_range.count):
                props[i].filter = filters[name]
                props[i].friction = self.cfg["env"]["friction"]
                props[i].restitution = 0
                props[i].contact_offset = .0005
                props[i].rest_offset = 0
        self.gym.set_asset_rigid_shape_properties(hand, props)
        self.dof_props = self.gym.get_asset_dof_properties(hand)
        self.dof_props["driveMode"].fill(gymapi.DOF_MODE_POS)
        env_cfg = self.cfg["env"]
        self.dof_props["stiffness"].fill(float(env_cfg.get("jointStiffness", 5)))
        self.dof_props["damping"].fill(float(env_cfg.get("jointDamping", .08)))
        self.dof_props["effort"].fill(float(env_cfg.get("jointEffort", .35)))
        # Joint speed limit (rad/s). 20 is effectively unlimited: a finger blocked by the
        # cube and then released snaps back to its commanded angle at up to ~11 rad/s.
        self.dof_props["velocity"].fill(float(env_cfg.get("jointVelocityLimit", 20)))
        self.dof_props["armature"].fill(.0001)
        self.dof_props["friction"].fill(0)
        cube_options = gymapi.AssetOptions()
        cube_options.density = .12 / .054**3
        cube_options.thickness = .0001
        cube = self.gym.create_box(self.sim, .054, .054, .054, cube_options)
        from split import twin_asset
        from materials import material_route
        twin=twin_asset(self.gym,self.sim,cube_options)
        modes=np.load(os.environ['GMH15_PAIR_MODE'])
        assert modes.shape==(self.num_envs,) and np.all((modes>=0)&(modes<=3))
        cube_props = self.gym.get_asset_rigid_shape_properties(cube)
        cube_props[0].friction = self.cfg["env"]["friction"]
        cube_props[0].contact_offset = .0005
        cube_props[0].rest_offset = 0
        self.gym.set_asset_rigid_shape_properties(cube, cube_props)
        hand_pose = gymapi.Transform()
        hand_pose.p = gymapi.Vec3(0, 0, .22)
        hand_pose.r = gymapi.Quat(np.sqrt(.5), 0, 0, np.sqrt(.5))
        cube_pose = gymapi.Transform()
        center=np.array(self.control_data['cube_position'])
        offset_file=os.environ.get('GMH15_SPAWN_OFFSETS')
        self.spawn_offsets=np.load(offset_file) if offset_file else None
        if self.spawn_offsets is not None:
            assert self.spawn_offsets.shape==(self.num_envs,3)
        from anatomy import anatomical_groups as shape_groups
        from surface_friction import set_surface
        coefficients = np.load(os.environ['GMH15_FINGER_MATERIALS'])
        assert coefficients.shape == (self.num_envs, 7)
        selected_groups = shape_groups(names, ranges)
        cube_pose.p = gymapi.Vec3(*center)
        self.envs = []
        for i in range(self.num_envs):
            env = self.gym.create_env(self.sim, gymapi.Vec3(-.35, -.35, 0),
                                      gymapi.Vec3(.35, .35, .7), int(np.sqrt(self.num_envs)))
            hand_actor = self.gym.create_actor(env, hand, hand_pose, "gmh15", i, 0)
            for group, value in zip(selected_groups, coefficients[i]):
                set_surface(self.gym, env, hand_actor, group, float(value))
            self.gym.set_actor_dof_properties(env, hand_actor, self.dof_props)
            if self.spawn_offsets is not None:
                cube_pose.p=gymapi.Vec3(*(center+self.spawn_offsets[i]))
            actor=self.gym.create_actor(env,twin,cube_pose,'cube',i,0)
            material_route(self.gym,env,hand_actor,actor,selected_groups[0],int(modes[i]))
            self.envs.append(env)
        print("GMH15_DOF_ORDER", self.dof_names, flush=True)

    def refresh(self):
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_dof_state_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        self.gym.refresh_net_contact_force_tensor(self.sim)

    def closure_to_joints(self, closure):
        index = torch.searchsorted(self.path_s, closure[:, :4].contiguous()).clamp(1, len(self.path_s)-1)
        fraction = (closure[:, :4] - self.path_s[index-1]) / (self.path_s[index] - self.path_s[index-1])
        fingers = self.path_joints[index-1] + fraction[..., None] * (self.path_joints[index] - self.path_joints[index-1])
        thumb = closure[:, 4:] * self.upper[self.canonical_indices[:3]]
        canonical = torch.cat((thumb, fingers.flatten(1)), dim=-1)
        return canonical[:, self.inverse_indices]

    def sample_goal(self, ids, axis=None, degrees=None):
        """Goal = current orientation rotated about a world axis (random by default)."""
        if len(ids) == 0:
            return
        if axis is None and self.fixed_goal_axis is not None:
            axis = self.fixed_goal_axis.expand(len(ids), 3)
        if axis is None:
            axis = torch.randn((len(ids), 3), device=self.device)
        axis = torch.nn.functional.normalize(axis, dim=-1)
        degrees = self.cfg["env"]["targetDegrees"] if degrees is None else degrees
        delta = axis_angle_quat(axis, np.deg2rad(degrees))
        current = self.root_states[ids, 1, 3:7]
        self.goal_quat[ids] = quat_mul(delta, current)
        self.goal_axis[ids] = self.spin_axis if self.reward_mode == "spin" else axis
        self.goal_position[ids] = self.cube_position
        self.hold[ids] = 0
        self.goal_reset[ids] = False
        self.closest_keypoint[ids] = self.keypoint_distance()[ids]
        self.prev_chord[ids] = chordal_error(current, self.goal_quat[ids])
        self.angle_error[ids] = geodesic_angle(current, self.goal_quat[ids])

    def reset_idx(self, ids):
        if len(ids) == 0:
            return
        self.root_states[ids, 1] = 0
        # Isaac Gym tensors use environment-local coordinates for this backend.
        self.root_states[ids, 1, :3] = self.cube_position
        jitter=(torch.rand((len(ids),3),device=self.device)*2-1)*.0005
        if self.spawn_offsets is None:
            self.root_states[ids,1,:3]+=jitter
        else:
            offsets=torch.as_tensor(self.spawn_offsets,dtype=self.root_states.dtype,device=self.device)
            self.root_states[ids,1,:3]+=offsets[ids]
        self.root_states[ids, 1, 6] = 1
        self.dof_states[ids, :, 0] = self.initial_joints
        self.dof_states[ids, :, 1] = 0
        self.targets[ids] = self.initial_joints
        self.motor_targets[ids] = self.initial_closure
        self.actions[ids] = 0
        self.prev_actions[ids] = 0
        self.prev_cube_quat[ids] = self.root_states[ids, 1, 3:7]
        cube_ids = (2*ids + 1).to(torch.int32)
        hand_ids = (2*ids).to(torch.int32)
        self.gym.set_actor_root_state_tensor_indexed(self.sim, gymtorch.unwrap_tensor(self.root_states),
                                                    gymtorch.unwrap_tensor(cube_ids), len(ids))
        self.gym.set_dof_state_tensor_indexed(self.sim, gymtorch.unwrap_tensor(self.dof_states),
                                             gymtorch.unwrap_tensor(hand_ids), len(ids))
        self.gym.set_dof_position_target_tensor(self.sim, gymtorch.unwrap_tensor(self.targets))
        self.progress_buf[ids] = 0
        self.reset_buf[ids] = 0
        self.prev_episode_successes[ids] = self.successes[ids].float()
        self.successes[ids] = 0
        self.sample_goal(ids)

    def keypoints(self, quaternion, position):
        quats = quaternion[:, None, :].expand(-1, 8, -1).reshape(-1, 4)
        offsets = self.keypoint_offsets[None].expand(self.num_envs, -1, -1).reshape(-1, 3)
        return quat_apply(quats, offsets).view(self.num_envs, 8, 3) + position[:, None, :]

    def keypoint_distance(self):
        actual = self.keypoints(self.root_states[:, 1, 3:7], self.root_states[:, 1, :3])
        goal = self.keypoints(self.goal_quat, self.goal_position)
        return (actual-goal).norm(dim=-1).max(dim=-1).values

    def pre_physics_step(self, actions, joint_pos_targets=None):
        self.reset_idx(self.reset_buf.nonzero(as_tuple=True)[0])
        # Legacy timing: the action for this step was computed against the finished goal.
        if self.goal_switch == "pre_action":
            self.sample_goal(self.goal_reset.nonzero(as_tuple=True)[0])
        self.prev_actions[:] = self.actions
        self.actions[:] = actions
        delta = self.cfg["env"]["actionDelta"]
        span = self.upper - self.lower
        if self.action_mode == "residual":
            # Bounded offset around the validated grasp, rate-limited per control step.
            scale = self.residual_scale
            if self.control == "measured7":
                goal = (self.initial_closure + scale * actions).clamp(0, 1)
                self.motor_targets = self.motor_targets + (goal - self.motor_targets).clamp(-delta, delta)
                self.targets[:] = self.closure_to_joints(self.motor_targets)
            else:
                goal = torch.maximum(self.lower, torch.minimum(self.upper,
                    self.initial_joints + scale * actions * span))
                self.targets[:] = self.targets + (goal - self.targets).clamp(-delta * span, delta * span)
        elif self.control == "measured7":
            self.motor_targets = (self.motor_targets + delta * actions).clamp(0, 1)
            self.targets[:] = self.closure_to_joints(self.motor_targets)
        else:
            self.targets[:] = torch.maximum(self.lower, torch.minimum(self.upper,
                self.targets + delta * actions * span))
        self.gym.set_dof_position_target_tensor(self.sim, gymtorch.unwrap_tensor(self.targets))

    def post_physics_step(self):
        self.progress_buf += 1
        self.curriculum_steps += 1
        evaluation_tolerance = self.cfg["env"].get("evalToleranceDegrees")
        if evaluation_tolerance is not None:
            self.success_tolerance = np.deg2rad(evaluation_tolerance)
        elif self.initial_tolerance > self.target_tolerance:
            self.success_tolerance, self.last_curriculum_update = tolerance_curriculum(
                self.last_curriculum_update, self.curriculum_steps,
                self.cfg["env"].get("toleranceCurriculumInterval", 500),
                self.prev_episode_successes, self.success_tolerance,
                self.initial_tolerance, self.target_tolerance, .9,
            )
        self.refresh()
        cube = self.root_states[:, 1]
        position = cube[:, :3]
        distance = (position-self.cube_position).norm(dim=-1)
        valid = torch.isfinite(cube).all(dim=-1) & torch.isfinite(self.dof_states).flatten(1).all(dim=-1)
        drop = (distance > .11) | (position[:, 2] < .18) | ~valid
        quat = cube[:, 3:7]
        self.angle_error = geodesic_angle(quat, self.goal_quat)
        chord = chordal_error(quat, self.goal_quat)
        still = (cube[:, 10:13].norm(dim=-1) < 1) | (not self.require_still)
        near = (self.angle_error < self.success_tolerance) & still & ~drop
        self.hold[:] = torch.where(near, self.hold+1, 0)
        reached = self.hold >= self.hold_steps
        self.successes += reached
        self.goal_reset[:] = reached
        keypoint_error = self.keypoint_distance()
        improvement = (self.closest_keypoint-keypoint_error).clamp_min(0)
        self.closest_keypoint[:] = torch.minimum(self.closest_keypoint, keypoint_error)
        joint_velocity = self.dof_states[:, :, 1]
        # Real rotation about the goal/spin axis from adjacent orientations.
        rotation_toward_goal = signed_rotation_about(self.prev_cube_quat, quat, self.goal_axis)
        if self.reward_mode == "spin":
            # Aero Hand Open rotate_z recipe: angular velocity about a fixed axis,
            # action-rate cost and a termination penalty, all scaled by the control dt.
            dt = self.control_dt
            # Aero rewards instantaneous angular velocity; sampled PhysX velocities
            # disagree with the real motion under contact chatter, so the rotation
            # increment (= dt * mean angular velocity over the step) is used instead.
            # Rewarded rotation is capped per step and only counts while the cube stays
            # near its grasp position (so a thrown, free-spinning cube earns nothing).
            spin = rotation_toward_goal.nan_to_num().clamp(-self.spin_max_step, self.spin_max_step)
            spin = torch.where(distance < self.spin_radius, spin, torch.zeros_like(spin))
            terms = {"spin": spin,
                     "action_rate": -dt * self.spin_action_rate * (self.actions - self.prev_actions).square().sum(-1),
                     "drop": -dt * self.spin_drop * drop.float()}
            if self.spin_position_scale > 0:
                terms["position"] = -dt * self.spin_position_scale * (
                    distance - self.spin_position_free).clamp_min(0)
        elif self.reward_mode == "legacy":
            # Upstream best-so-far keypoint progress and sparse consecutive-goal bonus.
            terms = {"keypoint_progress": 200 * improvement, "success": 1000 * reached.float(),
                     "drop": -50 * drop.float(),
                     "joint_velocity": -.003 * joint_velocity.square().sum(-1)}
        else:
            terms = dense_reward_terms(self.angle_error, chord, self.prev_chord, distance,
                                       reached, drop, self.actions, self.prev_actions,
                                       joint_velocity, self.reward_weights)
            if self.axis_spin_scale > 0:
                spin = rotation_toward_goal.nan_to_num().clamp(-self.spin_max_step, self.spin_max_step)
                spin = torch.where(distance < self.spin_radius, spin, torch.zeros_like(spin))
                terms["axis_spin"] = self.axis_spin_scale * spin
        terms = {k: torch.where(valid, v, torch.zeros_like(v)).nan_to_num() for k, v in terms.items()}
        self.rew_buf[:] = sum(terms.values())
        self.rew_buf[:] = torch.where(valid, self.rew_buf, -50)
        self.prev_chord[:] = chord
        self.reset_buf[:] = drop | (self.progress_buf >= self.max_episode_length-1)

        # Diagnostics: true rotation from adjacent quaternions, contacts, actuator limits.
        step_rotation = geodesic_angle(self.prev_cube_quat, quat)
        self.prev_cube_quat[:] = quat
        tip_contacts = (self.contact_forces[:, self.tip_indices].norm(dim=-1) > .05).float().sum(-1)
        if self.control == "measured7":
            at_limit = ((self.motor_targets <= 1e-4) | (self.motor_targets >= 1-1e-4)).float().mean(-1)
        else:
            at_limit = ((self.targets <= self.lower+1e-4) | (self.targets >= self.upper-1e-4)).float().mean(-1)
        diagnostics = dict(terms)
        diagnostics.update({
            "reward_total": self.rew_buf.clone(),
            "rotation_toward_goal_deg": torch.rad2deg(rotation_toward_goal).nan_to_num(),
            "rotation_traveled_deg": torch.rad2deg(step_rotation).nan_to_num(),
            "angvel_integral_deg": torch.rad2deg(
                self.control_dt * (cube[:, 10:13] * self.goal_axis).sum(-1)).nan_to_num(),
            "tip_contacts_mean": tip_contacts / self.max_episode_length,
            "actuator_at_limit_fraction": at_limit / self.max_episode_length,
            "goals_reached": reached.float(),
        })
        self.extras = {"successes": self.successes.float(), "drop": drop.float(),
                       "reached": reached.float(), "invalid": (~valid).float(),
                       "angle_error": self.angle_error.clone(),
                       "rotation_toward_goal": rotation_toward_goal,
                       "episode_cumulative": diagnostics,
                       "scalars": {"tolerance_degrees": float(np.rad2deg(self.success_tolerance))}}
        if self.goal_switch == "immediate":
            # Switch before the next observation so no action is spent on a finished goal.
            done_ids = reached.nonzero(as_tuple=True)[0]
            if len(done_ids):
                self.extras["completed_goal_error"] = self.angle_error[done_ids].clone()
                self.sample_goal(done_ids)
        self.compute_observations()

    def get_env_state(self):
        return {"success_tolerance": self.success_tolerance,
                "curriculum_steps": self.curriculum_steps,
                "last_curriculum_update": self.last_curriculum_update,
                "prev_episode_successes": self.prev_episode_successes}

    def set_env_state(self, state):
        if state is None:
            return
        self.success_tolerance = state["success_tolerance"]
        self.curriculum_steps = state["curriculum_steps"]
        self.last_curriculum_update = state["last_curriculum_update"]
        self.prev_episode_successes[:] = state["prev_episode_successes"].to(self.device)

    def compute_observations(self):
        cube = self.root_states[:, 1]
        position = cube[:, :3]
        actual = self.keypoints(cube[:, 3:7], position)
        goal = self.keypoints(self.goal_quat, self.goal_position)
        tips = self.rigid_states[:, self.tip_indices, :3] - self.palm_position
        joint_pos = 2*(self.dof_states[:, :, 0]-self.lower)/(self.upper-self.lower)-1
        full = torch.cat((
            joint_pos,
            self.dof_states[:, :, 1] * .1,
            2*(self.targets-self.lower)/(self.upper-self.lower)-1,
            cube[:, 3:7], tips.flatten(1),
            (actual-self.palm_position).flatten(1), (actual-goal).flatten(1),
            torch.full((self.num_envs, 3), .054, device=self.device),
        ), dim=-1)
        full = torch.nan_to_num(full).clamp(-10, 10)
        if self.obs_mode == "full":
            self.obs_buf[:] = full
        else:
            self.obs_buf[:] = torch.cat((joint_pos, 2*self.motor_targets-1, self.actions,
                                         self.prev_actions), dim=-1).nan_to_num().clamp(-10, 10)
        state = [full, cube[:, 7:13],
                 self.contact_forces[:, self.tip_indices].flatten(1) * .1,
                 self.progress_buf[:, None] / self.max_episode_length]
        if self.augmented_state:
            # Quantities the return depends on but the critic could not otherwise see.
            state += [self.hold[:, None].float() / self.hold_steps,
                      self.angle_error[:, None],
                      torch.full((self.num_envs, 1), float(self.success_tolerance), device=self.device)]
        self.states_buf[:] = torch.cat(state, dim=-1).nan_to_num().clamp(-10, 10)
