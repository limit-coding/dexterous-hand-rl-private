"""Fixed-palm GMH15 cube task for the upstream SimToolReal SAPG trainer.

The seven-input mode follows measured unloaded joint paths. Both control modes
use identical ideal position servos so their comparison isolates action coupling.
"""
import itertools
import json
from pathlib import Path

import numpy as np
from isaacgym import gymapi, gymtorch
import torch

from isaacgymenvs.tasks.base.vec_task import VecTask
from isaacgymenvs.tasks.simtoolreal.utils import tolerance_curriculum
from isaacgymenvs.utils.torch_jit_utils import quat_apply, quat_mul


class GMH15Cube(VecTask):
    def __init__(self, cfg, rl_device, sim_device, graphics_device_id, headless,
                 virtual_screen_capture=False, force_render=False):
        self.cfg = cfg
        self.control = cfg["env"]["control"]
        if self.control not in ("measured7", "independent15"):
            raise ValueError(self.control)
        cfg["env"]["numActions"] = 7 if self.control == "measured7" else 15
        cfg["env"]["numObservations"] = 115
        cfg["env"]["numStates"] = 137
        self.max_episode_length = cfg["env"]["episodeLength"]
        self.asset_dir = Path(__file__).resolve().parents[2] / "assets/gmh15"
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
        self.target_tolerance = np.deg2rad(10)
        self.curriculum_steps = 0
        self.last_curriculum_update = 0
        self.closest_keypoint = torch.zeros(self.num_envs, device=self.device)
        self.goal_reset = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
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
        options.collapse_fixed_joints = True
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
        self.dof_props["stiffness"].fill(5)
        self.dof_props["damping"].fill(.08)
        self.dof_props["effort"].fill(.35)
        self.dof_props["velocity"].fill(20)
        self.dof_props["armature"].fill(.0001)
        self.dof_props["friction"].fill(0)
        cube_options = gymapi.AssetOptions()
        cube_options.density = .12 / .054**3
        cube_options.thickness = .0001
        cube = self.gym.create_box(self.sim, .054, .054, .054, cube_options)
        cube_props = self.gym.get_asset_rigid_shape_properties(cube)
        cube_props[0].friction = self.cfg["env"]["friction"]
        cube_props[0].contact_offset = .0005
        cube_props[0].rest_offset = 0
        self.gym.set_asset_rigid_shape_properties(cube, cube_props)
        hand_pose = gymapi.Transform()
        hand_pose.p = gymapi.Vec3(0, 0, .22)
        hand_pose.r = gymapi.Quat(np.sqrt(.5), 0, 0, np.sqrt(.5))
        cube_pose = gymapi.Transform()
        cube_pose.p = gymapi.Vec3(*self.control_data["cube_position"])
        self.envs = []
        for i in range(self.num_envs):
            env = self.gym.create_env(self.sim, gymapi.Vec3(-.35, -.35, 0),
                                      gymapi.Vec3(.35, .35, .7), int(np.sqrt(self.num_envs)))
            hand_actor = self.gym.create_actor(env, hand, hand_pose, "gmh15", i, 0)
            self.gym.set_actor_dof_properties(env, hand_actor, self.dof_props)
            self.gym.create_actor(env, cube, cube_pose, "cube", i, 0)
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

    def sample_goal(self, ids):
        if len(ids) == 0:
            return
        axis = torch.nn.functional.normalize(torch.randn((len(ids), 3), device=self.device), dim=-1)
        angle = np.deg2rad(self.cfg["env"]["targetDegrees"]) / 2
        delta = torch.cat((axis * np.sin(angle), torch.full((len(ids), 1), np.cos(angle), device=self.device)), dim=-1)
        self.goal_quat[ids] = quat_mul(delta, self.root_states[ids, 1, 3:7])
        self.goal_position[ids] = self.cube_position
        self.hold[ids] = 0
        self.goal_reset[ids] = False
        self.closest_keypoint[ids] = self.keypoint_distance()[ids]

    def reset_idx(self, ids):
        if len(ids) == 0:
            return
        self.root_states[ids, 1] = 0
        # Isaac Gym tensors use environment-local coordinates for this backend.
        self.root_states[ids, 1, :3] = self.cube_position
        self.root_states[ids, 1, :3] += (torch.rand((len(ids), 3), device=self.device) * 2-1) * .0005
        self.root_states[ids, 1, 6] = 1
        self.dof_states[ids, :, 0] = self.initial_joints
        self.dof_states[ids, :, 1] = 0
        self.targets[ids] = self.initial_joints
        self.motor_targets[ids] = self.initial_closure
        self.actions[ids] = 0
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
        self.sample_goal(self.goal_reset.nonzero(as_tuple=True)[0])
        self.actions[:] = actions
        delta = self.cfg["env"]["actionDelta"]
        if self.control == "measured7":
            self.motor_targets = (self.motor_targets + delta * actions).clamp(0, 1)
            self.targets[:] = self.closure_to_joints(self.motor_targets)
        else:
            self.targets[:] = torch.maximum(self.lower, torch.minimum(self.upper,
                self.targets + delta * actions * (self.upper-self.lower)))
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
        dot = (cube[:, 3:7] * self.goal_quat).sum(-1).abs().clamp(0, 1)
        self.angle_error = 2 * torch.acos(dot)
        near = (self.angle_error < self.success_tolerance) & (cube[:, 10:13].norm(dim=-1) < 1) & ~drop
        self.hold[:] = torch.where(near, self.hold+1, 0)
        reached = self.hold >= 20
        self.successes += reached
        self.goal_reset[:] = reached
        keypoint_error = self.keypoint_distance()
        improvement = (self.closest_keypoint-keypoint_error).clamp_min(0)
        self.closest_keypoint[:] = torch.minimum(self.closest_keypoint, keypoint_error)
        # Upstream best-so-far keypoint progress and sparse consecutive-goal bonus.
        self.rew_buf[:] = 200 * improvement + 1000 * reached - 50 * drop
        self.rew_buf -= .003 * self.dof_states[:, :, 1].square().sum(-1)
        self.rew_buf[:] = torch.where(valid, self.rew_buf, -50)
        self.reset_buf[:] = drop | (self.progress_buf >= self.max_episode_length-1)
        self.extras = {"successes": self.successes.float(), "drop": drop.float(),
                       "reached": reached.float(), "invalid": (~valid).float(),
                       "angle_error": self.angle_error,
                       "scalars": {"tolerance_degrees": float(np.rad2deg(self.success_tolerance))}}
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
        obs = torch.cat((
            2*(self.dof_states[:, :, 0]-self.lower)/(self.upper-self.lower)-1,
            self.dof_states[:, :, 1] * .1,
            2*(self.targets-self.lower)/(self.upper-self.lower)-1,
            cube[:, 3:7], tips.flatten(1),
            (actual-self.palm_position).flatten(1), (actual-goal).flatten(1),
            torch.full((self.num_envs, 3), .054, device=self.device),
        ), dim=-1)
        self.obs_buf[:] = torch.nan_to_num(obs).clamp(-10, 10)
        self.states_buf[:] = torch.cat((self.obs_buf, cube[:, 7:13],
            self.contact_forces[:, self.tip_indices].flatten(1) * .1,
            self.progress_buf[:, None] / self.max_episode_length), dim=-1).nan_to_num().clamp(-10, 10)
