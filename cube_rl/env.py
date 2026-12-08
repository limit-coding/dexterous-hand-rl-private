"""Batched pose-goal task, with explicit pre-reset terminal observations."""
import copy
from dataclasses import dataclass, field

import mujoco
import numpy as np
import torch

from bare_hand_teleop.opt_retarget import FINGER_PATHS
from .scene import SceneConfig, build, measured_joints


@dataclass
class EnvConfig:
    scene: dict = field(default_factory=dict)
    num_envs: int = 512
    device: str = "cuda:0"
    backend: str = "warp"
    seed: int = 0
    control_dt: float = 0.02
    episode_seconds: float = 10.0
    target_degrees: float = 45.0
    goal_mode: str = "random"
    tolerance_degrees: float = 10.0
    hold_seconds: float = 0.4
    action_delta: float = 0.025
    cube_position: tuple = (0.0, 0.145, 0.270)
    initial_closure: tuple = (0.05, 0.05, 0.05, 0.05, 0.7, 0.5, 0.4)
    reset_noise_m: float = 0.002
    position_limit_m: float = 0.11


def quat_mul(a, b):
    aw, av = a[..., :1], a[..., 1:]
    bw, bv = b[..., :1], b[..., 1:]
    return torch.cat((aw * bw - (av * bv).sum(-1, keepdim=True),
                      aw * bv + bw * av + torch.cross(av, bv, dim=-1)), -1)


def angle_error(goal, actual):
    dot = (torch.nn.functional.normalize(goal, dim=-1) *
           torch.nn.functional.normalize(actual, dim=-1)).sum(-1).abs()
    return 2 * torch.acos(dot.clamp(0, 1))


class NativeBatch:
    """Small native reference used for smoke tests and sim-to-sim evaluation."""
    def __init__(self, model, count, decimation, *, varying_friction=False):
        self.model = model
        self.models = [copy.copy(model) for _ in range(count)] if varying_friction else [model] * count
        self.data = [mujoco.MjData(m) for m in self.models]
        self.decimation = decimation
        self.qpos = torch.zeros(count, model.nq)
        self.qvel = torch.zeros(count, model.nv)
        self.ctrl = torch.zeros(count, model.nu)

    def reset(self, ids):
        for index in ids.tolist():
            mujoco.mj_resetData(self.models[index], self.data[index])
            self.qpos[index] = torch.from_numpy(self.data[index].qpos.copy())
            self.qvel[index] = 0

    def step(self):
        for index, data in enumerate(self.data):
            data.qpos[:] = self.qpos[index].numpy()
            data.qvel[:] = self.qvel[index].numpy()
            data.ctrl[:] = self.ctrl[index].numpy()
            mujoco.mj_step(self.models[index], data, nstep=self.decimation)
            self.qpos[index] = torch.from_numpy(data.qpos.copy())
            self.qvel[index] = torch.from_numpy(data.qvel.copy())

    def set_sliding_friction(self, ids, values):
        for index, friction in zip(ids.tolist(), values.numpy(), strict=True):
            self.models[index].geom_friction[:, 0] = friction


class CubeEnv:
    def __init__(self, config: EnvConfig, *, varying_friction=False):
        self.config = config
        self.scene_config = SceneConfig(**config.scene)
        self.model = build(self.scene_config)
        self.device = torch.device(config.device)
        self.count = config.num_envs
        self.generator = torch.Generator(device=self.device).manual_seed(config.seed)
        steps = round(config.control_dt / self.scene_config.timestep)
        if not np.isclose(steps * self.scene_config.timestep, config.control_dt):
            raise ValueError("control_dt must be an integer multiple of timestep")
        if config.backend == "cpu":
            if self.device.type != "cpu":
                raise ValueError("Native reference requires device=cpu")
            self.sim = NativeBatch(self.model, self.count, steps, varying_friction=varying_friction)
        elif config.backend == "warp":
            from .gpu import BatchSim
            self.sim = BatchSim(self.model, self.count, config.device, steps,
                                nconmax=128, njmax=512, varying_friction=varying_friction)
        else:
            raise ValueError(f"Unknown backend {config.backend}")
        self.control = self.scene_config.control
        self.action_dim = 15 if self.control == "independent15" else 7
        self.joint_ranges = self.tensor(self.model.jnt_range[:15])
        self.actuator_ranges = self.tensor(self.model.actuator_ctrlrange)
        path = FINGER_PATHS["measured"]
        self.path = self.tensor(np.deg2rad(path[:, 1:]))
        self.path_s = self.tensor(path[:, 0])
        self.target = self.tensor(np.zeros((self.count, self.action_dim)))
        self.last_action = torch.zeros_like(self.target)
        self.goal = self.tensor(np.tile([1, 0, 0, 0], (self.count, 1)))
        self.age = torch.zeros(self.count, device=self.device, dtype=torch.long)
        self.hold = torch.zeros_like(self.age)
        self.goals = torch.zeros_like(self.age)
        self.returns = torch.zeros(self.count, device=self.device)
        self.all_ids = torch.arange(self.count, device=self.device)
        self.reset(self.all_ids)
        self.obs_dim = self.observe().shape[-1]

    def tensor(self, data):
        return torch.tensor(np.asarray(data), dtype=torch.float32, device=self.device)

    def random(self, *shape):
        return torch.rand(*shape, generator=self.generator, device=self.device)

    def joint_targets(self):
        if self.control == "measured7":
            closure = self.target[:, :4].contiguous()
            index = torch.searchsorted(self.path_s, closure).clamp(1, len(self.path_s) - 1)
            fraction = ((closure - self.path_s[index - 1]) /
                        (self.path_s[index] - self.path_s[index - 1]))
            fingers = self.path[index - 1] + fraction[..., None] * (self.path[index] - self.path[index - 1])
            thumb = self.target[:, 4:] * self.joint_ranges[:3, 1]
            return torch.cat((thumb, fingers.flatten(1)), -1)
        return self.actuator_ranges[:, 0] + self.target * (
            self.actuator_ranges[:, 1] - self.actuator_ranges[:, 0])

    def sample_goals(self, ids):
        count = len(ids)
        if not count:
            return
        if self.config.goal_mode == "x":
            axes = torch.zeros(count, 3, device=self.device)
            axes[:, 0] = -1
        elif self.config.goal_mode == "random":
            axes = torch.randn(count, 3, generator=self.generator, device=self.device)
            axes = torch.nn.functional.normalize(axes, dim=-1)
        else:
            raise ValueError("goal_mode must be x or random")
        half_angle = np.deg2rad(self.config.target_degrees) / 2
        delta = torch.cat((torch.full((count, 1), np.cos(half_angle), device=self.device),
                           axes * np.sin(half_angle)), -1)
        self.goal[ids] = quat_mul(delta, self.sim.qpos[ids, 18:22])
        self.hold[ids] = 0

    def reset(self, ids):
        if not len(ids):
            return
        self.sim.reset(ids)
        pose = measured_joints(self.config.initial_closure)
        self.sim.qpos[ids, :15] = self.tensor(pose)
        self.sim.qpos[ids, 15:18] = self.tensor(self.config.cube_position) + (
            self.random(len(ids), 3) * 2 - 1) * self.config.reset_noise_m
        self.sim.qpos[ids, 18:22] = self.tensor([1, 0, 0, 0])
        if self.control == "measured7":
            self.target[ids] = self.tensor(self.config.initial_closure)
        elif self.control == "independent15":
            self.target[ids] = self.tensor(pose) / self.joint_ranges[:, 1]
        else:
            finger = pose[3:].reshape(4, 3)
            target = np.r_[finger[:, 0] + 0.312909029 * finger[:, 1], pose[:3]]
            self.target[ids] = self.tensor(target) / self.actuator_ranges[:, 1]
            self.sim.qpos[ids, 5:15:3] = self.sim.qpos[ids, 4:15:3] * self.scene_config.dip_ratio
        self.sim.ctrl[ids] = self.joint_targets()[ids]
        self.last_action[ids] = 0
        self.age[ids] = 0
        self.goals[ids] = 0
        self.returns[ids] = 0
        self.sample_goals(ids)

    def observe(self):
        position = (self.sim.qpos[:, 15:18] - self.tensor(self.config.cube_position)) * 10
        quaternion = self.sim.qpos[:, 18:22]
        conjugate = quaternion * self.tensor([1, -1, -1, -1])
        error = quat_mul(self.goal, conjugate)
        error = torch.where(error[:, :1] < 0, -error, error)
        return torch.cat((2 * self.sim.qpos[:, :15] / self.joint_ranges[:, 1] - 1,
                          self.sim.qvel[:, :15].clamp(-20, 20) * 0.1,
                          position, quaternion, self.sim.qvel[:, 15:].clamp(-20, 20) * 0.1,
                          error, self.target, self.last_action), -1)

    @torch.no_grad()
    def step(self, action):
        config = self.config
        previous_error = angle_error(self.goal, self.sim.qpos[:, 18:22])
        action = action.clamp(-1, 1)
        self.target = (self.target + config.action_delta * action).clamp(0, 1)
        self.sim.ctrl[:] = self.joint_targets()
        self.sim.step()
        state_valid = torch.isfinite(self.sim.qpos).all(-1) & torch.isfinite(self.sim.qvel).all(-1)
        error = angle_error(self.goal, self.sim.qpos[:, 18:22])
        distance = (self.sim.qpos[:, 15:18] - self.tensor(config.cube_position)).norm(dim=-1)
        drop = (distance > config.position_limit_m) | (self.sim.qpos[:, 17] < 0.18) | ~state_valid
        stable = (self.sim.qvel[:, 18:21].norm(dim=-1) < 1.0)
        close = (error < np.deg2rad(config.tolerance_degrees)) & stable & ~drop
        self.hold = torch.where(close, self.hold + 1, 0)
        reached = self.hold >= round(config.hold_seconds / config.control_dt)
        self.goals += reached
        self.age += 1
        reward = (4 * (previous_error - error) + 0.02 * torch.exp(-3 * error)
                  + 5 * reached - 5 * drop - 0.002 * action.square().mean(-1)
                  - 0.1 * (distance - 0.04).clamp_min(0))
        reward = torch.where(state_valid, reward, -5.0)
        self.returns += reward
        self.last_action = action
        timeout = (self.age >= round(config.episode_seconds / config.control_dt)) & ~drop
        done = drop | timeout
        # Goal changes are continuing transitions, so terminal observations include them.
        self.sample_goals((reached & ~done).nonzero(as_tuple=True)[0])
        terminal_obs = self.observe().clone()
        info = {"drop": drop, "timeout": timeout, "error": error,
                "reached": reached, "goals": self.goals.clone(),
                "return": self.returns.clone(), "age": self.age.clone(),
                "invalid": ~state_valid, "terminal_observation": terminal_obs}
        self.reset(done.nonzero(as_tuple=True)[0])
        return self.observe(), reward, done, info
