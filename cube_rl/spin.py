"""Aero-style continuous rotation with a seven-channel GMH15 actor."""
from dataclasses import dataclass
import math

import torch

from .env import CubeEnv, EnvConfig, quat_mul


@dataclass
class SpinConfig(EnvConfig):
    spin_axis: tuple = (1.0, 0.0, 0.0)
    residual_scale: tuple = (0.20, 0.20, 0.24, 0.24, 0.20, 0.24, 0.20)
    settle_seconds: float = 0.4
    orientation_jitter_rad: float = 0.14
    action_gain_jitter: float = 0.12
    delay_probability: float = 0.35
    encoder_noise: float = 0.005
    rotation_reward_radius: float = 0.045
    friction_jitter: float = 0.0
    sample_hold_probability: float = 0.0
    drop_penalty: float = 4.0
    stall_cost: float = 0.0


class SpinEnv(CubeEnv):
    actor_obs_dim = 14

    def __init__(self, config: SpinConfig):
        if config.scene.get("control") != "tendon7":
            raise ValueError("Spin requires the seven-channel tendon model")
        super().__init__(config, varying_friction=bool(config.friction_jitter))
        self.motor_center = self.target[0].clone()
        self.residual_scale = self.tensor(config.residual_scale)
        self.axis = torch.nn.functional.normalize(self.tensor(config.spin_axis), dim=0)
        self.away_from_center = self.tensor(config.cube_position)
        self.settle_steps = round(config.settle_seconds / config.control_dt)
        self.net_radians = torch.zeros(self.count, device=self.device)
        self.action_gain = torch.ones_like(self.target)
        self.delay = torch.zeros(self.count, 1, dtype=torch.bool, device=self.device)
        self.nominal_friction = self.tensor(self.model.geom_friction[:, 0])
        self.slow_io = torch.zeros_like(self.delay)
        self.readback = self.motor_positions()
        self.rotation_window = round(2 / config.control_dt)
        self.progress_history = torch.zeros(self.rotation_window, self.count, device=self.device)
        self.recent_progress = torch.zeros_like(self.net_radians)
        self.progress_index = 0
        self.randomize_reset(self.all_ids)

    def sample_goals(self, ids):
        # This task uses a fixed world axis for the whole episode.
        pass

    def randomize_reset(self, ids):
        count = len(ids)
        if not count:
            return
        config = self.config
        axis = torch.randn(count, 3, generator=self.generator, device=self.device)
        axis = torch.nn.functional.normalize(axis, dim=-1)
        half_angle = 0.5 * config.orientation_jitter_rad * self.random(count, 1)
        self.sim.qpos[ids, 18:22] = torch.cat((half_angle.cos(), axis * half_angle.sin()), dim=-1)
        self.action_gain[ids] = 1 + config.action_gain_jitter * (2 * self.random(count, 7) - 1)
        self.delay[ids] = self.random(count, 1) < config.delay_probability
        if config.sample_hold_probability:
            self.slow_io[ids] = self.random(count, 1) < config.sample_hold_probability
            self.readback[ids] = self.motor_positions()[ids]
        if config.friction_jitter:
            scale = 1 + config.friction_jitter * (2 * self.random(count, 1) - 1)
            self.sim.set_sliding_friction(ids, self.nominal_friction * scale)
        if config.stall_cost:
            self.progress_history[:, ids] = 0
            self.recent_progress[ids] = 0
        self.net_radians[ids] = 0

    def motor_positions(self):
        joints = self.sim.qpos[:, :15]
        finger = joints[:, 3:].reshape(-1, 4, 3)
        # Fixed tendons use MCP + 0.312909029 * PIP; thumb actuators read angle.
        lengths = torch.cat((finger[:, :, 0] + 0.312909029 * finger[:, :, 1], joints[:, :3]), -1)
        low, high = self.actuator_ranges.unbind(-1)
        return (lengths - low) / (high - low)

    def observe(self):
        angles = self.sim.qpos[:, :15]
        encoders = self.motor_positions()
        if self.config.sample_hold_probability and hasattr(self, "readback"):
            encoders = self.readback
        if self.config.encoder_noise:
            encoders = encoders + self.config.encoder_noise * (2 * self.random(self.count, 7) - 1)
        return torch.cat((
            2 * encoders.clamp(0, 1) - 1, self.last_action,
            2 * angles / self.joint_ranges[:, 1] - 1,
            (self.sim.qpos[:, 15:18] - self.tensor(self.config.cube_position)) * 10,
            self.sim.qpos[:, 18:22],
            self.sim.qvel.clamp(-20, 20) * 0.1, self.target,
        ), -1)

    @torch.no_grad()
    def step(self, action, *, reset_done=True):
        cfg = self.config
        active = self.age >= self.settle_steps
        action = torch.where(active[:, None], action.clamp(-1, 1), 0)
        before = self.sim.qpos[:, 18:22].clone()
        old_action = self.last_action
        effective_action = torch.where(self.delay, old_action, action)
        target = (self.motor_center + self.residual_scale * self.action_gain * effective_action).clamp(0, 1)
        if cfg.sample_hold_probability:
            skip_write = self.slow_io & ((self.age % 2)[:, None] == 1) & (self.age[:, None] != self.settle_steps)
            target = torch.where(skip_write, self.target, target)
        self.target = target
        self.sim.ctrl[:] = self.joint_targets()
        self.sim.step()

        valid = torch.isfinite(self.sim.qpos).all(-1) & torch.isfinite(self.sim.qvel).all(-1)
        position = self.sim.qpos[:, 15:18]
        distance = (position - self.away_from_center).norm(dim=-1)
        drop = (distance > cfg.position_limit_m) | (position[:, 2] < 0.18) | ~valid
        delta = quat_mul(self.sim.qpos[:, 18:22], before * self.tensor([1, -1, -1, -1]))
        scalar, vector = delta[:, :1], delta[:, 1:]
        vector = torch.where(scalar < 0, -vector, vector)
        sin_half = vector.norm(dim=-1, keepdim=True)
        rotation = 2 * torch.atan2(sin_half, scalar.abs()) * vector / sin_half.clamp_min(1e-8)
        radians = torch.where(valid & ~drop, rotation @ self.axis, 0.0)
        self.net_radians += radians

        # Reward progress in the grasp. An airborne spin can still accumulate
        # in the independent diagnostic, but cannot offset the terminal cost.
        proximity = ((cfg.position_limit_m - distance) /
                     (cfg.position_limit_m - cfg.rotation_reward_radius)).clamp(0, 1)
        progress = radians.clamp(-3.0 * cfg.control_dt, 3.0 * cfg.control_dt)
        progress = torch.minimum(progress, progress * proximity)
        drift = ((distance - 0.018) * 25).clamp(0, 1)
        # Compare actuator rates in units of one original 50 ms control step.
        action_rate = ((action - old_action) * (0.05 / cfg.control_dt)).square().mean(-1)
        action_cost = action.square().mean(-1)
        reward = progress - cfg.control_dt * (0.8 * drift + 0.1 * action_rate + 0.025 * action_cost)
        if cfg.stall_cost:
            tick_progress = torch.where(active & ~drop, progress, 0)
            preceding = self.progress_history[self.progress_index]
            self.recent_progress += tick_progress - preceding
            preceding.copy_(tick_progress)
            self.progress_index = (self.progress_index + 1) % self.rotation_window
            too_slow = (1 - self.recent_progress / math.radians(15)).clamp(0, 1)
            filled = self.age >= self.settle_steps + self.rotation_window - 1
            reward -= cfg.control_dt * cfg.stall_cost * too_slow * filled
        reward = torch.where(active & ~drop, reward, 0) - cfg.drop_penalty * drop
        self.returns += reward
        self.last_action = action
        self.age += 1
        if cfg.sample_hold_probability:
            read = ~self.slow_io | ((self.age % 2)[:, None] == 0)
            self.readback = torch.where(read, self.motor_positions(), self.readback)
        timeout = (self.age >= round(cfg.episode_seconds / cfg.control_dt)) & ~drop
        done = drop | timeout
        observation = self.observe()
        info = {
            "drop": drop, "timeout": timeout, "invalid": ~valid,
            "return": self.returns.clone(), "age": self.age.clone(),
            "goals": self.net_radians.clone() / (2 * torch.pi),
            "radians": radians, "terminal_observation": observation,
        }
        if reset_done:
            ids = done.nonzero(as_tuple=True)[0]
            if len(ids):
                self.reset(ids)
                self.randomize_reset(ids)
                observation = self.observe()
        return observation, reward, done, info
