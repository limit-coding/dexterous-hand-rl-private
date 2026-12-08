"""Batched MuJoCo Warp simulation with zero-copy torch views.

Torch is switched onto Warp's CUDA stream so tensor writes into qpos/ctrl and
graph launches are ordered without explicit synchronisation.
"""

from __future__ import annotations

import gc

import mujoco
import mujoco_warp as mjw
import torch
import warp as wp


def _driver_version():
    try:
        import ctypes
        v = ctypes.c_int()
        ctypes.CDLL("libcuda.so.1").cuDriverGetVersion(ctypes.byref(v))
        return (v.value // 1000, (v.value % 1000) // 10)
    except OSError:
        return (99, 0)


class BatchSim:
    def __init__(self, m: mujoco.MjModel, num_envs: int, device: str = "cuda:0",
                 decimation: int = 5, nconmax: int | None = None, njmax: int | None = None,
                 use_graph: bool = True, *, varying_friction=False):
        # Old drivers (A800 node: 525 / CUDA 12.0) cannot JIT the PTX emitted by
        # Warp's newer NVRTC; cubins load through minor-version compatibility.
        if _driver_version() < (12, 4):
            wp.config.cuda_output = "cubin"
        wp.init()
        self.m = m
        self.num_envs = num_envs
        self.decimation = decimation
        self.device = torch.device(device)
        self.wp_device = wp.get_device(device)
        torch.cuda.set_device(self.device)
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        drv = wp.get_cuda_driver_version()
        with wp.ScopedDevice(self.wp_device):
            batch_sizes = {"geom_friction": num_envs} if varying_friction else None
            self.M = mjw.put_model(m, batch_sizes=batch_sizes)
            if drv is not None and tuple(drv) < (12, 4):
                self.M.opt.graph_conditional = False
            self.D = mjw.put_data(m, d, nworld=num_envs, nconmax=nconmax, njmax=njmax)
            # MuJoCo Warp's nconmax is per world. naconmax is the batch total.
            if nconmax is not None:
                assert self.D.naconmax == num_envs * nconmax
            self.reset_mask_wp = wp.zeros(num_envs, dtype=bool)
        self.stream = torch.cuda.ExternalStream(wp.get_stream(self.wp_device).cuda_stream, device=self.device)
        torch.cuda.set_stream(self.stream)
        t = wp.to_torch
        self.qpos = t(self.D.qpos)
        self.qvel = t(self.D.qvel)
        self.ctrl = t(self.D.ctrl)
        self.mocap_pos = t(self.D.mocap_pos)
        self.mocap_quat = t(self.D.mocap_quat)
        self.qacc_warmstart = t(self.D.qacc_warmstart)
        self.reset_mask = t(self.reset_mask_wp)
        if varying_friction:
            self.sliding_friction = t(self.M.geom_friction)[..., 0]
            assert self.sliding_friction.shape == (num_envs, m.ngeom)
        self.step_graph = self.reset_graph = None
        if use_graph:
            self._capture()

    def _capture(self):
        enabled = gc.isenabled()
        gc.disable()
        try:
            with wp.ScopedDevice(self.wp_device):
                # warm-up launch so every kernel module is loaded before capture
                mjw.step(self.M, self.D)
                mjw.reset_data(self.M, self.D, reset=self.reset_mask_wp)
                wp.synchronize()
                with wp.ScopedCapture() as cap:
                    for _ in range(self.decimation):
                        mjw.step(self.M, self.D)
                self.step_graph = cap.graph
                with wp.ScopedCapture() as cap:
                    mjw.reset_data(self.M, self.D, reset=self.reset_mask_wp)
                self.reset_graph = cap.graph
        finally:
            if enabled:
                gc.enable()

    def step(self):
        with wp.ScopedDevice(self.wp_device):
            if self.step_graph is not None:
                wp.capture_launch(self.step_graph)
            else:
                for _ in range(self.decimation):
                    mjw.step(self.M, self.D)

    def reset(self, ids: torch.Tensor):
        self.reset_mask.zero_()
        self.reset_mask[ids] = True
        with wp.ScopedDevice(self.wp_device):
            if self.reset_graph is not None:
                wp.capture_launch(self.reset_graph)
            else:
                mjw.reset_data(self.M, self.D, reset=self.reset_mask_wp)

    def set_sliding_friction(self, ids, values):
        self.sliding_friction[ids] = values

    def contact_count(self) -> int:
        return int(wp.to_torch(self.D.nacon).item())
