"""SuperMimic-style trainer for GMH15 in-hand cube rotation (from scratch).

1. Real PhysX rollouts (actor + Gaussian action noise) fill a replay.
2. A residual MLP world model predicts the state increment (hand joints,
   cube position, cube rotation on SO(3), velocities) and is fitted with
   k-step open-loop supervision on replay windows.
3. The deterministic actor maximises the analytic reward of H-step imagined
   world-model rollouts by back-propagation through time; soft drop
   probability ends imagined trajectories; a critic bootstraps the tail and
   is fitted to lambda-returns. No policy-gradient update.
"""
from __future__ import annotations

import dataclasses
import json
import math
import os
import time
from dataclasses import dataclass, field

import torch

from physics import EnvCfg, RotEnv
from nets import Actor, Critic, WorldModel
from rot import so3_exp, so3_log

XDIM, DDIM = 48, 42
# delta layout: dq_pos 15 | d_qvel 15 | dp 3 | dtheta 3 | dv 3 | dw 3
CUBE = slice(30, 42)


@dataclass
class SMCfg:
    run_dir: str = "runs/sm"
    device: str = "cuda:0"
    seed: int = 0
    num_envs: int = 2048
    eval_lanes: int = 128
    buffer_steps: int = 256
    warmup_steps: int = 64
    steps_per_iter: int = 2
    max_iters: int = 100000
    time_budget_h: float = 2.5
    wm_only_iters: int = 300
    wm_window: int = 8
    wm_batches: int = 4
    wm_batch: int = 4096
    wm_hidden: tuple = (1024, 1024, 1024)
    wm_lr: float = 3e-4
    cube_loss_weight: float = 4.0
    holdout_frac: float = 0.1
    pi_batch: int = 2048
    horizon: int = 32
    horizon_start: int = 8
    horizon_ramp: int = 500
    gamma: float = 0.99
    lam: float = 0.95
    actor_lr: float = 2e-4
    critic_lr: float = 3e-4
    critic_epochs: int = 4
    critic_minibatches: int = 4
    action_noise: float = 0.25
    drop_temp: float = 0.004
    hidden: tuple = (512, 256, 128)
    log_interval: int = 25
    save_interval: int = 500
    amp: bool = True
    env: dict = field(default_factory=dict)


class Replay:
    def __init__(self, cap, device):
        self.cap, self.device = cap, device
        self.ptr = self.size = 0
        self.data = {}

    def add(self, tr):
        if not self.data:
            self.data = {k: torch.empty((self.cap, *v.shape), dtype=v.dtype, device=self.device) for k, v in tr.items()}
        for k, v in tr.items():
            self.data[k][self.ptr].copy_(v)
        self.ptr = (self.ptr + 1) % self.cap
        self.size = min(self.cap, self.size + 1)

    def _rows(self, t):
        return (self.ptr - self.size + t) % self.cap

    def windows(self, B, k, lo, hi):
        t = torch.randint(self.size - k + 1, (B,), device=self.device)
        env = torch.randint(lo, hi, (B,), device=self.device)
        rows = self._rows(t[:, None] + torch.arange(k, device=self.device))
        out = {kk: v[rows, env[:, None]] for kk, v in self.data.items()}
        done = out["done"].float()
        alive = torch.cat((torch.ones_like(done[:, :1]), 1 - done[:, :-1]), 1).cumprod(1)
        out["mask"] = alive * (1 - out["bad"].float()).cumprod(1)
        return out

    def starts(self, B, lo, hi):
        t = torch.randint(self.size, (B,), device=self.device)
        env = torch.randint(lo, hi, (B,), device=self.device)
        row = self._rows(t)
        return {k: v[row, env] for k, v in self.data.items()}


def difference(x, x1):
    q, dq, p, R = x[..., :15], x[..., 15:30], x[..., 30:33], x[..., 33:42].unflatten(-1, (3, 3))
    q1, dq1, p1, R1 = x1[..., :15], x1[..., 15:30], x1[..., 30:33], x1[..., 33:42].unflatten(-1, (3, 3))
    th = so3_log(R1 @ R.transpose(-1, -2))
    return torch.cat([q1 - q, dq1 - dq, p1 - p, th, x1[..., 42:48] - x[..., 42:48]], -1)


def integrate(x, d):
    R = x[..., 33:42].unflatten(-1, (3, 3))
    R1 = so3_exp(d[..., 33:36]) @ R
    return torch.cat([x[..., :15] + d[..., :15], x[..., 15:30] + d[..., 15:30], x[..., 30:33] + d[..., 30:33],
                      R1.flatten(-2), x[..., 42:48] + d[..., 36:42]], -1)


class SM:
    def __init__(self, cfg: SMCfg):
        self.cfg = cfg
        torch.manual_seed(cfg.seed)
        os.makedirs(cfg.run_dir, exist_ok=True)
        ecfg = dict(cfg.env)
        for k in ("axis", "init_z"):
            if k in ecfg:
                ecfg[k] = tuple(ecfg[k])
        self.env = env = RotEnv(EnvCfg(num_envs=cfg.num_envs, device=cfg.device, **ecfg))
        self.dev = env.dev
        x = env.state()
        self.feat_dim = self.features(x, env.target).shape[-1]
        self.wm = WorldModel(self.feat_dim, DDIM, cfg.wm_hidden, cfg.amp).to(self.dev)
        self.actor = Actor(env.obs_dim, 7, hidden=cfg.hidden).to(self.dev)
        self.critic = Critic(env.obs_dim, hidden=cfg.hidden).to(self.dev)
        betas = (0.9, 0.95)
        self.opt = dict(wm=torch.optim.Adam(self.wm.parameters(), lr=cfg.wm_lr, betas=betas),
                        actor=torch.optim.Adam(self.actor.parameters(), lr=cfg.actor_lr, betas=betas),
                        critic=torch.optim.Adam(self.critic.parameters(), lr=cfg.critic_lr, betas=betas))
        self.replay = Replay(cfg.buffer_steps, self.dev)
        floor = torch.cat([torch.full((15,), 2e-4), torch.full((15,), 2e-2), torch.full((3,), 5e-5),
                           torch.full((3,), 5e-4), torch.full((3,), 5e-3), torch.full((3,), 2e-2)])
        self.floor = floor.to(self.dev)
        w = torch.ones(DDIM)
        w[CUBE] = cfg.cube_loss_weight
        self.loss_w = (w / w.mean()).to(self.dev)
        self.hold_lo = int(cfg.num_envs * (1 - cfg.holdout_frac))
        self.it = self.env_steps = 0
        self.t0 = time.time()
        self.eval_eps, self.train_eps = [], []
        self.best = -1e9
        json.dump(dataclasses.asdict(cfg), open(os.path.join(cfg.run_dir, "config.json"), "w"), indent=1)
        self.log = open(os.path.join(cfg.run_dir, "metrics.jsonl"), "a")

    # ---------------------------------------------------------------- models
    def features(self, x, tgt1):
        e = self.env
        q, dq, p, R, v, w = e.split(x)
        u = (tgt1 - e.lo) / (e.hi - e.lo)
        return torch.cat([q, 0.1 * dq, (p - e.p0) * 20, R.flatten(-2), v * 5, w * 0.2, u], -1)

    def wm_step(self, x, tgt1):
        return integrate(x, self.wm(self.features(x, tgt1)))

    # ---------------------------------------------------------------- data
    @torch.no_grad()
    def collect(self, steps):
        cfg, env = self.cfg, self.env
        # Coherent finger motions cover contact changes that single-step noise misses.
        first = cfg.eval_lanes
        stop = first + (self.hold_lo-first)//3
        if self.it>=8000 and not hasattr(self, 'explore_phase'):
            self.explore_phase = 2*math.pi*torch.rand(stop-first,7,device=self.dev)
            self.explore_rate = .02*2*math.pi*(.4+1.1*torch.rand(stop-first,1,device=self.dev))
            self.explore_amplitude = .04+.13*torch.rand(stop-first,7,device=self.dev)
        for _ in range(steps):
            a = self.actor(env.obs())
            eps = torch.randn_like(a) * cfg.action_noise
            eps[: cfg.eval_lanes] = 0
            action = (a + eps).clamp(-1, 1)
            if self.it>=8000:
                self.explore_phase = (self.explore_phase+self.explore_rate) % (2*math.pi)
                grip = env.sim.initial_closure + self.explore_amplitude*torch.sin(self.explore_phase)
                probe = (grip.clamp(0,1)-env.target[first:stop])/.025
                action[first:stop] = (.25*a[first:stop]+.75*probe.clamp(-1,1)).clamp(-1,1)
            info = env.step(action)
            self.replay.add(dict(x0=info["x0"], x1=info["x1"], tgt0=info["tgt0"], tgt1=info["tgt1"],
                                 la0=info["la0"], done=info["done"], bad=info["bad"], goal=info["goal"]))
            self.env_steps += env.N
    # ---------------------------------------------------------------- world model
    def fit_wm(self, holdout=False):
        cfg = self.cfg
        lo, hi = (self.hold_lo, cfg.num_envs) if holdout else (cfg.eval_lanes, self.hold_lo)
        W = self.replay.windows(cfg.wm_batch if not holdout else 2048, cfg.wm_window, lo, hi)
        mask = W["mask"]
        if not holdout and self.wm.norm._host < self.wm.norm.max_count:
            m = mask.bool()
            self.wm.norm.update(self.features(W["x0"][m], W["tgt1"][m]))
            self.wm.delta_norm.update(difference(W["x0"][m], W["x1"][m]))
        std = torch.maximum(self.wm.delta_norm.std(), self.floor)
        x = W["x0"][:, 0]
        losses, errs = [], []
        with torch.set_grad_enabled(not holdout):
            for j in range(cfg.wm_window):
                x1 = self.wm_step(x, W["tgt1"][:, j])
                diff = difference(W["x1"][:, j], x1)
                losses.append(((diff / std).square() * self.loss_w).mean(-1))
                errs.append(diff.detach())
                x = x1
            loss = (torch.stack(losses, 1) * mask).sum() / mask.sum().clamp_min(1)
        if holdout:
            E = torch.stack(errs, 1)
            m0, mk = mask[:, 0].bool(), mask[:, -1].bool()
            pos, rot = E[..., 30:33].norm(dim=-1), E[..., 33:36].norm(dim=-1)
            wtrue = W["x1"][:, 0, 45:48].norm(dim=-1)
            return dict(wm_hold=loss.item(), wm_pos_mm_1=pos[m0, 0].median().item() * 1e3,
                        wm_pos_mm_k=pos[mk, -1].median().item() * 1e3,
                        wm_rot_deg_1=rot[m0, 0].median().item() * 57.3, wm_rot_deg_k=rot[mk, -1].median().item() * 57.3,
                        true_w_med=wtrue[m0].median().item(), true_w_p95=wtrue[m0].quantile(0.95).item())
        self._opt("wm", loss, self.wm)
        return dict(wm_loss=loss.item())

    def _opt(self, name, loss, mod, elementwise=None):
        o = self.opt[name]
        o.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
        if elementwise is not None:
            torch.nn.utils.clip_grad_value_(mod.parameters(), elementwise)
        o.step()

    # ---------------------------------------------------------------- policy
    def horizon(self):
        c = self.cfg
        k = max(0, self.it - c.wm_only_iters) / max(1, c.horizon_ramp)
        return int(round(c.horizon_start + min(1.0, k) * (c.horizon - c.horizon_start)))

    def policy_update(self):
        cfg, env = self.cfg, self.env
        S = self.replay.starts(cfg.pi_batch, cfg.eval_lanes, self.hold_lo)
        valid = (~S["bad"]).float()
        x, tgt, la, G = S["x0"], S["tgt0"], S["la0"], S["goal"].unflatten(-1, (3, 3))
        H = self.horizon()
        for m in (self.wm, self.critic):
            m.requires_grad_(False)
        obs_l, rs, cs, was = [], [], [], []
        surv = torch.ones(len(x), device=self.dev)
        objective = torch.zeros(len(x), device=self.dev)
        try:
            for k in range(H):
                obs = env.obs_from(x, tgt, la, G)
                a = self.actor(obs)
                tgt1 = env.next_target(tgt, a)
                x1 = self.wm_step(x, tgt1)
                r, wa, dist, _ = env.reward_terms(x, x1, a, G)
                d = torch.sigmoid((dist - env.cfg.drop_dist) / cfg.drop_temp)
                r = r - env.cfg.w_drop * d
                objective = objective + (cfg.gamma ** k) * surv * r
                surv = surv * (1 - d)
                obs_l.append(obs.detach()); rs.append(r.detach()); cs.append((1 - d).detach()); was.append(wa.detach())
                x, tgt, la = x1, tgt1, a
            obs = env.obs_from(x, tgt, la, G)
            obs_l.append(obs.detach())
            objective = objective + (cfg.gamma ** H) * surv * self.critic(obs)
            loss = -(objective * valid).sum() / valid.sum().clamp_min(1)
            self._opt("actor", loss, self.actor, elementwise=0.1)
        finally:
            for m in (self.wm, self.critic):
                m.requires_grad_(True)
        O = torch.stack(obs_l)
        self.actor.norm.update(O[0])
        self.critic.norm.update(O[0])
        R, C = torch.stack(rs), torch.stack(cs)
        with torch.no_grad():
            V = self.critic(O)
            ret = V[-1]
            T = []
            for k in reversed(range(H)):
                ret = R[k] + cfg.gamma * C[k] * ((1 - cfg.lam) * V[k + 1] + cfg.lam * ret)
                T.append(ret)
            T = torch.stack(T[::-1])
        F, T = O[:-1].flatten(0, 1), T.flatten()
        n = len(F)
        mb = n // cfg.critic_minibatches
        for _ in range(cfg.critic_epochs):
            perm = torch.randperm(n, device=self.dev)
            for i in range(cfg.critic_minibatches):
                ids = perm[i * mb:(i + 1) * mb]
                cl = (self.critic(F[ids]) - T[ids]).square().mean()
                self._opt("critic", cl, self.critic)
        return dict(actor_obj=-loss.item() / H, critic_loss=cl.item(), imag_surv=surv.mean().item(),
                    imag_rew=R.mean().item(), imag_rot_dps=torch.stack(was).mean().item() * 57.3, horizon=H)

