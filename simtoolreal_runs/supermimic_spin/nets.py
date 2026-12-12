"""Networks. RunningNorm/mlp follow the SuperMimic re-implementations (MIT)."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.distributions import Normal


def mlp(inp, hidden, out, act=nn.SiLU, layer_norm=False):
    layers, d = [], inp
    for h in hidden:
        layers.append(nn.Linear(d, h))
        if layer_norm:
            layers.append(nn.LayerNorm(h))
        layers.append(act())
        d = h
    layers.append(nn.Linear(d, out))
    return nn.Sequential(*layers)


class RunningNorm(nn.Module):
    def __init__(self, dim, max_count=5e7, eps=1e-2):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.zeros((), dtype=torch.float64))
        self.max_count, self.eps = max_count, eps
        self._host = 0.0

    def _load_from_state_dict(self, sd, prefix, *a, **k):
        super()._load_from_state_dict(sd, prefix, *a, **k)
        self._host = float(self.count)

    @torch.no_grad()
    def update(self, x):
        x = x.reshape(-1, x.shape[-1]).float()
        x = x[torch.isfinite(x).all(-1)]
        if not len(x) or self._host >= self.max_count:
            return
        n = len(x)
        self._host += n
        m, v = x.mean(0), x.var(0, unbiased=False)
        tot = self.count + n
        delta = m - self.mean
        self.mean += delta * n / tot
        self.var = (self.var * self.count + v * n + delta**2 * self.count * n / tot) / tot
        self.count = tot

    def forward(self, x):
        return (x - self.mean) / torch.sqrt(self.var + self.eps**2)

    def std(self):
        return torch.sqrt(self.var + self.eps**2)


class WorldModel(nn.Module):
    """x1 = integrate(x, mu + sigma * net(norm(features(x, u))))."""

    def __init__(self, feat_dim, delta_dim, hidden=(1024, 1024, 1024), amp=True):
        super().__init__()
        self.amp = amp
        self.norm = RunningNorm(feat_dim)
        self.delta_norm = RunningNorm(delta_dim, eps=1e-5)
        self.net = mlp(feat_dim, list(hidden), delta_dim, layer_norm=True)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, feats):
        f = self.norm(feats)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp and f.is_cuda):
            y = self.net(f)
        return y.float() * self.delta_norm.std() + self.delta_norm.mean


class Actor(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden=(1024, 512, 256)):
        super().__init__()
        self.norm = RunningNorm(obs_dim)
        self.net = mlp(obs_dim, list(hidden), act_dim, act=nn.ELU)
        nn.init.orthogonal_(self.net[-1].weight, gain=0.01)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, obs):
        return torch.tanh(self.net(self.norm(obs)))


class GaussianActor(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden=(1024, 512, 256), init_log_std=-1.0):
        super().__init__()
        self.norm = RunningNorm(obs_dim)
        self.net = mlp(obs_dim, list(hidden), act_dim, act=nn.ELU)
        nn.init.orthogonal_(self.net[-1].weight, gain=0.01)
        nn.init.zeros_(self.net[-1].bias)
        self.log_std = nn.Parameter(torch.full((act_dim,), init_log_std))

    def dist(self, obs):
        return Normal(self.net(self.norm(obs)), self.log_std.exp().expand(obs.shape[0], -1))

    def mean(self, obs):
        return self.net(self.norm(obs))


class Critic(nn.Module):
    def __init__(self, obs_dim, hidden=(1024, 512, 256)):
        super().__init__()
        self.norm = RunningNorm(obs_dim)
        self.net = mlp(obs_dim, list(hidden), 1, act=nn.ELU)

    def forward(self, obs):
        return self.net(self.norm(obs)).squeeze(-1)
