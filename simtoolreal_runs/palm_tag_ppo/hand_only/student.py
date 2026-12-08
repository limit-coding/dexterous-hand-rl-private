"""Student observation boundary. The controller receives only hand signals and a command."""
import torch
from torch import nn
from torch.nn.functional import one_hot


class HandStudent(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(4*26+4, 192), nn.LayerNorm(192), nn.SiLU(),
                                 nn.Linear(192, 192), nn.LayerNorm(192), nn.SiLU(),
                                 nn.Linear(192, 7), nn.Tanh())

    def forward(self, history, phase, touch):
        if not touch:
            history = history.clone()
            history[:, :, -5:] = 0
        command = one_hot(phase % 4, 4).float()
        return self.net(torch.cat((history.flatten(1), command), dim=1))


def project_flexion(fingers, path_s, path_joints):
    start = path_joints[:-1]
    segments = path_joints[1:] - start
    d = fingers.unsqueeze(-2) - start
    u = ((d*segments).sum(-1) / segments.square().sum(-1).clamp_min(1e-9)).clamp(0, 1)
    best = (d-u[..., None]*segments).square().sum(-1).argmin(-1, keepdim=True)
    fraction = u.gather(-1, best).squeeze(-1)
    i = best.squeeze(-1)
    return path_s[i] + fraction*(path_s[i+1]-path_s[i])


def hand_frame(sim, force):
    # Invert the same free-space path used to generate each finger target.
    q = sim.dof_states[:, sim.canonical_indices, 0]
    fingers = q[:, 3:].reshape(-1, 4, 3)
    flexion = project_flexion(fingers, sim.path_s, sim.path_joints)
    index_path = getattr(sim, "index_path", None)
    if index_path is not None:
        flexion[:, :1] = project_flexion(fingers[:, :1], *index_path)
    thumb = q[:, :3] / sim.upper[sim.canonical_indices[:3]]
    feedback = torch.cat((flexion, thumb), 1).clamp(0, 1)
    return torch.cat((2*feedback-1, 2*sim.motor_targets-1, sim.actions, force), 1)


def refresh_history(sim, history, force, t):
    if t % 5 == 0:  # nominal 10 Hz, sample and hold between reads
        force = sim.contact_forces[:, sim.tip_indices].norm(dim=-1).clamp(max=20).log1p()
    frame = hand_frame(sim, force)
    history = (frame[:, None].repeat(1, 4, 1) if history is None else
               torch.cat((history[:, 1:], frame[:, None]), dim=1))
    return history, force
