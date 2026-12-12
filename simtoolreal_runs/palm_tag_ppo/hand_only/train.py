from isaacgym import gymapi
from pathlib import Path
import sys
import json
import torch
from torch.nn.functional import mse_loss
from student import HandStudent, refresh_history
here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / 'adapt'))
from shared import RotEnv, EnvCfg, RlPlayer, actor, visual_obs, geodesic_angle


def goals(phase):
    angles = torch.tensor([15., 0., -15., 0.], device=phase.device)[phase % 4].deg2rad()/2
    zero = torch.zeros_like(angles)
    return torch.stack((angles.sin(), zero, zero, angles.cos()), 1)


def teach(sim, player, phase):
    pose = sim.root_states[:, 1, :7]
    return actor(player, visual_obs(sim, sim.obs_buf, pose, goals(phase))).clamp(-1, 1)


def train():
    out = here/'pilot'
    out.mkdir(exist_ok=False)
    device = 'cuda:0'
    n = 192
    torch.manual_seed(92711)
    sim = RotEnv(EnvCfg(n, device, episode_steps=400)).sim
    ck = here.parents[1]/'gmh15_sequence/symmetric30/training_loop/checkpoints/45000'
    player = RlPlayer(sim.num_obs, sim.num_acts, str(ck/'config.yaml'), str(ck/'model.pth'),
                      device, num_envs=n).player
    plain = HandStudent().to(device)
    tactile = HandStudent().to(device)
    tactile.load_state_dict(plain.state_dict())
    models = [plain, tactile]
    opts = [torch.optim.AdamW(m.parameters(), lr=.0005) for m in models]
    ids = torch.arange(n, device=device)
    log = []
    archive = []
    for epoch, teacher_share in enumerate([1., .8, .6, .4, .2, .1]):
        player.init_rnn()
        sim.reset_idx(ids)
        sim.compute_observations()
        phase = torch.zeros_like(ids)
        active = torch.ones_like(ids, dtype=torch.bool)
        history = force = None
        confirm = torch.zeros_like(ids)
        batch = []
        with torch.no_grad():
            for t in range(350):
                history, force = refresh_history(sim, history, force, t)
                label = teach(sim, player, phase)
                batch.append((history[active], phase[active], label[active]))
                actions = label.clone()
                if epoch:
                    # Persistent student control blocks give the teacher off-policy states to label.
                    if t % 25 == 0:
                        control = torch.rand(n, device=device)
                    for i, m in enumerate(models):
                        mask = (control >= teacher_share+i*(1-teacher_share)/2) & (control < teacher_share+(i+1)*(1-teacher_share)/2)
                        if mask.any():
                            actions[mask] = m(history[mask], phase[mask], bool(i))
                _, _, done, info = sim.step(actions)
                active &= ~(done.bool() | info['invalid'].bool())
                if (t+1) % 4 == 0:
                    hit = geodesic_angle(sim.root_states[:, 1, 3:7], goals(phase)).rad2deg() < 5
                    confirm = torch.where(hit & active, confirm+1, 0)
                    passed = confirm >= 2
                    phase += passed.long()
                    confirm[passed] = 0
        x, c, y = (torch.cat(a) for a in zip(*batch))
        points = len(x)
        subset = torch.randperm(points, device=device)[:16000]
        archive.append((x[subset], c[subset], y[subset]))
        x, c, y = (torch.cat(column) for column in zip((x,c,y), *archive[:-1]))
        counts = torch.bincount(c % 4, minlength=4).clamp_min(1)
        weights = counts.float().rsqrt()[c % 4]
        selections = torch.multinomial(weights, 300*384, replacement=True).reshape(300,384)
        losses = []
        for idx in selections:
            pair = []
            for i, (m,opt) in enumerate(zip(models,opts)):
                loss = mse_loss(m(x[idx], c[idx], bool(i)), y[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
                pair.append(loss.detach())
            losses.append(torch.stack(pair))
        row = dict(epoch=epoch, teacher_share=teacher_share, samples=points,
                   teacher_command_counts=counts.tolist(), training_mse=torch.stack(losses).mean(0).tolist())
        print(row, flush=True)
        log.append(row)
        for name, m in zip(('plain','tactile'),models):
            torch.save(m.state_dict(), out/(name+'.pt'))
        (out/'training.json').write_text(json.dumps(log,indent=2))
if __name__ == '__main__':
    train()
