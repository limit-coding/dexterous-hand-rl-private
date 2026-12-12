"""Reconstruct opposed fingertip support while the hand executes its first stroke."""
import json
from pathlib import Path
import sys

import mujoco as mj
import numpy as np

folder = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(folder.parents[1]))
from pad_contact_review import geometry


def distances(path, ticks):
    model, data, pads, shells, hand, cube, joint = geometry()
    with np.load(path) as record:
        seed = int(record['seed'])
        poses = record['pose'][:, 1]
        angles = record['joints'][:, 1]
        drop = record['drop'][:, 1]
    first = np.where(drop.any(0), drop.argmax(0) + 1, -1)
    eligible = (first < 0) | (first > max(ticks))
    ids = np.flatnonzero(eligible)
    nearest = np.empty((len(ticks), len(ids), 2, 5))
    radial = np.empty(nearest.shape + (3,))
    endpoints = np.empty(6)
    for ti, tick in enumerate(ticks):
        for sample, lane in enumerate(ids):
            p = poses[tick-1, lane]
            data.qpos[hand] = angles[tick-1, lane]
            data.qpos[joint:joint+7] = p[[0, 1, 2, 6, 3, 4, 5]]
            mj.mj_kinematics(model, data)
            for surface, geoms in enumerate((pads, shells)):
                for finger, geom in enumerate(geoms):
                    gap = mj.mj_geomDistance(model, data, geom, cube, .25, endpoints)
                    v = endpoints[3:] - data.geom_xpos[cube]
                    nearest[ti, sample, surface, finger] = gap * 1000
                    radial[ti, sample, surface, finger] = v / np.linalg.norm(v)
                    assert abs(np.linalg.norm(endpoints[:3] - endpoints[3:]) - abs(gap)) < 1e-5
    assert np.isfinite(radial).all()
    return seed, first, ids, nearest, radial


def support(nearest, radial, parts):
    which = np.zeros_like(nearest[:, :, 0], dtype=int) if parts == 'pads' else nearest.argmin(2)
    g = np.take_along_axis(nearest, which[:, :, None], axis=2).squeeze(2)
    r = np.take_along_axis(radial, which[:, :, None, :, None], axis=2).squeeze(2)
    dot = (r[..., 0:1, :] * r[..., 1:, :]).sum(-1)
    near = (g[..., :1] <= 1) & (g[..., 1:] <= 1)
    return near, near & (dot <= -.5)


def reconstruct(path):
    ticks = np.arange(30, 51)
    seed, first, ids, nearest, radial = distances(path, ticks)
    outcome = first[ids] > 0
    rows = []
    for parts in ('pads', 'pads_and_distal_shells'):
        near, opposed = support(nearest, radial, parts)
        for label, metric in [('thumb_near_any_other', near), ('opposed_120deg', opposed)]:
            per_trial = metric.any(-1).mean(0)
            groups = {}
            for name, mask in [('early_drop', outcome), ('held_to_4_2s', ~outcome)]:
                x = per_trial[mask]
                groups[name] = dict(n=len(x), none=int((x == 0).sum()), fraction_of_frames=float(x.mean()))
            rows.append(dict(parts=parts, metric=label, groups=groups))
    return dict(seed=seed, sampling_ticks=ticks.tolist(), excluded=len(first) - len(ids), rows=rows)


if __name__ == '__main__':
    results = [reconstruct(folder / f'fusion_warning19_{seed}_startup.npz') for seed in (815349, 432685)]
    out = folder / '首次拨动拇指对侧支撑复核.json'
    out.write_text(json.dumps(results, indent=2, allow_nan=False))
    for item in results:
        print(item['seed'], [(r['parts'], r['metric'], r['groups']) for r in item['rows']])
