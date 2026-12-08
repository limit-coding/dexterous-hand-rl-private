"""Fine-tune the GMH15 +X checkpoint and compare it with its parent."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import torch

from .evaluate_spin import evaluate
from .screen_spin import compact
from .train import train


def evaluate_pair(checkpoint, directory, profiles, *, count, seconds, seed, backend):
    return {
        name: compact(evaluate(checkpoint, directory / name, count=count, seconds=seconds, seed=seed,
                               backend=backend, hold=False, varied=True, env_settings=settings))
        for name, settings in profiles.items()
    }


def rank(result):
    cases = tuple(result.values())
    return (
        min(row["strict_six_turns"] for row in cases),
        sum(row["strict_six_turns"] for row in cases),
        sum(row["one_turn_no_drop"] for row in cases),
        -sum(row["drops"] for row in cases),
        sum(row["median_last_10s_turns"] for row in cases),
    )


def environment_with(base, updates):
    return base | updates | {"scene": base["scene"] | updates.get("scene", {})}


def refine(parent, plan, output, backend, quick):
    source = torch.load(parent, map_location="cpu", weights_only=True)["config"]
    baseline = environment_with(source["env"], plan.get("evaluation_environment", {}))
    stress = environment_with(baseline, plan["stress_test"])
    profiles = {"matched": baseline, "stress": stress}
    config = source | plan["training"]
    config["env"] = environment_with(baseline, plan["environment"])
    if backend:
        config["env"].update(backend=backend, device="cpu" if backend == "cpu" else "cuda:0")
    if quick:
        config["env"].update(num_envs=8 if backend == "cpu" else 32, episode_seconds=3.0)
        config.update(iterations=3, horizon=20, log_every=1, save_every=3, epochs=1,
                      minibatch_size=128)
    train(config, output, init_from=parent)

    last_iteration = json.loads((output / "TRAINING_DONE.json").read_text())["iterations"]
    snapshots = [] if quick else sorted(
        path for path in output.glob("iteration_*.pt")
        if path.stem != f"iteration_{last_iteration:05d}"
    )
    if snapshots:
        samples = np.linspace(0, len(snapshots) - 1, min(5, len(snapshots)), dtype=int)
        snapshots = [snapshots[i] for i in samples]
    paths = {"parent": parent, **{path.stem: path for path in snapshots}, "final": output / "final.pt"}
    options = dict(count=8 if quick else 64, seconds=3 if quick else 60, seed=120931, backend=backend)
    selection = {tag: evaluate_pair(path, output / "selection" / tag, profiles, **options)
                 for tag, path in paths.items()}
    candidate = max((tag for tag in selection if tag != "parent"), key=lambda name: rank(selection[name]))
    winner = max(selection, key=lambda name: rank(selection[name]))
    options.update(count=8 if quick else 128, seed=217103)
    heldout = {
        tag: evaluate_pair(paths[tag], output / "validation" / tag, profiles, **options)
        for tag in ("parent", candidate)
    }
    verified = winner == candidate and rank(heldout[candidate]) > rank(heldout["parent"])
    shutil.copyfile(paths[candidate], output / "candidate.pt")
    report = {
        "mode": "smoke" if quick else "full", "selection_winner": winner, "trained_candidate": candidate,
        "validated_improvement": verified, "selection": selection, "validation": heldout,
    }
    temporary = output / "RESULTS.tmp"
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(output / "RESULTS.json")
    print(json.dumps({"selection_winner": winner, "validated_improvement": verified}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("plan", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--backend", choices=["cpu", "warp"])
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    refine(args.parent, json.loads(args.plan.read_text()), args.output, args.backend, args.quick)
