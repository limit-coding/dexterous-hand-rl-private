"""Select a checkpoint on shared seeds, then score it on untouched seeds."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import torch

from .evaluate_spin import evaluate


def score(result):
    return (
        result["strict_six_turns"], result["continuous_one_turn"], result["one_turn_no_drop"],
        -result["invalid"], -result["drops"], result["median_last_10s_turns"],
        result["median_signed_turns"],
    )


def compact(result):
    return {key: value for key, value in result.items() if key != "per_episode"}


def screen(run):
    checkpoints = sorted(run.glob("iteration_*.pt"))
    if checkpoints:
        indices = np.linspace(0, len(checkpoints) - 1, min(len(checkpoints), 8), dtype=int)
        checkpoints = [checkpoints[index] for index in indices]
    checkpoints.append(run / "final.pt")
    out = run / "evaluation"
    results = []
    for checkpoint in checkpoints:
        stats = evaluate(checkpoint, out / "screen_25s" / checkpoint.stem, count=64, seconds=25,
                         seed=411311, backend=None, hold=False, varied=True)
        results.append((checkpoint, stats))
    results.sort(key=lambda row: score(row[1]), reverse=True)
    finalists = []
    for checkpoint, _ in results[:2]:
        stats = evaluate(checkpoint, out / "select_60s" / checkpoint.stem, count=96, seconds=60,
                         seed=501213, backend=None, hold=False, varied=True)
        finalists.append((checkpoint, stats))
    checkpoint, selection = max(finalists, key=lambda row: score(row[1]))
    validation = {}
    for name, hold, varied in (("baseline", True, True), ("nominal", False, False), ("varied", False, True)):
        stats = evaluate(checkpoint, out / "heldout_60s" / name, count=128, seconds=60,
                         seed=971111, backend=None, hold=hold, varied=varied)
        validation[name] = compact(stats)
    report = {
        "selected": str(checkpoint), "screen": [compact(stats) for _, stats in results],
        "selection": compact(selection), "heldout": validation,
    }
    shutil.copyfile(checkpoint, run / "best.pt")
    (run / "RESULTS.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    screen(args.run)


if __name__ == "__main__":
    main()
