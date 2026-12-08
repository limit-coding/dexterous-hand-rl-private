"""Print reward and success curves for training runs (tensorboard summaries).

Usage: python curves.py ROOT RUN_DIR [RUN_DIR ...]   (RUN_DIR relative to ROOT, the
directory containing runs/*/summaries). Epochs are counted from each run's first logged frame.
"""
import glob
import sys

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

root = sys.argv[1]
for run in sys.argv[2:]:
    files = glob.glob(f"{root}/{run}/runs/*/summaries/events*")
    if not files:
        print(run, "no summaries yet")
        continue
    events = EventAccumulator(sorted(files)[-1], size_guidance={"scalars": 0})
    events.Reload()
    values = events.Scalars("rewards/step")
    first = values[0].step
    picks = [values[int(i * (len(values) - 1) / 10)] for i in range(11)]
    print(run, "rewards/step", [(round((v.step - first) / 49152), round(v.value, 1)) for v in picks])
    # successes/iter is the running goal count of the current (synchronised) episode, a
    # sawtooth that resets at episode ends; its per-window maximum is goals per episode.
    values = events.Scalars("successes/iter")
    n = len(values)
    windows = [values[int(i * n / 10):int((i + 1) * n / 10)] for i in range(10)]
    print(run, "goals/episode (window max)",
          [(round((w[-1].step - first) / 49152), round(max(v.value for v in w), 1)) for w in windows if w])
