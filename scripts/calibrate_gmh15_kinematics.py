#!/usr/bin/env python3
"""Sweep one GMH15 motor at a time and save synchronized calibration frames."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gmh15_unified.schema import (  # noqa: E402
    FINGER_KEYS,
    MOTOR_MAX_COUNTS,
    MOTOR_NAMES,
    frame_from_http_state,
)


class DryHand:
    """Raw teleop feedback with finite travel per read and nonlinear tendon loading."""

    owner = "dry-run"

    def __init__(self, mode):
        self.mode = mode
        self.active = False
        self.positions = [0] * 7
        self.target = self.positions.copy()
        self.sequence = 0
        self.command_sequence = -1

    def arm(self, *, raw_motor):
        self.active = raw_motor

    def post(self, command):
        self.target = command["motor_counts"].copy()
        self.command_sequence = command["sequence"]
        return {"accepted": True}

    def state(self):
        travel = [max(-200, min(200, goal - pos)) for goal, pos in zip(self.target, self.positions)]
        self.positions = [pos + delta for pos, delta in zip(self.positions, travel)]
        fraction = [pos / limit for pos, limit in zip(self.positions, MOTOR_MAX_COUNTS)]
        load = 1 if self.mode == "loaded" else 0
        currents = [
            round(35 + 120 * x + 210 * x**6 + 120 * load * x + 0.12 * max(delta, 0))
            for x, delta in zip(fraction, travel)
        ]
        joints = []
        knee = 0.65 if load else 0.69
        for x in fraction[:4]:
            mcp = 80 * min(1, x / knee)
            curl = max(0, (x - knee) / (1 - knee))
            joints.extend((mcp, (80 - 12 * load) * curl, (75 - 15 * load) * curl**1.1))
        joints.extend(angle * x for angle, x in zip((109, 63, 84), fraction[4:]))
        self.sequence += 1
        return {
            "connected": True,
            "timestamp": time.time(),
            "sequence": self.sequence,
            "motor_enabled": self.active,
            "motor_positions": self.positions.copy(),
            "motor_current": currents,
            "magnetic_encoders": [round(800 + 30 * angle) for angle in joints[:7] + joints[12:13]],
            "joints_degrees": joints,
            "fingers": [
                {"key": finger, "force": [0.0, 0.0, round(0.04 + 2 * load * x**2, 3)],
                 "temperature": 27.0}
                for finger, x in zip(FINGER_KEYS, fraction[:4] + [max(fraction[4:])])
            ],
        }, {
            "active": self.active,
            "owner": self.owner,
            "last_init_result": 1,
            "last_sequence": self.command_sequence,
            "motor_sent": self.positions.copy(),
            "motor_target": self.target.copy() if self.active else None,
        }

    def stop(self):
        self.active = False
        self.target = self.positions.copy()
        return {"accepted": True}


def fresh(state):
    return (
        state.get("connected") and not state.get("demo")
        and -0.1 <= time.time() - state.get("timestamp", 0) <= 0.5
        and type(state.get("sequence")) is int
    )


def read_feedback(hand, *, active=False):
    state, status = hand.state()
    if active and (
        not status.get("active") or status.get("owner") != hand.owner
        or not state.get("motor_enabled") or status.get("motor_target") is None
        or status.get("holding") or status.get("releasing")
    ):
        raise RuntimeError(f"raw motor control lost: {status.get('error') or status.get('reason')}")
    if not fresh(state):
        raise RuntimeError("fresh GMH15 feedback required")
    for key in ("motor_positions", "motor_current"):
        values = state.get(key) or []
        if len(values) != 7 or any(type(value) is not int for value in values):
            raise RuntimeError(f"invalid seven-channel feedback: {key}")
    return state, status


def calibration_frame(state, side, *, dry_run, target=None, meta=None):
    frame = frame_from_http_state(
        state, side, source="dry_run" if dry_run else "real",
        motor_target_counts=target, extra_meta=meta,
    )
    valid_forces = all(
        finger in frame.finger_forces_n and all(map(math.isfinite, frame.finger_forces_n[finger]))
        for finger in FINGER_KEYS
    )
    if (
        not frame.joints_valid or not all(map(math.isfinite, frame.joints_degrees_15))
        or len(frame.magnetic_encoders or []) != 8 or not valid_forces
    ):
        raise RuntimeError("calibration requires 15 joint angles, eight encoders and five finger forces")
    return frame


def check_baseline(state, args):
    positions = state["motor_positions"]
    if any(not 0 <= pos <= limit for pos, limit in zip(positions, MOTOR_MAX_COUNTS)):
        raise RuntimeError(f"baseline outside raw motor limits: {positions}")
    if max(map(abs, state["motor_current"])) > args.current_limit:
        raise RuntimeError("baseline current exceeds --current-limit")
    calibration_frame(state, args.side, dry_run=args.dry_run)
    return positions.copy()


def step_goals(start, stop, step):
    """Exclude start and include the endpoint, even when the step does not divide the interval."""
    if start == stop:
        return []
    direction = 1 if stop > start else -1
    return [*range(start + direction * step, stop, direction * step), stop]


def move(hand, args, target, sequence, *, returning=False):
    reply = hand.post({
        "action": "motor_target", "control_enabled": True,
        "sequence": sequence, "motor_counts": target,
    })
    if not reply.get("accepted"):
        raise RuntimeError(f"motor target rejected: {reply}")

    deadline = time.monotonic() + args.settle_timeout
    applied_at = None
    peaks = [0] * 7
    tolerance = min(60, args.step // 2)
    while True:
        state, status = read_feedback(hand, active=True)
        currents = list(map(abs, state["motor_current"]))
        peaks = [max(peak, current) for peak, current in zip(peaks, currents)]
        above_limit = max(currents) > args.current_limit
        if above_limit and not returning:
            return state, peaks, "current_limit"

        if status.get("last_sequence") == sequence and status.get("motor_sent") == target:
            if applied_at is None:
                applied_at = state["sequence"]
            elif (
                state["sequence"] > applied_at and not above_limit
                and all(abs(pos - goal) <= tolerance for pos, goal in zip(state["motor_positions"], target))
            ):
                return state, peaks, "settled"
        else:
            applied_at = None

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return state, peaks, "settle_timeout"
        if not args.dry_run:
            time.sleep(min(0.05, remaining))


def run_sweeps(hand, args, log, summary):
    _, status = hand.state()
    if status.get("last_init_result") != 1:
        raise RuntimeError("perform position initialization first (last_init_result must equal 1)")
    initial, _ = read_feedback(hand)
    check_baseline(initial, args)
    hand.arm(raw_motor=True)
    state, _ = read_feedback(hand, active=True)
    base = check_baseline(state, args)
    summary["baseline_counts"] = base
    sequence = 0

    def sample(motor, goal, phase):
        nonlocal sequence
        target = base.copy()
        target[motor - 1] = goal
        sequence += 1
        state, peaks, result = move(hand, args, target, sequence, returning=phase == "return")
        meta = {
            "trial_mode": args.mode, "sweep_motor": motor, "step_goal": goal,
            "phase": phase, "step_result": result, "peak_current": max(peaks),
            "peak_motor_currents": peaks,
            "overcurrent_motors": [i for i, peak in enumerate(peaks, 1) if peak > args.current_limit],
        }
        return state, target, meta

    def write_sample(entry):
        state, target, meta = entry
        frame = calibration_frame(state, args.side, dry_run=args.dry_run, target=target, meta=meta)
        log.write(frame.to_json() + "\n")
        log.flush()
        return frame

    for motor in args.motors:
        index = motor - 1
        cap = min(args.max_count, MOTOR_MAX_COUNTS[index])
        sweep = {"motor": motor, "name": MOTOR_NAMES[index], "max_count": cap, "last_settled_count": None}
        summary["sweeps"].append(sweep)
        approach = step_goals(base[index], args.start_count, args.step)[:-1]
        goals = [args.start_count, *step_goals(args.start_count, cap, args.step)]

        result = "settled"
        for phase, counts in (("approach", approach), ("sweep", goals)):
            for goal in counts:
                entry = sample(motor, goal, phase)
                result = entry[2]["step_result"]
                if result != "settled":
                    break
                write_sample(entry)
                if phase == "sweep":
                    sweep["last_settled_count"] = goal
            if result != "settled":
                break

        sweep["result"] = result if result != "settled" else "completed"
        if result == "settled":
            retreat = sample(motor, base[index], "return")
        else:
            sweep["stop_count"] = goal
            sweep["peak_current"] = entry[2]["peak_current"]
            # Send the retreat before doing any output for the tripping frame.
            try:
                retreat = sample(motor, base[index], "return")
            finally:
                write_sample(entry)

        returned = write_sample(retreat)
        sweep["returned_to_baseline"] = returned.meta["step_result"] == "settled"
        sweep["return_positions"] = returned.motor_positions
        if not sweep["returned_to_baseline"]:
            raise RuntimeError(f"M{motor} failed to return to the baseline within --settle-timeout")
        print(f"M{motor} {sweep['result']} at {goal}, returned to {base[index]}", flush=True)
        if result != "settled":
            return result
    return "completed"


def run_with_stop(args, log, summary):
    hand = None
    try:
        if args.dry_run:
            hand = DryHand(args.mode)
        else:
            from hand_client import Hand

            hand = Hand(args.side)
        summary["status"] = run_sweeps(hand, args, log, summary)
    except KeyboardInterrupt:
        summary["status"] = "interrupted"
    except Exception as exc:
        summary.update(status="error", error=str(exc))
    finally:
        if hand is not None:
            try:
                reply = hand.stop()
                state, status = hand.state()
                summary["stopped"] = bool(
                    fresh(state) and state.get("motor_enabled") is False and status.get("active") is False
                )
                if not summary["stopped"]:
                    raise RuntimeError(f"motor disable could not be verified: {reply}")
            except (Exception, KeyboardInterrupt) as exc:
                summary["stop_error"] = str(exc) or type(exc).__name__


def fit_summary(path, summary):
    try:
        from gmh15_unified.adapter import fit_coupling_from_jsonl
    except ImportError:
        return
    try:
        # The fitter consumes joint knots from every row. Keep safety events and
        # approach/retraction motion in the raw JSONL, outside the fit input.
        with path.open(encoding="utf-8") as log, NamedTemporaryFile(
            mode="w", suffix=".jsonl", encoding="utf-8",
        ) as settled:
            count = 0
            for line in log:
                meta = json.loads(line)["meta"]
                if meta["phase"] == "sweep" and meta["step_result"] == "settled":
                    settled.write(line)
                    count += 1
            settled.flush()
            fit = fit_coupling_from_jsonl(settled.name)
        summary["coupling_fit_frames"] = count
        json.dumps(fit, allow_nan=False)
        summary["coupling_fit"] = fit
    except Exception as exc:
        summary["coupling_fit_error"] = str(exc)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--side", choices=("right", "left"), default="right")
    parser.add_argument("--mode", choices=("unloaded", "loaded", "thumb_cmc"), default="unloaded")
    parser.add_argument("--motors", type=int, choices=range(1, 8), nargs="+")
    parser.add_argument("--start-count", type=int, default=0)
    parser.add_argument("--max-count", type=int, default=10000)
    parser.add_argument("--step", type=int, default=250)
    parser.add_argument("--current-limit", type=int, default=450, help="Absolute SDK current units")
    parser.add_argument("--settle-timeout", type=float, default=3.0)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--summary-out", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.motors is None:
        args.motors = [5] if args.mode == "thumb_cmc" else list(range(1, 8))
    if len(args.motors) != len(set(args.motors)):
        parser.error("--motors must be unique")
    if not 0 <= args.start_count <= args.max_count <= 10000:
        parser.error("require 0 <= --start-count <= --max-count <= 10000")
    if any(args.start_count > MOTOR_MAX_COUNTS[motor - 1] for motor in args.motors):
        parser.error("--start-count exceeds the limit of a selected motor")
    if args.step <= 0 or not 0 < args.current_limit <= 1000:
        parser.error("--step must be positive and --current-limit must be in 1..1000")
    if not math.isfinite(args.settle_timeout) or args.settle_timeout <= 0:
        parser.error("--settle-timeout must be finite and positive")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out = args.out or Path(f"runs/calib_kinematics_{args.side}_{args.mode}_{stamp}.jsonl")
    summary_out = args.summary_out or out.with_suffix(".summary.json")
    if out.resolve() == summary_out.resolve() or out.exists() or summary_out.exists():
        parser.error("JSONL and summary paths must be distinct and unused")

    summary = {
        "side": args.side, "trial_mode": args.mode, "source": "dry_run" if args.dry_run else "real",
        "current_limit": args.current_limit, "frames_path": str(out), "sweeps": [], "stopped": False,
    }
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        summary_out.parent.mkdir(parents=True, exist_ok=True)
        with summary_out.open("x", encoding="utf-8") as destination:
            with out.open("x", encoding="utf-8") as log:
                run_with_stop(args, log, summary)
            if out.stat().st_size and summary["stopped"] and summary["status"] != "interrupted":
                fit_summary(out, summary)
            json.dump(summary, destination, ensure_ascii=False, indent=2, allow_nan=False)
            destination.write("\n")
    except OSError as exc:
        print(f"calibration output error: {exc}", file=sys.stderr)
        return 1

    print(f"{summary['status']}; motors disabled: {summary['stopped']}; summary: {summary_out}")
    for key in ("error", "stop_error", "coupling_fit_error"):
        if key in summary:
            print(f"{key}: {summary[key]}", file=sys.stderr)
    if summary["status"] == "interrupted":
        return 130
    return int(not summary["stopped"] or summary["status"] not in ("completed", "current_limit"))


if __name__ == "__main__":
    sys.exit(main())
