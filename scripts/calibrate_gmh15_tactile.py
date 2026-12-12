#!/usr/bin/env python3
"""Collect tactile baselines, fingertip pokes and read-only GMH15 recordings."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import random
from statistics import median
import sys
from tempfile import NamedTemporaryFile
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gmh15_unified.schema import (  # noqa: E402
    FINGER_KEYS,
    FINGER_TAXEL_COUNTS,
    GMH15_TIP_REGION_IDS,
    TOUCHWAM_NUM_REGIONS,
    UnifiedFrame,
    frame_from_http_state,
)

STATE_URL = "http://127.0.0.1:8765/api/state"
# Nominal pad coordinates for the marked locations used in the poke protocol.
ZONE_UV = {
    "tip_center": [0.0, 0.0],
    "tip_distal": [0.0, 0.6],
    "tip_proximal": [0.0, -0.6],
    "tip_left": [-0.6, 0.0],
    "tip_right": [0.6, 0.0],
}


def nominal_uv(count):
    """Row-major fallback in the adapter's [-1, 1] coordinate convention."""
    rows = math.isqrt(count)
    cols = math.ceil(count / rows)
    return [[2 * (index % cols) / (cols - 1) - 1, 2 * (index // cols) / (rows - 1) - 1]
            for index in range(count)]


class DryTactile:
    def __init__(self, side, hz):
        self.side = side
        self.hz = hz
        self.origin = time.time(), time.monotonic()
        self.sequence = 0
        self.random = random.Random(15)
        self.uv = {name: nominal_uv(count) for name, count in FINGER_TAXEL_COUNTS.items()}

    def read(self, finger, zone, progress):
        elapsed = self.sequence / self.hz
        self.sequence += 1
        points = {}
        u, v = ZONE_UV.get(zone, (0.0, 0.0))
        for name, coords in self.uv.items():
            pressure = 0.95 * math.sin(math.pi * progress) ** 2 if name == finger and zone in ZONE_UV else 0.0
            drift = 0.006 * math.sin(0.45 * elapsed + len(name))
            pad = []
            for index, (x, y) in enumerate(coords):
                weight = pressure * math.exp(-((x - u)**2 + (y - v)**2) / (2 * 0.28**2))
                pad.append([
                    round(0.023 * math.sin(index + axis) + drift + self.random.gauss(0.0, 0.006)
                          + coefficient * weight, 4)
                    for axis, coefficient in enumerate((0.12, -0.07, 1.0))
                ])
            points[name] = pad
        return UnifiedFrame(
            side=self.side, source="dry_run", sequence=self.sequence,
            timestamp_s=self.origin[0] + elapsed, monotonic_s=self.origin[1] + elapsed,
            motor_positions=[0] * 7, motor_current=[0] * 7, magnetic_encoders=[800] * 8,
            joints_degrees_15=[0.0] * 15, joints_valid=True,
            finger_forces_n={name: [round(sum(axis), 4) for axis in zip(*pad)] for name, pad in points.items()},
            finger_points_n=points, tactile_valid=True,
            finger_temperatures_c={
                name: round(26.5 + 0.3 * i + 0.04 * math.sin(elapsed / 3 + i), 2)
                for i, name in enumerate(FINGER_KEYS)
            },
        )


def http_frame(side):
    with urllib.request.urlopen(STATE_URL, timeout=2.0) as response:
        payload = json.load(response)
    state = payload.get("hands", {}).get(side) or {}
    if (
        not state.get("connected") or payload.get("demo") or state.get("demo")
        or not -0.1 <= time.time() - state.get("timestamp", 0) <= 1.0
    ):
        raise ValueError(f"no fresh real {side} hand at {STATE_URL}: {state.get('error') or 'check service'}")
    target = (payload.get("teleop", {}).get(side) or {}).get("motor_target")
    return frame_from_http_state(state, side, motor_target_counts=target)


def has_all_taxels(points):
    return isinstance(points, dict) and all(
        isinstance(points.get(finger), list)
        and len(points[finger]) == count
        and all(isinstance(row, list) and len(row) == 3 and all(
            isinstance(value, (int, float)) and math.isfinite(value) for value in row
        ) for row in points[finger])
        for finger, count in FINGER_TAXEL_COUNTS.items()
    )


def capture(args, log, dry, phase, *, count=None, duration=None):
    start = time.monotonic()
    deadline = start + duration if duration is not None else None
    next_poll = start
    sample_count = count if count is not None else math.ceil(duration * args.hz)
    finger = args.finger if phase == "poke" else None
    zone = args.zone if phase == "poke" else None
    last_sample = None
    captured = 0
    while True:
        if dry is not None:
            if captured >= sample_count:
                break
            progress = (captured + 0.5) / sample_count
            frame = dry.read(finger, zone, progress)
        else:
            if count is not None and captured >= count:
                break
            if deadline is not None and captured and max(next_poll, time.monotonic()) >= deadline:
                break
            time.sleep(max(0, next_poll - time.monotonic()))
            frame = http_frame(args.side)
            next_poll += 1.0 / args.hz
            now = time.monotonic()
            if next_poll <= now:
                next_poll = now + 1.0 / args.hz
            sample = (frame.sequence, frame.timestamp_s)
            if sample == last_sample:
                continue
            last_sample = sample

        if not frame.tactile_valid or not has_all_taxels(frame.finger_points_n):
            raise ValueError("expected 327 valid three-axis taxels; use the full tactile service")
        frame.meta.update(calibration_command=args.command, capture_phase=phase, sample_hz=args.hz)
        if finger is not None:
            frame.meta.update(poke_finger=finger, poke_zone=zone)
        log.write(frame.to_json() + "\n")
        log.flush()
        captured += 1
        yield frame


def baseline_statistics(frames):
    baselines = {}
    noise = {}
    temperatures = {}
    for finger, count in FINGER_TAXEL_COUNTS.items():
        baselines[finger] = []
        noise[finger] = []
        for index in range(count):
            samples = [frame.finger_points_n[finger][index] for frame in frames]
            middle = [median(axis) for axis in zip(*samples)]
            baselines[finger].append(middle)
            noise[finger].append([
                median(abs(value - center) for value in axis)
                for axis, center in zip(zip(*samples), middle)
            ])
        temps = [frame.finger_temperatures_c.get(finger) for frame in frames]
        if not all(temp is not None and math.isfinite(temp) for temp in temps):
            raise ValueError(f"missing valid temperature for {finger}")
        temperatures[finger] = median(temps)
    return {"baselines_n": baselines, "mad_n": noise, "temperatures_c": temperatures,
            "baseline_frames": len(frames)}


class PokePeaks:
    def __init__(self, args, calib):
        self.args = args
        self.baselines = calib["baselines_n"]
        self.noise = calib.get("mad_n")
        self.peaks = {}
        self.next_report = 0.0

    def observe(self, frame):
        for finger, pad in frame.finger_points_n.items():
            for index, (point, zero) in enumerate(zip(pad, self.baselines[finger])):
                delta = [value - bias for value, bias in zip(point, zero)]
                magnitude = math.hypot(*delta)
                key = finger, index
                if key not in self.peaks or magnitude > self.peaks[key][0]:
                    self.peaks[key] = magnitude, delta
        if not self.args.dry_run and time.monotonic() >= self.next_report:
            self.report(self.top())
            self.next_report = time.monotonic() + 1

    def top(self):
        regions = GMH15_TIP_REGION_IDS[self.args.side]
        ranked = sorted(self.peaks.items(), key=lambda item: item[1][0], reverse=True)
        top = []
        for (finger, index), (peak, delta) in ranked[:10]:
            noise = math.hypot(*self.noise[finger][index]) if self.noise is not None else 0
            top.append({
                "finger": finger, "local_index": index, "region_id": regions[finger],
                "delta_n": [round(value, 5) for value in delta], "peak_delta_n": round(peak, 5),
                "active": peak >= max(0.15, 6 * noise),
            })
        return top

    @staticmethod
    def report(top):
        print("Peak taxels (XYZ N): " + " | ".join(
            f"{'*' if row['active'] else ''}({row['finger']}, {row['local_index']}) "
            f"r{row['region_id']} {tuple(round(value, 3) for value in row['delta_n'])}"
            for row in top
        ), flush=True)


def load_calibration(path, side, source):
    if path.exists():
        calib = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(calib, dict) or calib.get("side", side) != side or calib.get("source", source) != source:
            raise ValueError("calibration JSON has a different side/source or invalid structure")
    else:
        calib = {}
    populated = set(GMH15_TIP_REGION_IDS[side].values())
    calib.update(side=side, source=source,
                 region_present=[index in populated for index in range(TOUCHWAM_NUM_REGIONS)])
    calib.setdefault("baselines_n", {})
    uv = calib.setdefault("taxel_uv", {})
    measured = calib.setdefault("taxel_uv_measured", {})
    for finger, count in FINGER_TAXEL_COUNTS.items():
        measured.setdefault(finger, [finger in uv] * count)
        uv.setdefault(finger, nominal_uv(count))
    calib.setdefault("axis_signs", {finger: [1, 1, 1] for finger in FINGER_KEYS})
    calib.setdefault("tangential_calibrated", False)
    calib.setdefault("poke_trials", [])
    return calib


def write_calibration(path, calib):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(calib, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def poke(args, log, dry, calib, out):
    if not has_all_taxels(calib["baselines_n"]):
        if calib["baselines_n"]:
            raise ValueError("invalid stored per-taxel baseline; run baseline again")
        if not args.non_interactive:
            input("Keep all pads unloaded for the reference capture, then press Enter. ")
        reference = list(capture(args, log, dry, "baseline", count=12))
        calib.update(baseline_statistics(reference))
        calib["baseline_jsonl"] = str(out)
    if calib.get("mad_n") is not None and not has_all_taxels(calib["mad_n"]):
        raise ValueError("invalid stored per-taxel MAD; run baseline again")

    if not args.non_interactive:
        input(f"Press Enter, then apply and release {args.finger}/{args.zone} within {args.duration:g} s. ")
    peaks = PokePeaks(args, calib)
    timestamp = None
    count = 0
    for frame in capture(args, log, dry, "poke", duration=args.duration):
        if timestamp is None:
            timestamp = frame.timestamp_s
        count += 1
        peaks.observe(frame)
    top = peaks.top()
    peaks.report(top)
    region_id = GMH15_TIP_REGION_IDS[args.side].get(args.finger)
    trial = {
        "finger": args.finger, "zone": args.zone, "region_id": region_id,
        "frames": count, "jsonl": str(out), "timestamp_s": timestamp,
        "top_taxels": top, "uv_anchor": None,
    }
    strongest = top[0]
    if args.zone in ZONE_UV and strongest["finger"] == args.finger and strongest["active"]:
        index = strongest["local_index"]
        uv = ZONE_UV[args.zone]
        trial["uv_anchor"] = {"local_index": index, "uv": uv}
        anchors = calib["taxel_uv"][args.finger]
        measured = calib["taxel_uv_measured"][args.finger]
        if not measured[index]:
            anchors[index] = uv
            measured[index] = True
        elif anchors[index] != uv:
            trial["uv_anchor"]["conflicts_with"] = anchors[index]
    calib["poke_trials"].append(trial)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("baseline", "poke", "record"):
        command = subparsers.add_parser(name)
        command.add_argument("--side", choices=("right", "left"), default="right")
        command.add_argument("--dry-run", action="store_true")
        command.add_argument("--hz", type=float, default=10.0)
        command.add_argument("--out", type=Path)
        if name != "record":
            command.add_argument("--calib-out", type=Path)
        if name == "baseline":
            command.add_argument("--frames", type=int, default=30)
        else:
            command.add_argument("--duration", type=float, default=4.0 if name == "poke" else 10.0)
        if name == "poke":
            command.add_argument("--finger", choices=(*FINGER_KEYS, "palm_neg"), required=True)
            command.add_argument("--zone", choices=(*ZONE_UV, "neg_control"))
            command.add_argument("--non-interactive", action="store_true")
    args = parser.parse_args(argv)
    if not math.isfinite(args.hz) or args.hz <= 0:
        parser.error("--hz must be finite and positive")
    if args.command == "baseline":
        if args.frames <= 0:
            parser.error("--frames must be positive")
    elif not math.isfinite(args.duration) or args.duration <= 0:
        parser.error("--duration must be finite and positive")
    if args.command == "poke":
        args.zone = args.zone or ("neg_control" if args.finger == "palm_neg" else "tip_center")
        if args.finger == "palm_neg" and args.zone != "neg_control":
            parser.error("palm_neg requires --zone neg_control")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out = args.out or Path(f"runs/calib_tactile_{args.side}_{args.command}_{stamp}.jsonl")
    dry = DryTactile(args.side, args.hz) if args.dry_run else None
    try:
        if args.command != "record":
            calib_path = args.calib_out or Path(f"config/gmh15_{args.side}_tactile_calib.json")
            if out.resolve() == calib_path.resolve():
                raise ValueError("JSONL and calibration JSON paths must be distinct")
            calib = load_calibration(calib_path, args.side, "dry_run" if args.dry_run else "real")
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("x", encoding="utf-8") as log:
            if args.command == "baseline":
                frames = list(capture(args, log, dry, "baseline", count=args.frames))
                calib.update(baseline_statistics(frames))
                calib["baseline_jsonl"] = str(out)
            elif args.command == "poke":
                poke(args, log, dry, calib, out)
            else:
                count = sum(1 for _ in capture(args, log, dry, "record", duration=args.duration))
                print(f"Recorded {count} frames: {out}")
        if args.command != "record":
            write_calibration(calib_path, calib)
            print(f"Calibration: {calib_path}; raw frames: {out}")
    except KeyboardInterrupt:
        print(f"Interrupted. Raw frames written so far: {out}", file=sys.stderr)
        return 130
    except (OSError, ValueError, TypeError, IndexError, KeyError, EOFError) as exc:
        print(f"Tactile calibration failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
