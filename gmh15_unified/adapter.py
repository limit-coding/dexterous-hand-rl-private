"""Convert GMH15 motor and tactile observations to the TouchWAM conventions."""
from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Sequence
from math import ceil, isqrt
from pathlib import Path
from typing import Any

import numpy as np

from .schema import (
    FINGER_KEYS, FINGER_TAXEL_COUNTS, GMH15_ACTION_SLOTS_1BASED,
    GMH15_TIP_REGION_IDS, MOTOR_MAX_COUNTS, MOTOR_NAMES, SCHEMA_VERSION,
    TOUCHWAM_MAX_POINTS_PER_REGION, TOUCHWAM_NUM_HAND_SLOTS, TOUCHWAM_NUM_REGIONS,
    UnifiedFrame,
)


def _array(data, shape, name, dtype=np.float64):
    array = np.asarray(data, dtype=dtype)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"{name} must contain finite values with shape {shape}")
    return array


class GMH15ActionAdapter:
    """Pack normalized raw counts into the seven driven slots of a single hand."""

    def __init__(
        self,
        thumb_cmc_slot: int = 1,
        signs: tuple[float, ...] = (1.0,) * 7,
        motor_max_counts: tuple[int, ...] = MOTOR_MAX_COUNTS,
    ):
        if thumb_cmc_slot not in (1, 2):
            raise ValueError("thumb_cmc_slot must be 1 or 2")
        slots = list(GMH15_ACTION_SLOTS_1BASED)
        slots[4] = int(thumb_cmc_slot)
        self._slots = tuple(slots)
        self._indices = np.asarray(slots) - 1
        self._signs = _array(signs, (7,), "signs").copy()
        if not np.isin(self._signs, (-1, 1)).all():
            raise ValueError("signs must be +1 or -1")
        limits = _array(motor_max_counts, (7,), "motor_max_counts")
        if not ((limits == np.floor(limits)) & (limits >= 0) & (limits <= 10000)).all():
            raise ValueError("motor_max_counts must be integers in [0, 10000]")
        self._limits = limits.astype(int)

    def active_slots_1based(self) -> tuple[int, ...]:
        return self._slots

    def motors_to_slots24(self, motor_counts: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
        counts = _array(motor_counts, (7,), "motor_counts")
        slots = np.zeros(TOUCHWAM_NUM_HAND_SLOTS, dtype=np.float32)
        mask = np.zeros(slots.shape, dtype=bool)
        slots[self._indices] = np.clip(counts, 0, self._limits) / 10000.0 * self._signs
        mask[self._indices] = True
        return slots, mask

    def slots24_to_motors(self, slots24: Sequence[float]) -> list[int]:
        slots = _array(slots24, (TOUCHWAM_NUM_HAND_SLOTS,), "slots24")
        normalized = np.clip(slots[self._indices] * self._signs, 0, self._limits / 10000.0)
        return np.rint(normalized * 10000).astype(int).tolist()

    @staticmethod
    def sdk15_to_model15(joints_sdk15: Sequence[float]) -> list[float]:
        sdk = _array(joints_sdk15, (15,), "joints_sdk15")
        return sdk[12:].tolist() + sdk[:12].tolist()

    @staticmethod
    def model15_to_sdk15(joints_model15: Sequence[float]) -> list[float]:
        model = _array(joints_model15, (15,), "joints_model15")
        return model[3:].tolist() + model[:3].tolist()


def _default_uv(count: int) -> np.ndarray:
    """Row-major synthetic grid. Calibration can supply the physical taxel layout."""
    rows = isqrt(count)
    columns = ceil(count / rows)
    u, v = np.meshgrid(np.linspace(-1, 1, columns), np.linspace(-1, 1, rows))
    return np.column_stack((u.ravel(), v.ravel()))[:count].astype(np.float32)


class GMH15TactileAdapter:
    """Map SDK xyz to TouchWAM normal/row/column forces in Newtons."""

    def __init__(self, calib_path: str | Path | None = None):
        calibration = {}
        if calib_path is not None:
            with Path(calib_path).open(encoding="utf-8") as stream:
                calibration = json.load(stream)
        self._side = calibration.get("side")
        self._tangential = calibration.get("tangential_calibrated", False)
        if not isinstance(self._tangential, bool):
            raise ValueError("tangential_calibrated must be a boolean")
        self._baselines = {}
        self._uv = {}
        self._signs = {}
        for finger, count in FINGER_TAXEL_COUNTS.items():
            baseline = calibration.get("baselines_n", {}).get(finger, np.zeros((count, 3)))
            uv = calibration.get("taxel_uv", {}).get(finger, _default_uv(count))
            signs = calibration.get("axis_signs", {}).get(finger, [1, 1, 1])
            self._baselines[finger] = _array(baseline, (count, 3), "baselines_n", np.float32)
            self._uv[finger] = _array(uv, (count, 2), "taxel_uv", np.float32)
            self._signs[finger] = _array(signs, (3,), "axis_signs", np.float32)
            if np.abs(self._uv[finger]).max() > 1 or not np.isin(signs, (-1, 1)).all():
                raise ValueError(f"Invalid taxel_uv coordinates or axis_signs for {finger}")

    def _regions(self, side):
        if side not in GMH15_TIP_REGION_IDS:
            raise ValueError(f"Unknown hand side {side!r}")
        if self._side is not None and side != self._side:
            raise ValueError(f"Calibration side {self._side!r} does not match {side!r}")
        ids = GMH15_TIP_REGION_IDS[side]
        present = np.zeros(TOUCHWAM_NUM_REGIONS, dtype=bool)
        present[list(ids.values())] = True
        return ids, present

    def _points(self, frame, finger):
        raw = (frame.finger_points_n or {}).get(finger)
        if raw is None or len(raw) == 0:
            return np.empty((0, 3), dtype=np.float32)
        count = len(raw)
        if count > FINGER_TAXEL_COUNTS[finger]:
            raise ValueError(f"Too many tactile points for {finger}")
        xyz = _array(raw, (count, 3), finger, np.float32)
        corrected = (xyz - self._baselines[finger][:count]) * self._signs[finger]
        return corrected[:, [2, 0, 1]]

    def to_touchwam_region_forces(self, frame: UnifiedFrame) -> dict[str, np.ndarray]:
        """Use the SDK fingertip resultant when supplied, else sum corrected taxels.

        The per-taxel baselines apply only to the taxel readings. channel_mask
        describes calibrated channels on the hardware, independently of frame validity.
        """
        ids, present = self._regions(frame.side)
        force = np.zeros((TOUCHWAM_NUM_REGIONS, 3), dtype=np.float32)
        valid = np.zeros_like(present)
        channels = np.zeros(force.shape, dtype=bool)
        channels[present] = [True, self._tangential, self._tangential]
        if frame.tactile_valid:
            for finger, region in ids.items():
                raw = frame.finger_forces_n.get(finger)
                if raw is not None and len(raw):
                    xyz = _array(raw, (3,), finger, np.float32) * self._signs[finger]
                    force[region] = xyz[[2, 0, 1]]
                else:
                    points = self._points(frame, finger)
                    if not len(points):
                        continue
                    force[region] = points.sum(axis=0)
                valid[region] = True
        return dict(force_n=force, region_present=present, valid=valid, channel_mask=channels)

    def to_touchwam_point_tensor(self, frame: UnifiedFrame) -> dict[str, np.ndarray]:
        ids, present = self._regions(frame.side)
        shape = (TOUCHWAM_NUM_REGIONS, TOUCHWAM_MAX_POINTS_PER_REGION)
        values = np.zeros((*shape, 6), dtype=np.float32)
        positions = np.zeros((*shape, 2), dtype=np.float32)
        valid = np.zeros(shape, dtype=bool)
        measured = np.zeros(values.shape, dtype=bool)
        if frame.tactile_valid:
            for finger, region in ids.items():
                points = self._points(frame, finger)
                count = len(points)
                values[region, :count, :3] = points
                positions[region, :count] = self._uv[finger][:count]
                valid[region, :count] = True
                measured[region, :count, :3] = [True, self._tangential, self._tangential]
        return dict(values=values, positions=positions, valid=valid,
                    measured=measured, region_present=present)


def _saturation_count(counts, mcp):
    """First observed knot on a terminal plateau, allowing 0.2 deg of SDK jitter."""
    outside = np.flatnonzero(np.abs(mcp - mcp[-1]) > 0.2)
    if not outside.size:
        return None
    start = int(outside[-1]) + 1
    if start == len(counts) - 1:
        return None
    early_slope = (mcp[start] - mcp[0]) / (counts[start] - counts[0])
    late_slope = (mcp[-1] - mcp[start]) / (counts[-1] - counts[start])
    if early_slope > 0 and abs(late_slope) <= 0.1 * early_slope:
        return counts[start]
    return None


def _motor_samples(row):
    """Yield (zero-based motor, measured count, corresponding SDK joint angles)."""
    if row.get("schema_version") == SCHEMA_VERSION:
        if not row.get("joints_valid"):
            return
        counts = _array(row["motor_positions"], (7,), "motor_positions")
        joints = _array(row["joints_degrees_15"], (15,), "joints_degrees_15")
        for motor, angles in enumerate(joints[:12].reshape(4, 3)):
            yield motor, float(counts[motor]), angles
        for motor, angle in enumerate(joints[12:], start=4):
            yield motor, float(counts[motor]), [angle]
    elif "motor" in row and row.get("joints") is not None:
        motor = row["motor"] - 1
        if motor not in range(7):
            raise ValueError(f"Invalid legacy motor number {row['motor']}")
        count = float(row["pos"])
        if not np.isfinite(count):
            raise ValueError("Non-finite legacy pos")
        yield motor, count, _array(row["joints"], (3 if motor < 4 else 1,), "joints")


def fit_coupling_from_jsonl(
    jsonl_path: str | Path, *, xml_dip_pip_ratio: float = 0.52672744
) -> dict[str, Any]:
    """Fit linear interpolation knots at observed counts, averaging repeat readings.

    fingers contains sorted counts and matching angles_deg rows (MCP, PIP, DIP).
    Independent thumb axes are nested under fingers['thumb'] with one angle per
    row. Endpoint ratios and signed measured-minus-XML DIP differences are
    reported for coupled fingers. Undefined ratios and knees are None.
    """
    samples = [defaultdict(list) for _ in MOTOR_NAMES]
    with Path(jsonl_path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                for motor, count, angles in _motor_samples(json.loads(line)):
                    samples[motor][count].append(angles)

    fingers = {}
    for motor, by_count in enumerate(samples):
        if len(by_count) < 2:
            continue
        counts = sorted(by_count)
        angles = np.stack([np.mean(by_count[c], axis=0) for c in counts])
        curve = dict(counts=counts, angles_deg=angles.tolist())
        if motor < 4:
            pip, dip = angles[-1, 1:]
            ratio = float(dip / pip) if pip != 0 else None
            curve.update(
                mcp_saturation_counts=_saturation_count(counts, angles[:, 0]),
                measured_dip_pip_ratio=ratio,
                dip_error_at_pip80_deg=None if ratio is None else 80 * (ratio - xml_dip_pip_ratio),
            )
            fingers[FINGER_KEYS[motor]] = curve
        else:
            axis = MOTOR_NAMES[motor].removeprefix("thumb_")
            fingers.setdefault("thumb", {})[axis] = curve
    return dict(xml_dip_pip_ratio=xml_dip_pip_ratio, fingers=fingers)
