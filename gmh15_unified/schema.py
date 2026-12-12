"""Shared schema and constants for GMH15 Sim-Real & TouchWAM unification.

Conventions verified against:
- PaXini DexH15 SDK 3.9.0 / mac_driver/tactile_server.py (327 taxels = 50*4 + 127)
- TouchWAM (arXiv:2612.09653) touchwam_regions_67_v3 & 24-slot hand action protocol
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import time
from typing import Any

SCHEMA_VERSION = "gmh15.unified.v1"

TOUCHWAM_NUM_REGIONS = 67
TOUCHWAM_MAX_POINTS_PER_REGION = 127
TOUCHWAM_NUM_HAND_SLOTS = 24

# Canonical finger order matching SDK FingerType 1..5 and tactile_server.py
FINGER_KEYS: tuple[str, ...] = ("index", "middle", "ring", "pinky", "thumb")
FINGER_TAXEL_COUNTS: dict[str, int] = {
    "index": 50,
    "middle": 50,
    "ring": 50,
    "pinky": 50,
    "thumb": 127,
}
TOTAL_TAXELS_PER_HAND = sum(FINGER_TAXEL_COUNTS.values())  # 327

# TouchWAM touchwam_regions_67_v3 canonical IDs for the 5 GMH15 fingertip pads
GMH15_TIP_REGION_IDS: dict[str, dict[str, int]] = {
    "left": {
        "thumb": 2,
        "index": 6,
        "middle": 10,
        "ring": 14,
        "pinky": 18,
    },
    "right": {
        "thumb": 31,
        "index": 35,
        "middle": 39,
        "ring": 43,
        "pinky": 47,
    },
}

# Motor order M1..M7 (0-indexed 0..6)
MOTOR_NAMES: tuple[str, ...] = (
    "index",
    "middle",
    "ring",
    "pinky",
    "thumb_cmc",
    "thumb_mcp",
    "thumb_ip",
)

# Verified software upper bounds (counts) from hardware sweep (M6/M7 below mechanical end stops)
MOTOR_MAX_COUNTS: tuple[int, ...] = (10000, 10000, 10000, 10000, 10000, 7200, 7700)

# Default 1-based TouchWAM 24-slot indices for M1..M7:
#   M1 index -> 6 (index_MCP_FE)
#   M2 middle -> 10 (middle_MCP_FE)
#   M3 ring -> 14 (ring_MCP_FE)
#   M4 pinky -> 19 (pinky_MCP_FE; 18 is pinky_CMC)
#   M5 thumb_cmc -> 1 (thumb_CMC_FE; override to 2 if hardware test confirms AA)
#   M6 thumb_mcp -> 3 (thumb_MCP_FE)
#   M7 thumb_ip -> 5 (thumb_IP)
GMH15_ACTION_SLOTS_1BASED: tuple[int, ...] = (6, 10, 14, 19, 1, 3, 5)

_FINGER_ALIASES: dict[str, str] = {
    "index": "index",
    "食指": "index",
    "middle": "middle",
    "中指": "middle",
    "ring": "ring",
    "无名指": "ring",
    "pinky": "pinky",
    "little": "pinky",
    "小指": "pinky",
    "thumb": "thumb",
    "拇指": "thumb",
}


def normalize_finger_key(name: str) -> str:
    """Normalize English/Chinese/alias finger names to canonical FINGER_KEYS."""
    key = _FINGER_ALIASES.get(str(name).strip().lower())
    if key is None:
        key = _FINGER_ALIASES.get(str(name).strip())
    if key is None:
        raise ValueError(f"Unknown GMH15 finger name: {name!r}")
    return key


@dataclass
class UnifiedFrame:
    """Single synchronized GMH15 observation/command frame for Sim, Real, and Dry-Run."""

    side: str
    source: str = "real"  # "real" | "sim" | "dry_run"
    schema_version: str = SCHEMA_VERSION
    timestamp_s: float = field(default_factory=time.time)
    monotonic_s: float = field(default_factory=time.monotonic)
    sequence: int = 0
    read_ms: float | None = None
    age_ms: float | None = None

    motor_target_counts: list[int] | None = None
    motor_positions: list[int] = field(default_factory=lambda: [0] * 7)
    motor_current: list[int] | None = None
    magnetic_encoders: list[int] | None = None

    # SDK 15-joint order: [index(0..2), middle(3..5), ring(6..8), pinky(9..11), thumb(12..14)]
    joints_degrees_15: list[float] = field(default_factory=list)
    joints_valid: bool = False

    # Tactile in Newtons (SDK unit 0.1 N already converted)
    finger_forces_n: dict[str, list[float]] = field(default_factory=dict)
    finger_points_n: dict[str, list[list[float]]] | None = None
    finger_temperatures_c: dict[str, float] = field(default_factory=dict)
    tactile_valid: bool = False

    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "UnifiedFrame":
        return cls(**data)

    @classmethod
    def from_json(cls, line: str) -> "UnifiedFrame":
        return cls.from_dict(json.loads(line))


def frame_from_http_state(
    hand_state: dict[str, Any],
    side: str,
    *,
    source: str = "real",
    motor_target_counts: list[int] | None = None,
    include_points: bool = True,
    extra_meta: dict[str, Any] | None = None,
) -> UnifiedFrame:
    """Convert `/api/state` hands[side] JSON dict into a UnifiedFrame."""
    side_norm = side.strip().lower()
    if side_norm not in ("left", "right"):
        raise ValueError(f"side must be 'left' or 'right', got {side!r}")

    motors_raw = hand_state.get("motor_positions") or [0] * 7
    motors = [int(v) for v in motors_raw[:7]]
    if len(motors) < 7:
        motors.extend([0] * (7 - len(motors)))

    cur_raw = hand_state.get("motor_current")
    motor_current = [int(v) for v in cur_raw[:7]] if cur_raw else None

    enc_raw = hand_state.get("magnetic_encoders")
    magnetic_encoders = [int(v) for v in enc_raw] if enc_raw else None

    joints_raw = hand_state.get("joints_degrees") or []
    joints_valid = len(joints_raw) == 15 and not hand_state.get("joint_error")
    joints_15 = [float(v) for v in joints_raw] if len(joints_raw) == 15 else []

    finger_forces: dict[str, list[float]] = {}
    finger_points: dict[str, list[list[float]]] = {}
    finger_temps: dict[str, float] = {}

    for f in hand_state.get("fingers") or []:
        raw_name = f.get("key") or f.get("name")
        if not raw_name:
            continue
        fkey = normalize_finger_key(raw_name)
        force = f.get("force")
        if force and len(force) == 3:
            finger_forces[fkey] = [float(force[0]), float(force[1]), float(force[2])]
        if "temperature" in f and f["temperature"] is not None:
            finger_temps[fkey] = float(f["temperature"])
        if include_points and f.get("points"):
            pts = f["points"]
            finger_points[fkey] = [[float(p[0]), float(p[1]), float(p[2])] for p in pts]

    tactile_valid = len(finger_forces) == 5
    if include_points and finger_points:
        tactile_valid = tactile_valid and all(
            len(finger_points.get(k, [])) == FINGER_TAXEL_COUNTS[k] for k in FINGER_KEYS
        )

    meta: dict[str, Any] = {
        "sn": hand_state.get("sn"),
        "hardware_version": hand_state.get("hardware_version"),
        "motor_enabled": hand_state.get("motor_enabled"),
        "joint_error": hand_state.get("joint_error"),
        "calibrated_this_session": hand_state.get("calibrated_this_session"),
    }
    if extra_meta:
        meta.update(extra_meta)

    return UnifiedFrame(
        side=side_norm,
        source=source,
        timestamp_s=float(hand_state.get("timestamp") or time.time()),
        monotonic_s=time.monotonic(),
        sequence=int(hand_state.get("sequence") or 0),
        read_ms=float(hand_state["read_ms"]) if hand_state.get("read_ms") is not None else None,
        age_ms=float(hand_state["age_ms"]) if hand_state.get("age_ms") is not None else None,
        motor_target_counts=[int(v) for v in motor_target_counts] if motor_target_counts is not None else None,
        motor_positions=motors,
        motor_current=motor_current,
        magnetic_encoders=magnetic_encoders,
        joints_degrees_15=joints_15,
        joints_valid=joints_valid,
        finger_forces_n=finger_forces,
        finger_points_n=finger_points if (include_points and finger_points) else None,
        finger_temperatures_c=finger_temps,
        tactile_valid=tactile_valid,
        meta=meta,
    )
