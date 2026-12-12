"""Unified GMH15 (PaXini DexH15) Sim-Real & TouchWAM adapter package."""
from .schema import (
    FINGER_KEYS,
    FINGER_TAXEL_COUNTS,
    GMH15_ACTION_SLOTS_1BASED,
    GMH15_TIP_REGION_IDS,
    MOTOR_MAX_COUNTS,
    MOTOR_NAMES,
    SCHEMA_VERSION,
    TOUCHWAM_MAX_POINTS_PER_REGION,
    TOUCHWAM_NUM_HAND_SLOTS,
    TOUCHWAM_NUM_REGIONS,
    UnifiedFrame,
    frame_from_http_state,
    normalize_finger_key,
)

__all__ = [
    "FINGER_KEYS",
    "FINGER_TAXEL_COUNTS",
    "GMH15_ACTION_SLOTS_1BASED",
    "GMH15_TIP_REGION_IDS",
    "MOTOR_MAX_COUNTS",
    "MOTOR_NAMES",
    "SCHEMA_VERSION",
    "TOUCHWAM_MAX_POINTS_PER_REGION",
    "TOUCHWAM_NUM_HAND_SLOTS",
    "TOUCHWAM_NUM_REGIONS",
    "UnifiedFrame",
    "frame_from_http_state",
    "normalize_finger_key",
]
