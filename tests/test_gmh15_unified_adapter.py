"""Check the GMH15 adapter against the wire layouts and recorded hardware sweep."""
import json
from pathlib import Path
import sys
from unittest.mock import mock_open, patch

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gmh15_unified import MOTOR_MAX_COUNTS, UnifiedFrame
from gmh15_unified.adapter import GMH15ActionAdapter, GMH15TactileAdapter, fit_coupling_from_jsonl


@pytest.mark.parametrize("cmc", [1, 2])
def test_active_slots_and_clipped_roundtrip(cmc):
    signs = (-1, 1, -1, 1, -1, 1, -1)
    adapter = GMH15ActionAdapter(thumb_cmc_slot=cmc, signs=signs)
    indices = np.array([6, 10, 14, 19, cmc, 3, 5]) - 1
    assert adapter.active_slots_1based() == tuple(indices + 1)
    rng = np.random.default_rng(42)
    for counts in rng.integers(-250, 10501, size=(100, 7)):
        slots, mask = adapter.motors_to_slots24(counts)
        assert slots.shape == mask.shape == (24,)
        assert slots.dtype == np.float32 and mask.dtype == bool
        np.testing.assert_array_equal(np.flatnonzero(mask), sorted(indices))
        assert not slots[~mask].any()
        clipped = np.clip(counts, 0, MOTOR_MAX_COUNTS)
        np.testing.assert_allclose(slots[indices], clipped * signs / 10000)
        slots[~mask] = 100
        assert adapter.slots24_to_motors(slots) == clipped.tolist()


def test_high_counts_preserve_each_step_and_decoder_clips():
    adapter = GMH15ActionAdapter()
    indices = np.array([6, 10, 14, 19, 1, 3, 5]) - 1
    previous = np.zeros(7)
    for step in (6700, 6701, 7199, 7200, 7699, 7700, 9999, 10000):
        counts = np.minimum(step, MOTOR_MAX_COUNTS)
        slots, _ = adapter.motors_to_slots24(counts)
        assert np.all(slots[indices[:5]] > previous[:5])
        assert adapter.slots24_to_motors(slots) == counts.tolist()
        previous = slots[indices]
    assert adapter.slots24_to_motors([1.5] * 24) == list(MOTOR_MAX_COUNTS)
    assert adapter.slots24_to_motors([-1] * 24) == [0] * 7
    limits = (100, 200, 300, 400, 500, 600, 700)
    limited = GMH15ActionAdapter(motor_max_counts=limits, signs=(-1,) * 7)
    assert limited.slots24_to_motors([-5] * 24) == list(limits)
    assert limited.slots24_to_motors(limited.motors_to_slots24([800] * 7)[0]) == list(limits)


@pytest.mark.parametrize("kwargs", [
    {"thumb_cmc_slot": 0}, {"thumb_cmc_slot": 3}, {"signs": (1,) * 6},
    {"signs": (0,) * 7}, {"motor_max_counts": (-1,) * 7},
])
def test_invalid_action_configuration(kwargs):
    with pytest.raises(ValueError):
        GMH15ActionAdapter(**kwargs)


def test_joint_order_and_lengths():
    adapter = GMH15ActionAdapter()
    sdk = np.arange(15) + 0.25
    model = sdk[12:].tolist() + sdk[:12].tolist()
    assert adapter.sdk15_to_model15(sdk) == model
    assert adapter.model15_to_sdk15(model) == sdk.tolist()
    for reorder in (adapter.sdk15_to_model15, adapter.model15_to_sdk15):
        for length in (14, 16):
            with pytest.raises(ValueError):
                reorder([0] * length)
    with pytest.raises(ValueError):
        adapter.motors_to_slots24([0] * 6)
    with pytest.raises(ValueError):
        adapter.slots24_to_motors([0] * 25)


@pytest.mark.parametrize(("side", "ids"), [
    ("left", [6, 10, 14, 18, 2]), ("right", [35, 39, 43, 47, 31]),
])
def test_single_hand_layout_and_default_channels(side, ids):
    names = ["index", "middle", "ring", "pinky", "thumb"]
    frame = UnifiedFrame(side=side, tactile_valid=True, finger_points_n={
        finger: [[i, i+1, i+2]] * (127 if finger == "thumb" else 50)
        for i, finger in enumerate(names, start=1)
    })
    adapter = GMH15TactileAdapter()
    points = adapter.to_touchwam_point_tensor(frame)
    region = adapter.to_touchwam_region_forces(frame)
    assert region["force_n"].shape == region["channel_mask"].shape == (67, 3)
    assert region["valid"].shape == (67,)
    assert points["values"].shape == points["measured"].shape == (67, 127, 6)
    assert points["valid"].shape == (67, 127)
    assert points["positions"].shape == (67, 127, 2)
    for data in (points, region):
        assert data["region_present"].shape == (67,)
        assert np.flatnonzero(data["region_present"]).tolist() == sorted(ids)
        for key, array in data.items():
            assert array.dtype == (np.float32 if key in ("values", "positions", "force_n") else bool)
            assert not array[~data["region_present"]].any()
    np.testing.assert_array_equal(region["valid"], region["region_present"])
    np.testing.assert_array_equal(region["channel_mask"][:, 0], region["region_present"])
    assert not region["channel_mask"][:, 1:].any()
    np.testing.assert_array_equal(points["valid"], points["measured"][:, :, 0])
    assert not points["measured"][:, :, 1:].any()
    assert not points["values"][:, :, 3:].any()
    assert not points["values"][~points["valid"]].any()
    assert not points["positions"][~points["valid"]].any()
    for i, rid in enumerate(ids, start=1):
        n = 127 if i == 5 else 50
        np.testing.assert_array_equal(points["valid"][rid], np.arange(127) < n)
        xyz = [i+2, i, i+1]
        np.testing.assert_array_equal(points["values"][rid, :n, :3], np.tile(xyz, (n, 1)))
        np.testing.assert_array_equal(region["force_n"][rid], np.multiply(n, xyz))
        uv = points["positions"][rid, :n]
        assert np.abs(uv).max() <= 1
        assert np.unique(uv, axis=0).shape == (n, 2)


@pytest.mark.parametrize("tangential", [False, True])
def test_calibration_and_missing_finger_fields(tangential):
    baseline = np.arange(150).reshape(50, 3) / 4
    uv = np.column_stack((np.linspace(-1, 1, 50), np.linspace(1, -1, 50)))
    calib = dict(side="right", baselines_n={"index": baseline.tolist()},
                 taxel_uv={"index": uv.tolist()}, axis_signs={"index": [-1, 1, -1]},
                 tangential_calibrated=tangential)
    with patch.object(Path, "open", mock_open(read_data=json.dumps(calib))):
        adapter = GMH15TactileAdapter("calibration.json")
    frame = UnifiedFrame(side="right", tactile_valid=True,
                         finger_points_n={"index": (baseline + [4, 5, 6]).tolist(),
                                          "thumb": [[3, 2, 1]] * 127})
    points = adapter.to_touchwam_point_tensor(frame)
    region = adapter.to_touchwam_region_forces(frame)
    np.testing.assert_array_equal(points["values"][35, :50, :3], np.tile([-6, -4, 5], (50, 1)))
    np.testing.assert_allclose(points["positions"][35, :50], uv)
    np.testing.assert_array_equal(region["force_n"][35], [-300, -200, 250])
    np.testing.assert_array_equal(region["force_n"][31], [127, 381, 254])
    assert region["valid"].sum() == 2
    assert points["valid"].sum() == 177
    channels = [True, tangential, tangential]
    np.testing.assert_array_equal(region["channel_mask"][35], channels)
    np.testing.assert_array_equal(points["measured"][35, :50], np.tile(channels + [False]*3, (50, 1)))
    frame.finger_forces_n["index"] = [7, 8, 9]
    np.testing.assert_array_equal(adapter.to_touchwam_region_forces(frame)["force_n"][35],
                                  [-9, -7, 8])
    with pytest.raises(ValueError, match="side"):
        adapter.to_touchwam_point_tensor(UnifiedFrame(side="left"))


def test_force_only_partial_points_and_stale_frame():
    adapter = GMH15TactileAdapter()
    frame = UnifiedFrame(side="left", tactile_valid=True, finger_forces_n={"index": [3, 4, 5]},
                         finger_points_n={"middle": [[2, 1, 3]], "pinky": []})
    region = adapter.to_touchwam_region_forces(frame)
    np.testing.assert_array_equal(np.flatnonzero(region["valid"]), [6, 10])
    np.testing.assert_array_equal(region["force_n"][6], [5, 3, 4])
    points = adapter.to_touchwam_point_tensor(frame)
    np.testing.assert_array_equal(np.argwhere(points["valid"]), [[10, 0]])
    frame.tactile_valid = False
    region = adapter.to_touchwam_region_forces(frame)
    points = adapter.to_touchwam_point_tensor(frame)
    assert not region["valid"].any()
    assert not points["valid"].any() and not points["measured"].any()
    assert region["region_present"].sum() == points["region_present"].sum() == 5


def test_unified_coupling_interpolation_knots_and_endpoint():
    rows = []
    for count in [10000, 0, 7000, 4000, 4000]:
        # True plateau on index, linear MCP on middle, zero endpoint PIP on ring.
        index = [min(count, 7000)/100, max(count-7000, 0)/37.5, max(count-7000, 0)/40]
        if count == 4000:
            index[0] += 1 if len(rows) == 3 else -1
        joints = index + [count/200, count/250, count/500] + [1, 0, 0] + [0]*3
        rows.append(UnifiedFrame(side="right", motor_positions=[count]*3 + [0, count//2, 0, 0],
                                 joints_valid=True, joints_degrees_15=joints + [count/100, 0, 0],
                                 motor_target_counts=[9999]*7).to_json())
    rows.append(UnifiedFrame(side="right", motor_positions=[20000]*7, joints_valid=False,
                             joints_degrees_15=[999]*15).to_json())
    with patch.object(Path, "open", mock_open(read_data="\n".join(rows))):
        report = fit_coupling_from_jsonl("frames.jsonl", xml_dip_pip_ratio=0.5)
    json.dumps(report, allow_nan=False)
    assert report["xml_dip_pip_ratio"] == 0.5
    fingers = report["fingers"]
    assert set(fingers) == {"index", "middle", "ring", "thumb"}
    index = fingers["index"]
    assert index["counts"] == [0, 4000, 7000, 10000]
    assert index["angles_deg"] == [[0, 0, 0], [40, 0, 0], [70, 0, 0], [70, 80, 75]]
    assert index["mcp_saturation_counts"] == 7000
    assert index["measured_dip_pip_ratio"] == 75/80
    assert index["dip_error_at_pip80_deg"] == 35
    assert fingers["middle"]["mcp_saturation_counts"] is None
    assert fingers["middle"]["dip_error_at_pip80_deg"] == 0
    assert fingers["ring"]["dip_error_at_pip80_deg"] is None
    assert fingers["thumb"]["cmc"]["counts"] == [0, 2000, 3500, 5000]
    assert fingers["thumb"]["cmc"]["angles_deg"] == [[0], [40], [70], [100]]


def test_legacy_sweep_without_hardware_file():
    rows = [
        {"motor": 4, "pos": 100, "joints": [10, 0, 0]},
        {"motor": 4, "pos": 400, "joints": [40, 20, 15]},
        {"motor": 7, "pos": 100, "joints": [1]},
        {"motor": 7, "pos": 400, "joints": [4]},
        {"motor": 4, "pos": 9999, "joints": None},
        {"summary": {"little": {"pos": 400}}},
    ]
    with patch.object(Path, "open", mock_open(read_data="\n".join(map(json.dumps, rows)))):
        fingers = fit_coupling_from_jsonl("legacy.jsonl")["fingers"]
    assert set(fingers) == {"pinky", "thumb"}
    assert fingers["pinky"]["counts"] == [100, 400]
    assert fingers["pinky"]["angles_deg"] == [[10, 0, 0], [40, 20, 15]]
    assert fingers["pinky"]["measured_dip_pip_ratio"] == 0.75
    assert fingers["thumb"] == {"ip": {"counts": [100, 400], "angles_deg": [[1], [4]]}}


def test_real_legacy_motor_range():
    path = ROOT / "runs" / "motor_range.jsonl"
    if not path.is_file():
        pytest.skip("Hardware sweep absent")
    report = fit_coupling_from_jsonl(path)
    fingers = report["fingers"]
    middle = fingers["middle"]
    assert middle["counts"][-1] == 9984
    assert middle["angles_deg"][-1] == [80, 80, 75]
    assert middle["mcp_saturation_counts"] == 6707
    assert middle["measured_dip_pip_ratio"] == pytest.approx(75 / 80)
    assert middle["dip_error_at_pip80_deg"] == pytest.approx(75 - 80 * 0.52672744)
    for name in ("ring", "pinky"):
        assert fingers[name]["angles_deg"][-1] == [80, 80, 74.7]
    assert set(fingers["thumb"]) == {"cmc", "mcp", "ip"}
    assert fingers["thumb"]["cmc"]["angles_deg"][-1] == [109.2]
