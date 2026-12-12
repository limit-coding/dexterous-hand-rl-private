"""Exercise both calibration entry points without hardware or network access."""

import io
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import hand_client  # noqa: E402
from gmh15_unified.schema import (  # noqa: E402
    FINGER_KEYS,
    FINGER_TAXEL_COUNTS,
    GMH15_TIP_REGION_IDS,
    MOTOR_MAX_COUNTS,
    TOUCHWAM_NUM_REGIONS,
    UnifiedFrame,
)
from scripts import calibrate_gmh15_kinematics as kinematics  # noqa: E402
from scripts import calibrate_gmh15_tactile as tactile  # noqa: E402


def cli(script, *args):
    result = subprocess.run(
        [sys.executable, "-B", str(ROOT / "scripts" / f"calibrate_gmh15_{script}.py"), *map(str, args)],
        cwd=ROOT, capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


def frames_at(path):
    return [UnifiedFrame.from_json(line) for line in path.read_text(encoding="utf-8").splitlines()]


def json_at(path):
    return json.loads(path.read_text(encoding="utf-8"))


def assert_kinematic_frames(frames, side, mode):
    assert frames
    for frame in frames:
        assert frame.source == "dry_run" and frame.side == side
        assert len(frame.motor_target_counts) == len(frame.motor_positions) == len(frame.motor_current) == 7
        assert all(0 <= target <= cap for target, cap in zip(frame.motor_target_counts, MOTOR_MAX_COUNTS))
        assert len(frame.magnetic_encoders) == 8
        assert frame.joints_valid and len(frame.joints_degrees_15) == 15
        assert set(frame.finger_forces_n) == set(FINGER_KEYS)
        assert frame.meta["trial_mode"] == mode
        assert frame.motor_target_counts[frame.meta["sweep_motor"] - 1] == frame.meta["step_goal"]
    assert [frame.sequence for frame in frames] == sorted({frame.sequence for frame in frames})


def test_unloaded_dry_run_uses_per_motor_caps_and_models_tendon_coupling(tmp_path):
    out = tmp_path / "unloaded.jsonl"
    cli("kinematics", "--dry-run", "--out", out)
    frames = frames_at(out)
    assert_kinematic_frames(frames, "right", "unloaded")
    summary = json_at(out.with_suffix(".summary.json"))
    assert summary["status"] == "completed" and summary["stopped"]
    assert [sweep["last_settled_count"] for sweep in summary["sweeps"]] == list(MOTOR_MAX_COUNTS)
    assert all(sweep["returned_to_baseline"] for sweep in summary["sweeps"])
    returns = [frame for frame in frames if frame.meta["phase"] == "return"]
    assert len(returns) == 7
    assert all(frame.motor_positions == summary["baseline_counts"] for frame in returns)
    index = [f for f in frames if f.meta["sweep_motor"] == 1 and f.meta["phase"] == "sweep"]
    assert 0 < index[5].joints_degrees_15[0] < index[-1].joints_degrees_15[0]
    assert index[5].joints_degrees_15[1:3] == [0, 0]
    assert all(angle > 0 for angle in index[-1].joints_degrees_15[1:3])
    assert index[-1].motor_current[0] > index[5].motor_current[0]
    try:
        from gmh15_unified.adapter import fit_coupling_from_jsonl
    except ImportError:
        assert "coupling_fit" not in summary
    else:
        assert fit_coupling_from_jsonl(out)["fingers"]["index"]["counts"][-1] == 10000
        assert summary["coupling_fit"]["fingers"]["index"]["measured_dip_pip_ratio"] == pytest.approx(75 / 80)
        assert summary["coupling_fit_frames"] == len(frames) - len(returns)


def test_thumb_cmc_dry_run_has_only_m5_and_includes_both_endpoints(tmp_path):
    out, summary_path = tmp_path / "cmc.jsonl", tmp_path / "custom.json"
    cli("kinematics", "--dry-run", "--side", "left", "--mode", "thumb_cmc",
        "--start-count", 325, "--max-count", 900, "--step", 250, "--out", out,
        "--summary-out", summary_path)
    frames = frames_at(out)
    assert_kinematic_frames(frames, "left", "thumb_cmc")
    assert {frame.meta["sweep_motor"] for frame in frames} == {5}
    assert [frame.meta["step_goal"] for frame in frames if frame.meta["phase"] == "approach"] == [250]
    sweep = [frame for frame in frames if frame.meta["phase"] == "sweep"]
    assert [frame.meta["step_goal"] for frame in sweep] == [325, 575, 825, 900]
    assert 0 < sweep[0].joints_degrees_15[12] < sweep[-1].joints_degrees_15[12]
    assert all(frame.joints_degrees_15[13:] == [0, 0] for frame in sweep)
    assert frames[-1].motor_positions == [0] * 7
    assert json_at(summary_path)["stopped"]


def test_overcurrent_stops_progress_returns_and_disables(tmp_path):
    out = tmp_path / "current.jsonl"
    cli("kinematics", "--dry-run", "--motors", 1, 2, "--step", 500,
        "--current-limit", 150, "--out", out)
    frames = frames_at(out)
    trip, retreat = frames[-2:]
    assert trip.meta["step_result"] == "current_limit"
    assert trip.motor_current[0] > 150 and trip.meta["overcurrent_motors"] == [1]
    assert trip.meta["step_goal"] < MOTOR_MAX_COUNTS[0]
    assert {frame.meta["sweep_motor"] for frame in frames} == {1}
    assert retreat.meta["phase"] == "return" and retreat.meta["step_result"] == "settled"
    assert retreat.motor_positions == retreat.motor_target_counts == [0] * 7
    summary = json_at(out.with_suffix(".summary.json"))
    assert summary["status"] == "current_limit" and summary["stopped"]
    assert summary["sweeps"][0]["last_settled_count"] < summary["sweeps"][0]["stop_count"]


def test_kinematics_completes_with_no_adapter_installed(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "gmh15_unified.adapter", None)
    out = tmp_path / "no_adapter.jsonl"
    assert kinematics.main(["--dry-run", "--mode", "loaded", "--motors", "1",
                            "--max-count", "1000", "--out", str(out)]) == 0
    summary = json_at(out.with_suffix(".summary.json"))
    assert summary["status"] == "completed" and summary["stopped"]
    assert "coupling_fit" not in summary and "coupling_fit_error" not in summary
    frames = frames_at(out)
    assert_kinematic_frames(frames, "right", "loaded")
    assert frames[-2].finger_forces_n["index"][2] > frames[0].finger_forces_n["index"][2]


@pytest.mark.parametrize(("initialized", "exit_code", "status"), [
    (False, 1, "error"), (True, 130, "interrupted"),
])
def test_real_entry_point_requires_init_and_always_stops(
    monkeypatch, tmp_path, initialized, exit_code, status,
):
    calls = []

    class MockHand(kinematics.DryHand):
        def __init__(self, side):
            calls.append(side)
            super().__init__("unloaded")

        def state(self):
            state, teleop = super().state()
            teleop["last_init_result"] = int(initialized)
            return state, teleop

        def arm(self, *, raw_motor):
            calls.append(("arm", raw_motor))
            super().arm(raw_motor=raw_motor)

        def post(self, command):
            calls.append(command["action"])
            raise KeyboardInterrupt

        def stop(self):
            calls.append("stop")
            return super().stop()

    monkeypatch.setattr(hand_client, "Hand", MockHand)
    out = tmp_path / "sweep.jsonl"
    assert kinematics.main(["--motors", "1", "--out", str(out)]) == exit_code
    assert calls == (["right", ("arm", True), "motor_target", "stop"] if initialized else ["right", "stop"])
    summary = json_at(out.with_suffix(".summary.json"))
    assert summary["stopped"] and summary["status"] == status


def assert_tactile_frames(frames, side):
    assert frames
    for frame in frames:
        assert frame.side == side and frame.tactile_valid
        assert {name: len(pad) for name, pad in frame.finger_points_n.items()} == FINGER_TAXEL_COUNTS
        assert sum(len(pad) for pad in frame.finger_points_n.values()) == 327
        assert all(len(row) == 3 for pad in frame.finger_points_n.values() for row in pad)


def test_baseline_and_pokes_merge_directly_into_touchwam_calibration(tmp_path):
    path = tmp_path / "calibration.json"
    baseline_path = tmp_path / "baseline.jsonl"
    common = ("--side", "right", "--dry-run", "--calib-out", path)
    cli("tactile", "baseline", *common, "--out", baseline_path)
    baseline_frames = frames_at(baseline_path)
    assert len(baseline_frames) == 30
    assert_tactile_frames(baseline_frames, "right")
    baseline = json_at(path)
    assert baseline["source"] == "dry_run"
    assert baseline["tangential_calibrated"] is False
    assert baseline["poke_trials"] == []
    assert set(baseline["temperatures_c"]) == set(FINGER_KEYS)
    assert len(baseline["region_present"]) == TOUCHWAM_NUM_REGIONS
    assert {index for index, present in enumerate(baseline["region_present"]) if present} == {
        31, 35, 39, 43, 47,
    }
    for finger, count in FINGER_TAXEL_COUNTS.items():
        assert baseline["axis_signs"][finger] == [1, 1, 1]
        for field, dimensions in (("baselines_n", 3), ("mad_n", 3), ("taxel_uv", 2)):
            assert len(baseline[field][finger]) == count
            assert all(len(row) == dimensions for row in baseline[field][finger])
        assert not any(baseline["taxel_uv_measured"][finger])
    z = [frame.finger_points_n["thumb"][126][2] for frame in baseline_frames]
    assert baseline["baselines_n"]["thumb"][126][2] == median(z)
    assert baseline["mad_n"]["thumb"][126][2] == median(abs(value - median(z)) for value in z)

    poke_out = tmp_path / "index.jsonl"
    printed = cli("tactile", "poke", *common, "--finger", "index", "--zone", "tip_distal",
                  "--non-interactive", "--duration", 0.8, "--out", poke_out)
    poke_frames = frames_at(poke_out)
    assert_tactile_frames(poke_frames, "right")
    assert len(poke_frames) == 8

    palm_out = tmp_path / "palm.jsonl"
    cli("tactile", "poke", *common, "--finger", "palm_neg", "--zone", "neg_control",
        "--non-interactive", "--duration", 0.4, "--out", palm_out)
    calib = json_at(path)
    assert calib["baselines_n"] == baseline["baselines_n"]
    poke, palm = calib["poke_trials"]
    assert poke["region_id"] == 35
    assert "r35" in printed and "*(index," in printed
    top = poke["top_taxels"]
    assert len(top) == 10 and top[0]["finger"] == "index" and top[0]["active"]
    assert all(item["finger"] == "index" and item["region_id"] == 35 for item in top if item["active"])
    assert len(top[0]["delta_n"]) == 3 and top[0]["delta_n"][2] > 0.5
    anchor = poke["uv_anchor"]
    assert anchor["local_index"] == top[0]["local_index"]
    assert calib["taxel_uv"]["index"][anchor["local_index"]] == [0.0, 0.6]
    assert calib["taxel_uv_measured"]["index"][anchor["local_index"]]
    assert palm["region_id"] is None and palm["uv_anchor"] is None
    assert not any(row["active"] for row in palm["top_taxels"])
    try:
        from gmh15_unified.adapter import GMH15TactileAdapter
    except ImportError:
        return
    points = GMH15TactileAdapter(path).to_touchwam_point_tensor(poke_frames[3])
    assert points["valid"].sum() == 327
    assert points["positions"][35, anchor["local_index"]].tolist() == pytest.approx(anchor["uv"])


def test_left_thumb_poke_can_bootstrap_unloaded_reference(tmp_path):
    out, calib_path = tmp_path / "thumb.jsonl", tmp_path / "thumb.json"
    cli("tactile", "poke", "--dry-run", "--side", "left", "--finger", "thumb",
        "--non-interactive", "--duration", 0.5, "--out", out, "--calib-out", calib_path)
    frames = frames_at(out)
    assert_tactile_frames(frames, "left")
    assert [frame.meta["capture_phase"] for frame in frames] == ["baseline"] * 12 + ["poke"] * 5
    assert [frame.sequence for frame in frames] == list(range(1, 18))
    poke = json_at(calib_path)["poke_trials"][0]
    assert poke["region_id"] == GMH15_TIP_REGION_IDS["left"]["thumb"] == 2
    assert poke["top_taxels"][0]["finger"] == "thumb"


def test_record_dry_run_writes_full_frames_at_configured_rate(tmp_path):
    out = tmp_path / "record.jsonl"
    cli("tactile", "record", "--dry-run", "--side", "left", "--duration", 0.5, "--hz", 16, "--out", out)
    frames = frames_at(out)
    assert_tactile_frames(frames, "left")
    assert len(frames) == 8
    assert all(frame.source == "dry_run" and frame.meta["capture_phase"] == "record" for frame in frames)
    assert frames[-1].monotonic_s - frames[0].monotonic_s == pytest.approx(7 / 16)
    assert frames[0].finger_points_n != frames[-1].finger_points_n


def test_live_record_only_reads_state_and_skips_cached_frames(monkeypatch, tmp_path):
    elapsed = 0.0
    requests = []

    def sleep(delay):
        nonlocal elapsed
        elapsed += delay

    def urlopen(url, timeout):
        requests.append(url)
        sequence = max(1, len(requests) - 1)
        state = {
            "connected": True, "timestamp": 1000 + (sequence - 1) / 10, "sequence": sequence,
            "fingers": [
                {"key": finger, "force": [0, 0, 0], "points": [[0, 0, 0]] * count, "temperature": 27.0}
                for finger, count in FINGER_TAXEL_COUNTS.items()
            ],
        }
        return io.StringIO(json.dumps({"hands": {"right": state}, "teleop": {"right": {}}}))

    monkeypatch.setattr(tactile, "time", SimpleNamespace(
        monotonic=lambda: elapsed, time=lambda: 1000 + elapsed, sleep=sleep,
    ))
    monkeypatch.setattr(tactile.urllib.request, "urlopen", urlopen)
    out = tmp_path / "live.jsonl"
    assert tactile.main(["record", "--duration", "0.35", "--out", str(out)]) == 0
    assert requests == [tactile.STATE_URL] * 4
    assert [frame.sequence for frame in frames_at(out)] == [1, 2, 3]
