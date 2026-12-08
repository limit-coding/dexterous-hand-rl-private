"""Stage-A checks for the GMH15 Isaac Gym task math (runs without Isaac Gym)."""
import importlib.util
import math
from pathlib import Path

import pytest
import torch

_PATH = (Path(__file__).resolve().parents[1]
         / "patches/simtoolreal_gmh15/isaacgymenvs/tasks/gmh15_cube_terms.py")
_spec = importlib.util.spec_from_file_location("gmh15_cube_terms", _PATH)
T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T)


def random_quats(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.nn.functional.normalize(torch.randn((n, 4), generator=g), dim=-1)


def test_goal_is_requested_angle_away_about_axis():
    current = random_quats(64)
    axis = torch.nn.functional.normalize(torch.randn((64, 3)), dim=-1)
    goal = T.quat_multiply(T.axis_angle_quat(axis, math.radians(15)), current)
    torch.testing.assert_close(T.geodesic_angle(current, goal),
                               torch.full((64,), math.radians(15)), atol=1e-5, rtol=0)
    rotation = T.signed_rotation_about(current, goal, axis)
    torch.testing.assert_close(rotation, torch.full((64,), math.radians(15)), atol=1e-5, rtol=0)
    torch.testing.assert_close(T.signed_rotation_about(current, goal, -axis), -rotation)


def test_metrics_are_sign_invariant_and_chord_matches_angle():
    q, g = random_quats(32, 1), random_quats(32, 2)
    torch.testing.assert_close(T.geodesic_angle(q, g), T.geodesic_angle(-q, g))
    torch.testing.assert_close(T.chordal_error(q, g), 2 * torch.sin(T.geodesic_angle(q, g) / 2),
                               atol=1e-5, rtol=0)


@pytest.mark.parametrize("target, tolerance", [(45, 50), (45, 45), (15, 10)])
def test_stationary_shortcut_configs_are_rejected(target, tolerance):
    # The first-round curriculum (45 deg goals, 50 deg start tolerance) must fail.
    with pytest.raises(ValueError):
        T.validate_goal_tolerances(target, 5, tolerance)


def test_stage_a_config_is_accepted():
    T.validate_goal_tolerances(15, 5, 5, 0)


def _terms(angle, prev_angle, **kw):
    n = angle.shape[0]
    base = dict(distance=torch.zeros(n), reached=torch.zeros(n, dtype=torch.bool),
                drop=torch.zeros(n, dtype=torch.bool), action=torch.zeros((n, 7)),
                prev_action=torch.zeros((n, 7)), joint_velocity=torch.zeros((n, 15)))
    base.update(kw)
    return T.dense_reward_terms(angle, 2*torch.sin(angle/2), 2*torch.sin(prev_angle/2),
                                weights=T.DENSE_DEFAULTS, **base)


def test_retreat_then_recovery_is_paid_back():
    # Legacy best-so-far shaping paid nothing for recovering lost ground.
    a, b = torch.tensor([.2]), torch.tensor([.3])
    retreat, recover = _terms(b, a)["rot_progress"], _terms(a, b)["rot_progress"]
    assert retreat < 0 < recover
    torch.testing.assert_close(retreat + recover, torch.zeros(1))


def test_zero_motion_earns_less_than_reaching_and_drop_is_worst():
    w = T.DENSE_DEFAULTS
    start = torch.tensor([math.radians(15)])
    still = sum(_terms(start, start).values())
    near = sum(_terms(torch.tensor([.02]), torch.tensor([.02])).values())
    assert near > 2 * still
    dropped = sum(_terms(start, start, drop=torch.tensor([True])).values())
    assert dropped < 0 < still
    # Success bonus dominates holding still for an entire 500-step episode.
    assert w["successBonus"] > 500 * still.item()


def test_translation_within_free_radius_is_free():
    angle = torch.tensor([.1, .1])
    terms = _terms(angle, angle, distance=torch.tensor([.009, .03]))
    assert terms["position"][0] == 0 and terms["position"][1] < 0
