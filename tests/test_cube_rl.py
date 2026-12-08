"""Regressions for the newly introduced dynamics, controls and success metric."""
import numpy as np
import pytest
import torch
import json
from pathlib import Path

from cube_rl.env import CubeEnv, EnvConfig, angle_error
from cube_rl.scene import SceneConfig, build, measured_joints


def test_quaternion_metric_at_pi_and_antipodes():
    goal = torch.tensor([[1.0, 0, 0, 0]])
    assert angle_error(goal, -goal).item() == 0
    assert angle_error(goal, torch.tensor([[0.0, 1, 0, 0]])).item() == pytest.approx(np.pi)


def test_control_ablation_has_identical_physics():
    coupled = build(SceneConfig(control="measured7"))
    independent = build(SceneConfig(control="independent15"))
    for field in ("body_mass", "body_inertia", "geom_friction", "geom_size",
                  "actuator_gainprm", "actuator_biasprm", "actuator_forcerange"):
        np.testing.assert_array_equal(getattr(coupled, field), getattr(independent, field))
    assert coupled.nexclude == independent.nexclude == 5
    assert build(SceneConfig(control="tendon7")).nu == 7


def test_measured_targets_match_existing_curve():
    env = CubeEnv(EnvConfig(num_envs=3, backend="cpu", device="cpu"))
    values = np.array([[0, 0.1, 0.8, 1, 0.5, 0.5, 0.5],
                       [0.9, 0.7, 0.3, 0.5, 0, 0, 0], [1] * 7])
    env.target[:] = env.tensor(values)
    np.testing.assert_allclose(env.joint_targets().numpy(),
                               np.stack([measured_joints(row) for row in values]), atol=2e-6)


@pytest.mark.parametrize("control", ["measured7", "independent15", "tendon7"])
def test_hold_is_stable_and_does_not_count_as_reorientation(control):
    env = CubeEnv(EnvConfig(scene={"control": control}, num_envs=2,
                            backend="cpu", device="cpu", episode_seconds=1))
    for _ in range(50):
        observation, reward, done, info = env.step(torch.zeros(2, env.action_dim))
        assert torch.isfinite(observation).all()
        assert not info["drop"].any()
        assert not info["reached"].any()
    assert done.all() and info["timeout"].all()
    assert (info["age"] == 50).all()
    assert (env.age == 0).all()
    assert not torch.equal(info["terminal_observation"], observation)


@pytest.mark.parametrize("control", ["measured7", "tendon7"])
def test_pilot_initialization_has_multiple_fingertip_contacts(control):
    config = json.loads((Path(__file__).parents[1] / "config/cube_rl/pilot.json").read_text())["env"]
    config.update(num_envs=2, device="cpu", backend="cpu")
    config["scene"]["control"] = control
    env = CubeEnv(EnvConfig(**config))
    cube = env.model.geom("cube_collision").id
    for _ in range(100):
        _, _, _, info = env.step(torch.zeros(2, env.action_dim))
        assert not info["drop"].any()
    for data in env.sim.data:
        tips = set()
        for contact in data.contact:
            if cube not in (contact.geom1, contact.geom2) or contact.efc_address < 0:
                continue
            other = contact.geom2 if contact.geom1 == cube else contact.geom1
            name = env.model.body(env.model.geom_bodyid[other]).name
            assert name != "right_palm_link"
            if "tactile" in name:
                tips.add(name)
        assert len(tips) >= 3
