"""Target generator and the pass-rule formulas (NOTES.md)."""
import numpy as np
import pytest

from arm_kinematics import control_loop, experiment
from arm_kinematics.experiment import make_targets, passed, tol_from_calibration
from arm_kinematics.fk import forward_kinematics
from arm_kinematics.mujoco_chain import chain_from_mujoco
from conftest import GRIPPER_SITE

SEED = 5  # any seed that is not the test or calibration seed


@pytest.fixture(scope="module")
def chain(so101_model):
    return chain_from_mujoco(so101_model, GRIPPER_SITE)


@pytest.fixture(scope="module")
def home_tip(chain):
    return forward_kinematics(chain, np.zeros(chain.n_joints))[:3, 3]


def test_targets_follow_the_rule(chain, home_tip):
    targets, angles = make_targets(chain, 50, SEED, home_tip)
    assert targets.shape == (50, 3) and angles.shape == (50, chain.n_joints)
    assert np.all(targets[:, 2] >= 0.05)
    assert np.all(targets[:, :2] @ home_tip[:2] > 0)  # in front
    assert np.all(angles >= [j.lower for j in chain.joints])
    assert np.all(angles <= [j.upper for j in chain.joints])
    for target, q in zip(targets, angles):
        np.testing.assert_allclose(target, forward_kinematics(chain, q)[:3, 3], atol=1e-12)


def test_targets_are_repeatable_and_depend_on_the_seed(chain, home_tip):
    a, _ = make_targets(chain, 5, SEED, home_tip)
    b, _ = make_targets(chain, 5, SEED, home_tip)
    c, _ = make_targets(chain, 5, SEED + 1, home_tip)
    np.testing.assert_array_equal(a, b)
    assert not np.allclose(a, c)


def test_calibration_targets_are_not_test_targets(chain, home_tip):
    """Builds the two target sets (FK only, no trial is run)."""
    test, _ = make_targets(chain, experiment.N_TEST, experiment.TEST_SEED, home_tip)
    cal, _ = make_targets(chain, experiment.N_CALIBRATION, experiment.CALIBRATION_SEED, home_tip)
    distances = np.linalg.norm(test[:, None, :] - cal[None, :, :], axis=2)
    assert distances.min() > 1e-6


def test_targets_give_up_when_impossible(chain, home_tip):
    with pytest.raises(RuntimeError):
        make_targets(chain, 3, SEED, home_tip, min_z=10.0)


@pytest.mark.parametrize(
    "errors_mm, tol_mm",
    [([1.1, 0.4, 0.9], 3), ([1.0], 2), ([0.1], 1), ([10.0], 20)],
)
def test_tol_is_twice_the_worst_rounded_up(errors_mm, tol_mm):
    assert tol_from_calibration(np.array(errors_mm) / 1000) == pytest.approx(tol_mm / 1000)


@pytest.mark.parametrize("errors", [[0.001, 0.0105], [], [np.nan]], ids=["over_10mm", "empty", "nan"])
def test_tol_refuses(errors):
    with pytest.raises(ValueError):
        tol_from_calibration(errors)


def test_pass_needs_24():
    assert passed(25) and passed(24)
    assert not passed(23)


def test_loop_constants_match_the_rule():
    assert control_loop.RAMP_STEP == pytest.approx(0.05 * control_loop.CONTROL_DT)
    assert control_loop.CONTROL_DT == pytest.approx(1 / 50)
    assert control_loop.HOLD_TICKS * control_loop.CONTROL_DT == pytest.approx(0.2)
    assert control_loop.TIMEOUT_TICKS * control_loop.CONTROL_DT == pytest.approx(3.0)
    assert control_loop.SPEED_TOL == 0.05
    assert (experiment.N_TEST, experiment.N_CALIBRATION, experiment.PASS_MIN_REACHED) == (25, 3, 24)
    assert (experiment.MIN_Z, experiment.MAX_CALIBRATION_ERROR) == (0.05, 0.010)
