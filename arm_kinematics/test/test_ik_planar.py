"""IK on the 2-link planar arm from test_fk_planar (L1 = 2, L2 = 1). Target (1, 2).

Two joint answers reach this target: elbow-up (90 deg, -90 deg) and elbow-down
(atan2(3, 4), 90 deg). The start pose decides which one the solver finds.

The numbers match NOTES.md. These fail with NotImplementedError until you write solve_ik.

The ``check_*`` helpers at the top are shared with test_ik_so101.py.
"""
import numpy as np
import pytest

from arm_kinematics.fk import forward_kinematics
from arm_kinematics.ik import solve_ik
from test_fk_planar import planar_chain

TOL = 1e-3  # NOTES.md: success = tip within 1 mm
MAX_ITERS = 200  # NOTES.md (Calibration): 200 iterations per attempt
RESTARTS = 5  # NOTES.md (Calibration): up to 5 restarts
# Third random generator: draws the restart starts inside solve_ik. Separate from the
# target and start-pose generators in test_ik_so101.py.
RESTART_SEED = 2
# The two answers differ by more than 0.3 rad, so 0.01 rad cannot mix them up. A tip error
# of 1 mm is about 1e-3 rad of joint error on this arm, so 0.01 is easy for a correct solver.
ANGLE_ATOL = 0.01

TARGET = np.array([1.0, 2.0, 0.0])


# ---- shared checks (also used by test_ik_so101.py) -------------------------------------


def tip_distance(chain, q, target):
    """Distance from the tool point (by YOUR forward_kinematics) to the target."""
    return float(np.linalg.norm(forward_kinematics(chain, q)[:3, 3] - np.asarray(target)))


def check_limits(chain, result):
    """Every returned q is finite and inside the joint limits (exactly, no slack)."""
    q = result.q
    assert isinstance(q, np.ndarray) and q.shape == (chain.n_joints,), (
        f"q must be a numpy array of shape ({chain.n_joints},), got {np.shape(q)}"
    )
    assert np.all(np.isfinite(q)), f"q has NaN or inf: {q}"
    lower = np.array([j.lower for j in chain.joints])
    upper = np.array([j.upper for j in chain.joints])
    assert np.all(q >= lower) and np.all(q <= upper), (
        f"q outside joint limits:\n q     = {q}\n lower = {lower}\n upper = {upper}"
    )


def check_fields(result, max_iters=MAX_ITERS, restarts=0):
    """success is a Python bool, error is finite, iterations and attempts are ints in range.

    max_iters is PER ATTEMPT: iterations is the total over all attempts, so the limit is
    max_iters * (restarts + 1). attempts is between 1 and restarts + 1.
    """
    assert isinstance(result.success, bool), (
        f"success must be a Python bool, got {type(result.success).__name__} "
        "(a numpy bool fails 'is False' checks: wrap it in bool(...))"
    )
    assert np.isfinite(result.error), f"error is not finite: {result.error}"
    assert isinstance(result.iterations, (int, np.integer)) and not isinstance(
        result.iterations, bool
    ), f"iterations must be an int, got {type(result.iterations).__name__}"
    limit = max_iters * (restarts + 1)
    assert 0 <= result.iterations <= limit, (
        f"iterations = {result.iterations}, allowed 0..{limit} "
        f"({max_iters} per attempt x {restarts + 1} attempts)"
    )
    assert isinstance(result.attempts, (int, np.integer)) and not isinstance(
        result.attempts, bool
    ), f"attempts must be an int, got {type(result.attempts).__name__}"
    assert 1 <= result.attempts <= restarts + 1, (
        f"attempts = {result.attempts}, allowed 1..{restarts + 1}"
    )


def check_honest(chain, target, result, tol=TOL):
    """NOTES.md: success = True only if the tip error, measured with your FK, is below tol.

    Also: the reported error must be the error of the q that is returned.
    """
    dist = tip_distance(chain, result.q, target)
    assert abs(result.error - dist) < 1e-9, (
        f"reported error {result.error} but your FK gives {dist} for the returned q"
    )
    if result.success:
        assert dist < tol, f"success = True but the tip is {dist} m from the target (tol {tol})"


def check_result(chain, target, result, tol=TOL, max_iters=MAX_ITERS, restarts=0):
    """All the checks that every solve must pass."""
    check_fields(result, max_iters, restarts)
    check_limits(chain, result)
    check_honest(chain, target, result, tol)


# ---- planar tests -----------------------------------------------------------------------


@pytest.mark.parametrize(
    "start_deg, expected",
    [
        ((80.0, -80.0), (np.deg2rad(90), np.deg2rad(-90))),
        ((40.0, 80.0), (np.arctan2(3, 4), np.deg2rad(90))),
    ],
    ids=["elbow_up", "elbow_down"],
)
def test_planar_reaches_the_right_elbow(start_deg, expected):
    chain = planar_chain()
    q0 = np.deg2rad(np.array(start_deg))
    # Attempt 1 starts from q0. If it works (it should), the restarts never run, so this
    # still tests which elbow the start pose leads to.
    result = solve_ik(
        chain, TARGET, q0, tol=TOL, max_iters=MAX_ITERS, restarts=RESTARTS, seed=RESTART_SEED
    )

    check_result(chain, TARGET, result, restarts=RESTARTS)
    assert result.success, f"no solution found, final error {result.error} m"
    np.testing.assert_allclose(result.q, expected, rtol=0, atol=ANGLE_ATOL)
