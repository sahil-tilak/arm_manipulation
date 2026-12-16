"""IK on the SO-101. The numbers match NOTES.md.

  - 100 reachable targets: made by YOUR FK from random joint angles within limits
    (generator 1). Each solve starts from a different random pose (generator 2). Up to 5
    restarts per solve, 200 iterations per attempt; the restart starts come from a third
    generator inside solve_ik (RESTART_SEED). At least 95 % must succeed. If it is below,
    investigate: never lower the bar.
  - Unreachable targets: 1.5 x the arm's maximum reach from the base.
  - A target equal to the start pose's tip: solved in 0 iterations.
  - The solver must not change the caller's q0.

These fail with NotImplementedError until you write solve_ik.
"""
import numpy as np
import pytest

from arm_kinematics.fk import forward_kinematics
from arm_kinematics.ik import solve_ik
from arm_kinematics.mujoco_chain import chain_from_mujoco
from conftest import GRIPPER_SITE
from test_ik_planar import (
    MAX_ITERS,
    RESTART_SEED,
    RESTARTS,
    TOL,
    check_fields,
    check_honest,
    check_limits,
    check_result,
    tip_distance,
)

N_TARGETS = 100
MIN_SUCCESS_RATE = 0.95
REACH_FACTOR = 1.5
# Two separate generators, so changing how start poses are drawn never changes the targets.
TARGET_SEED = 0
START_SEED = 1

# Same arguments for every solve. damping and max_step stay at the solver's defaults.
SOLVE_KW = dict(tol=TOL, max_iters=MAX_ITERS, restarts=RESTARTS, seed=RESTART_SEED)

DIRECTIONS = {
    "+x": (1, 0, 0),
    "-x": (-1, 0, 0),
    "+y": (0, 1, 0),
    "-y": (0, -1, 0),
    "+z": (0, 0, 1),
    "-z": (0, 0, -1),
}


@pytest.fixture(scope="module")
def chain(so101_model):
    return chain_from_mujoco(so101_model, GRIPPER_SITE)


def _limits(chain):
    lower = np.array([j.lower for j in chain.joints])
    upper = np.array([j.upper for j in chain.joints])
    return lower, upper


def max_reach(chain):
    """Sum of the lengths of all joint-origin translations plus the tool translation.

    No pose can put the tip further than this from the base frame's origin (triangle
    inequality: rotations never change a length).
    """
    total = sum(np.linalg.norm(j.origin[:3, 3]) for j in chain.joints)
    return float(total + np.linalg.norm(chain.tool[:3, 3]))


def _start_pose(chain):
    lower, upper = _limits(chain)
    return np.random.default_rng(START_SEED).uniform(lower, upper)


# The 100 reachable solves are shared by four tests, so they run once. The cache is filled
# only after solve_ik returns: while it raises NotImplementedError every test fails on its own.
_cache = {}


def _reachable_cases(chain):
    """(targets, starts, results), each of length N_TARGETS."""
    if "cases" in _cache:
        return _cache["cases"]
    lower, upper = _limits(chain)
    rng_targets = np.random.default_rng(TARGET_SEED)
    rng_starts = np.random.default_rng(START_SEED)
    q_for_targets = rng_targets.uniform(lower, upper, size=(N_TARGETS, chain.n_joints))
    starts = rng_starts.uniform(lower, upper, size=(N_TARGETS, chain.n_joints))
    targets = np.array([forward_kinematics(chain, q)[:3, 3] for q in q_for_targets])

    # .copy(): a solver that changes q0 must not corrupt the start poses used below.
    results = [solve_ik(chain, targets[i], starts[i].copy(), **SOLVE_KW) for i in range(N_TARGETS)]
    _cache["cases"] = (targets, starts, results)
    return _cache["cases"]


def _fmt(v):
    return np.array2string(np.asarray(v), precision=4, suppress_small=True)


def test_reachable_success_rate(chain):
    targets, starts, results = _reachable_cases(chain)
    print(
        f"seeds: targets = {TARGET_SEED}, start poses = {START_SEED}, "
        f"restarts = {RESTART_SEED}"
    )

    failed = [i for i, r in enumerate(results) if not r.success]
    lines = [
        f"  case {i}: target = {_fmt(targets[i])} m, start = {_fmt(starts[i])} rad, "
        f"final error = {results[i].error:.4g} m"
        for i in failed
    ]
    for line in lines:
        print(line)

    rate = 1.0 - len(failed) / N_TARGETS
    assert rate >= MIN_SUCCESS_RATE, (
        f"success rate {rate:.0%} ({N_TARGETS - len(failed)}/{N_TARGETS}), "
        f"need {MIN_SUCCESS_RATE:.0%}. Seeds: targets = {TARGET_SEED}, "
        f"starts = {START_SEED}, restarts = {RESTART_SEED}.\n"
        "Failed cases:\n" + "\n".join(lines)
    )


def test_reachable_success_is_honest(chain):
    targets, _, results = _reachable_cases(chain)
    for i, r in enumerate(results):
        try:
            check_honest(chain, targets[i], r)
        except AssertionError as err:
            pytest.fail(f"case {i}, target {_fmt(targets[i])}: {err}")


def test_reachable_q_within_limits(chain):
    _, _, results = _reachable_cases(chain)
    for i, r in enumerate(results):
        try:
            check_limits(chain, r)
        except AssertionError as err:
            pytest.fail(f"case {i}: {err}")


def test_reachable_iterations_within_max(chain):
    _, _, results = _reachable_cases(chain)
    for i, r in enumerate(results):
        try:
            check_fields(r, MAX_ITERS, RESTARTS)
        except AssertionError as err:
            pytest.fail(f"case {i}: {err}")


@pytest.mark.parametrize("direction", DIRECTIONS.values(), ids=DIRECTIONS.keys())
def test_unreachable_target_fails_cleanly(chain, direction):
    reach = max_reach(chain)
    target = REACH_FACTOR * reach * np.array(direction, dtype=float)
    q0 = _start_pose(chain)

    result = solve_ik(chain, target, q0.copy(), **SOLVE_KW)

    # finite, inside limits, honest, iterations and attempts in range
    check_result(chain, target, result, restarts=RESTARTS)
    assert result.success is False, "an unreachable target must give success = False"
    assert result.attempts == RESTARTS + 1, (
        f"every attempt fails, so all {RESTARTS + 1} must be used, got {result.attempts}"
    )
    # Sanity on the test itself: the best the solver can do is still far from the target.
    assert tip_distance(chain, result.q, target) > 0.4 * reach


def test_unreachable_returns_the_lowest_error_attempt(chain):
    """With restarts, a failed solve returns the BEST attempt (its q and its error).

    Attempt 1 is the same with and without restarts, so the best of all attempts can never
    be worse than attempt 1 alone: error(restarts = 5) <= error(restarts = 0).
    """
    reach = max_reach(chain)
    q0 = _start_pose(chain)
    for name, direction in DIRECTIONS.items():
        target = REACH_FACTOR * reach * np.array(direction, dtype=float)
        single = solve_ik(chain, target, q0.copy(), **{**SOLVE_KW, "restarts": 0})
        many = solve_ik(chain, target, q0.copy(), **SOLVE_KW)

        check_result(chain, target, single, restarts=0)
        check_result(chain, target, many, restarts=RESTARTS)  # also: error matches the q
        assert single.attempts == 1, f"{name}: restarts = 0 must use 1 attempt"
        assert many.error <= single.error + 1e-12, (
            f"{name}: with restarts the error is {many.error}, worse than the first "
            f"attempt alone ({single.error}). Return the attempt with the lowest error."
        )


def test_target_at_start_tip_takes_zero_iterations(chain):
    q0 = _start_pose(chain)
    target = forward_kinematics(chain, q0)[:3, 3]

    result = solve_ik(chain, target, q0.copy(), **SOLVE_KW)

    check_result(chain, target, result, restarts=RESTARTS)
    assert result.success
    assert result.iterations == 0
    np.testing.assert_array_equal(result.q, q0)


def test_q0_is_not_changed(chain):
    lower, upper = _limits(chain)
    q0 = np.random.default_rng(START_SEED).uniform(lower, upper)  # float64 array
    q_goal = np.random.default_rng(TARGET_SEED).uniform(lower, upper)
    target = forward_kinematics(chain, q_goal)[:3, 3]
    # The test only means something if the solver has to take steps.
    assert tip_distance(chain, q0, target) > 10 * TOL

    q0_before = q0.copy()
    solve_ik(chain, target, q0, **SOLVE_KW)

    np.testing.assert_array_equal(q0, q0_before, err_msg="solve_ik changed the caller's q0")
