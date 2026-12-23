"""The control loop. The numbers match NOTES.md.

These fail with NotImplementedError until you write the four functions in control_loop.py.
"""
import numpy as np
import pytest

from arm_kinematics.control_loop import (
    FAILED,
    REACHED,
    RUNNING,
    check_arrival,
    control_tick,
    next_waypoint,
    run_trial,
)
from arm_kinematics.experiment import DEMO_Q
from arm_kinematics.fk import forward_kinematics
from arm_kinematics.ik import solve_ik
from arm_kinematics.mujoco_chain import chain_from_mujoco
from conftest import GRIPPER_SITE, SO101_SCENE
from fake_sim import FakeSim
from test_ik_so101 import max_reach

STEP = 0.001


@pytest.fixture(scope="module")
def chain(so101_model):
    return chain_from_mujoco(so101_model, GRIPPER_SITE)


def tip_of(chain, q):
    return forward_kinematics(chain, q)[:3, 3].copy()


# ---- piece 1: next_waypoint ------------------------------------------------------------


def test_waypoint_far_goal_moves_one_step_on_the_line():
    current = np.array([0.1, 0.2, 0.3])
    goal = np.array([0.4, -0.2, 0.3])  # 0.5 m away
    nxt = next_waypoint(current, goal, STEP)
    np.testing.assert_allclose(nxt, current + STEP * np.array([0.6, -0.8, 0.0]), atol=1e-12)


@pytest.mark.parametrize("distance", [0.0004, 0.001], ids=["within_step", "exactly_one_step"])
def test_waypoint_close_goal_returns_goal_exactly(distance):
    current = np.zeros(3)
    goal = np.array([distance, 0.0, 0.0])
    np.testing.assert_array_equal(next_waypoint(current, goal, STEP), goal)


def test_waypoint_already_at_goal():
    goal = np.array([0.1, 0.2, 0.3])
    np.testing.assert_array_equal(next_waypoint(goal.copy(), goal, STEP), goal)


def test_waypoint_repeated_calls_arrive_without_overshoot():
    point = np.array([0.1, 0.2, 0.3])
    goal = np.array([0.15, 0.17, 0.32])
    dist = np.linalg.norm(goal - point)
    n_calls = int(np.ceil(dist / STEP))  # 62
    for i in range(n_calls):
        assert not np.array_equal(point, goal), f"arrived too early, after {i} calls"
        nxt = next_waypoint(point, goal, STEP)
        assert np.linalg.norm(nxt - point) <= STEP + 1e-12
        assert np.linalg.norm(goal - nxt) < np.linalg.norm(goal - point)
        point = nxt
    np.testing.assert_array_equal(point, goal)


def test_waypoint_new_array_inputs_unchanged_lists_work():
    current, goal = np.array([0.0, 0.0, 0.0]), np.array([0.0005, 0.0, 0.0])
    before = current.copy(), goal.copy()
    nxt = next_waypoint(current, goal, STEP)
    assert nxt is not goal and not np.shares_memory(nxt, goal)
    np.testing.assert_array_equal(current, before[0])
    np.testing.assert_array_equal(goal, before[1])
    out = next_waypoint([0, 0, 0], [1, 0, 0], STEP)
    assert out.shape == (3,) and out.dtype == float
    np.testing.assert_allclose(out, [STEP, 0, 0])


# ---- piece 2: control_tick -------------------------------------------------------------


def test_tick_reachable_waypoint_is_one_warm_started_solve(chain):
    q_last = np.zeros(chain.n_joints)
    waypoint = tip_of(chain, q_last) + np.array([-0.002, 0.0, 0.0])
    expected = solve_ik(chain, waypoint, q_last.copy(), restarts=0)

    q_cmd, missed = control_tick(chain, waypoint, q_last)

    assert missed is False
    np.testing.assert_array_equal(q_cmd, expected.q)
    np.testing.assert_array_equal(q_last, np.zeros(chain.n_joints))


def test_tick_miss_still_returns_the_best_q(chain):
    q_last = np.zeros(chain.n_joints)
    waypoint = 1.5 * max_reach(chain) * np.array([1.0, 0.0, 0.0])
    expected = solve_ik(chain, waypoint, q_last.copy(), restarts=0)

    q_cmd, missed = control_tick(chain, waypoint, q_last)

    assert missed is True
    assert np.all(np.isfinite(q_cmd))
    assert np.all(q_cmd >= [j.lower for j in chain.joints])
    assert np.all(q_cmd <= [j.upper for j in chain.joints])
    np.testing.assert_array_equal(q_cmd, expected.q)


# ---- piece 3: check_arrival ------------------------------------------------------------

STILL = np.zeros(6)
TOL = 0.002


def test_arrival_nothing_counts_while_the_ramp_runs():
    assert check_arrival(0.0, STILL, TOL, 5, None) == (RUNNING, 0)


def test_arrival_needs_ten_good_ticks_in_a_row():
    held = 0
    for tick in range(9):
        status, held = check_arrival(0.001, STILL, TOL, held, tick)
        assert (status, held) == (RUNNING, tick + 1)
    assert check_arrival(0.001, STILL, TOL, held, 9) == (REACHED, 10)


@pytest.mark.parametrize(
    "error, qvel",
    [
        (TOL, STILL),
        (0.003, STILL),
        (0.001, [0, 0, 0.05, 0, 0, 0]),
        (0.001, [0, 0, 0, 0, 0, -0.06]),
    ],
    ids=["error_equals_tol", "error_too_big", "speed_equals_limit", "negative_speed"],
)
def test_arrival_bad_tick_resets_the_count(error, qvel):
    assert check_arrival(error, np.array(qvel, dtype=float), TOL, 9, 20) == (RUNNING, 0)


def test_arrival_timeout_after_150_ticks():
    assert check_arrival(0.01, STILL, TOL, 0, 149) == (RUNNING, 0)
    assert check_arrival(0.01, STILL, TOL, 0, 150) == (FAILED, 0)
    assert check_arrival(0.001, STILL, TOL, 2, 150) == (FAILED, 3)


def test_arrival_on_the_timeout_tick_counts():
    assert check_arrival(0.001, STILL, TOL, 9, 150) == (REACHED, 10)


# ---- piece 4: run_trial (FakeSim: no physics) -------------------------------------------


def straight_goal(chain):
    """60.5 mm from the home tip, toward the base and down."""
    return tip_of(chain, np.zeros(chain.n_joints)) + 0.0605 * np.array([-1.0, 0.0, -1.0]) / np.sqrt(2)


def test_trial_reaches_with_the_expected_tick_counts(chain):
    sim = FakeSim(chain)
    r = run_trial(sim, chain, straight_goal(chain), TOL)

    assert r.status == REACHED and r.reached
    assert r.ramp_ticks == 61  # 60.5 mm at 1 mm per tick
    assert r.ticks == 70  # good from tick 61, held 10 ticks
    assert r.settle_time == pytest.approx(0.18)
    assert r.ik_misses == 0
    assert r.final_error < 0.001
    assert r.final_speed == 0.0
    assert sim.calls[0] == "reset"
    assert sim.calls.count("reset") == 1
    assert sim.calls.count("set_ctrl") == r.ticks
    assert sim.calls.count("step_tick") == r.ticks


def test_trial_hold_starts_only_after_the_ramp(chain):
    r = run_trial(FakeSim(chain), chain, straight_goal(chain), 1.0)
    assert (r.status, r.ramp_ticks, r.ticks) == (REACHED, 61, 70)


def test_trial_commands_never_jump(chain):
    sim = FakeSim(chain)
    run_trial(sim, chain, straight_goal(chain), TOL)
    commands = np.array([np.zeros(chain.n_joints), *sim.commands])  # start from home
    assert np.max(np.abs(np.diff(commands, axis=0))) < 0.1


def test_trial_moving_joints_time_out(chain):
    r = run_trial(FakeSim(chain, qvel=1.0), chain, straight_goal(chain), TOL)
    assert r.status == FAILED and not r.reached
    assert r.ticks == r.ramp_ticks + 150
    assert r.settle_time is None
    assert r.final_speed == 1.0


def test_trial_uses_the_measured_tip(chain):
    """The fake "sags" 3 mm: your FK says on target, the measured tip says 3 mm off."""
    r = run_trial(FakeSim(chain, tip_offset=(0.0, 0.0, 0.003)), chain, straight_goal(chain), TOL)
    assert r.status == FAILED
    assert r.final_error > TOL
    assert r.ramp_ticks == 63  # the ramp starts at the MEASURED tip: 62.7 mm to the goal


def test_trial_unreachable_goal_logs_misses(chain):
    home_tip = tip_of(chain, np.zeros(chain.n_joints))
    goal = home_tip / np.linalg.norm(home_tip) * (max_reach(chain) + 0.02)
    r = run_trial(FakeSim(chain), chain, goal, TOL)
    assert r.status == FAILED
    assert r.ik_misses >= 1
    assert r.ticks == r.ramp_ticks + 150
    assert np.isfinite(r.final_error)


def test_trial_is_repeatable(chain):
    sim = FakeSim(chain)
    a = run_trial(sim, chain, straight_goal(chain), TOL)
    b = run_trial(sim, chain, straight_goal(chain), TOL)
    assert (a.status, a.ticks, a.ramp_ticks, a.final_error, a.ik_misses) == (
        b.status, b.ticks, b.ramp_ticks, b.final_error, b.ik_misses
    )


def test_trial_runs_in_mujoco():
    """Plumbing only: real physics, and the trial ends. It does not ask for "reached"."""
    from arm_kinematics.mujoco_sim import ArmSim

    sim = ArmSim(SO101_SCENE, GRIPPER_SITE)
    r = run_trial(sim, sim.chain, tip_of(sim.chain, np.array(DEMO_Q)), 0.005)
    assert r.status in (REACHED, FAILED)
    assert np.isfinite(r.final_error)
    assert sim.time == pytest.approx(r.ticks * 0.02)
