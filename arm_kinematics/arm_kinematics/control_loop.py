"""The control loop that drives the arm's tip to a goal. YOU write the four function bodies.

Each control tick (50 Hz) a waypoint moves a little along a straight line toward the goal,
your IK turns the waypoint into joint angles, and those go to the position actuators.
The pass rule and the definitions are in NOTES.md.

Keep this file numpy-only: no mujoco import. The loop talks to the simulator only through a
``sim`` object with these five methods (the real one is ``mujoco_sim.ArmSim``):

    sim.reset()          fresh start at the home pose. Returns the home command, shape (n,).
    sim.tip()            measured tool-point position in metres, shape (3,).
    sim.qvel()           measured speeds of all actuated joints in rad/s, shape (m,).
    sim.set_ctrl(q_cmd)  send joint angle commands, shape (n,).
    sim.step_tick()      let the physics run for one control tick.
"""
from dataclasses import dataclass

import numpy as np

from arm_kinematics.chain import Chain
from arm_kinematics.ik import solve_ik

CONTROL_DT = 0.02  # s, one control tick (50 Hz)
RAMP_STEP = 0.001  # m the waypoint moves per tick = 0.05 m/s * CONTROL_DT
SPEED_TOL = 0.05  # rad/s, every joint must be slower than this
HOLD_TICKS = 10  # good ticks in a row needed (0.2 s)
TIMEOUT_TICKS = 150  # ticks allowed after the ramp-end tick (3 s)

REACHED = "reached"
FAILED = "failed"
RUNNING = "running"


@dataclass(frozen=True, eq=False)
class TrialResult:
    """What ``run_trial`` returns. All counts are in control ticks, the first tick is 1.

    status:      REACHED or FAILED.
    final_error: distance in metres from the MEASURED tip to the goal at the last tick.
    settle_time: seconds from the ramp-end tick to the tick where it was reached.
                 None if failed.
    ik_misses:   number of ticks where the IK missed its tolerance.
    ramp_ticks:  the tick on which the waypoint reached the goal.
    ticks:       total ticks run.
    final_speed: largest |joint speed| in rad/s at the last tick.
    """

    status: str
    final_error: float
    settle_time: float | None
    ik_misses: int
    ramp_ticks: int
    ticks: int
    final_speed: float

    @property
    def reached(self) -> bool:
        return self.status == REACHED


def next_waypoint(current, goal, max_step: float) -> np.ndarray:
    """The next point on the straight line from ``current`` to ``goal``.

    Inputs
    ------
    current : array-like, shape (3,). Where the waypoint is now (metres). Only read.
    goal : array-like, shape (3,). Where it is heading. Only read.
    max_step : float. Longest allowed move in metres (> 0).

    Output
    ------
    A new float array (3,): at most ``max_step`` closer to the goal, never past it.
    Within ``max_step`` of the goal (or exactly at that distance) it is exactly ``goal``.
    """
    if np.shape(current) != (3,) or np.shape(goal) != (3,):
        raise ValueError("current and goal must have shape (3,)")
    if not max_step > 0:
        raise ValueError(f"max_step must be > 0, got {max_step}")

    # EMPTY BLOCK: next_waypoint    Checked by: test/test_control_loop.py
    
    current_pos = np.asarray(current, dtype=float)
    goal = np.array(goal, dtype=float, copy=True)

    d = goal - current_pos
    dist = np.linalg.norm(d)

    if dist <= max_step:
        return goal
    else:
        next_pos = current_pos + max_step * d / dist
    return next_pos


def control_tick(chain: Chain, waypoint, q_last) -> tuple[np.ndarray, bool]:
    """The joint command for one tick.

    Inputs
    ------
    chain : Chain. See chain.py.
    waypoint : array-like, shape (3,). Wanted tool-point position this tick.
    q_last : array-like, shape (chain.n_joints,). The command of the previous tick. Only read.

    Output
    ------
    (q_cmd, missed)
    q_cmd : array (n,), inside the joint limits. Also returned on a miss (the IK's best q).
    missed : Python bool. True if the IK did not get within its tolerance.
    """
    if np.shape(waypoint) != (3,):
        raise ValueError("waypoint must have shape (3,)")
    if np.shape(q_last) != (chain.n_joints,):
        raise ValueError(f"q_last must have shape ({chain.n_joints},)")

    # EMPTY BLOCK: control_tick    Checked by: test/test_control_loop.py

    result = solve_ik(chain, target=waypoint, q0=q_last, restarts=0)
    missed = not result.success
    return result.q, missed



def check_arrival(
    tip_error: float,
    qvel,
    tol: float,
    held_ticks: int,
    ticks_after_ramp: int | None,
    hold_ticks: int = HOLD_TICKS,
    timeout_ticks: int = TIMEOUT_TICKS,
    speed_tol: float = SPEED_TOL,
) -> tuple[str, int]:
    """Judge one tick: reached, failed, or still running.

    Inputs
    ------
    tip_error : distance in metres from the measured tip to the goal, this tick.
    qvel : array-like, shape (m,). Measured joint speeds, this tick.
    tol : the tip error must be strictly below this (metres).
    held_ticks : the count returned by the previous call (0 at the start).
    ticks_after_ramp : None while the waypoint is still moving. 0 on the ramp-end tick,
                       1 on the next tick, and so on.
    hold_ticks, timeout_ticks, speed_tol : see the constants at the top.

    Output
    ------
    (status, new_held_ticks) with status REACHED, FAILED or RUNNING.
    A tick that completes the hold on the timeout tick counts as REACHED.
    """
    if not tol >= 0:
        raise ValueError(f"tol must be >= 0, got {tol}")
    if np.ndim(qvel) != 1:
        raise ValueError("qvel must be a 1-D array")

    # EMPTY BLOCK: check_arrival    Checked by: test/test_control_loop.py
    
    if ticks_after_ramp is None:
        return RUNNING, 0
    if tip_error < tol and np.max(np.abs(qvel)) < speed_tol:
        new_count = held_ticks + 1
    else:
        new_count = 0

    if new_count >= hold_ticks:
        return REACHED, new_count
    elif ticks_after_ramp >= timeout_ticks:
        return FAILED, new_count
    else:
        return RUNNING, new_count



def run_trial(sim, chain: Chain, goal, tol: float) -> TrialResult:
    """Drive the tip from the home pose to ``goal`` and report what happened.

    Inputs
    ------
    sim : an object with the five methods listed at the top of this file.
    chain : Chain used by the IK.
    goal : array-like, shape (3,), metres. Only read.
    tol : arrival tolerance in metres. 0 can never be met, so the trial runs to the timeout
          (calibration uses this).

    Output
    ------
    TrialResult, see its docstring.
    """
    if np.shape(goal) != (3,):
        raise ValueError("goal must have shape (3,)")
    if not tol >= 0:
        raise ValueError(f"tol must be >= 0, got {tol}")

    # EMPTY BLOCK: run_trial    Checked by: test/test_control_loop.py
    
    status = RUNNING
    q_cmd = sim.reset()
    waypoint = sim.tip()
    held_tick = 0
    tick = 0
    misses = 0
    ramp_end_tick = None
    goal = np.asarray(goal, dtype=float)
    
    while status == RUNNING:
        tick += 1
        waypoint = next_waypoint(waypoint, goal, max_step=RAMP_STEP)
        q_cmd, missed = control_tick(chain, waypoint, q_last=q_cmd)
        if missed:
            misses += 1
        sim.set_ctrl(q_cmd)
        sim.step_tick()
        error = np.linalg.norm(sim.tip() - goal)
        qvel = sim.qvel()
        if ramp_end_tick is None and np.array_equal(waypoint, goal):
            ramp_end_tick = tick
        ticks_after_ramp = None if ramp_end_tick is None else tick-ramp_end_tick
        status, held_tick = check_arrival(error, qvel, tol, held_tick, ticks_after_ramp)

    final_speed = np.max(np.abs(qvel))
    settle_time = ticks_after_ramp * CONTROL_DT if status == REACHED else None

    return TrialResult(status=status, final_error=error, settle_time=settle_time, ik_misses=misses, ramp_ticks=ramp_end_tick, ticks=tick, final_speed=final_speed)
