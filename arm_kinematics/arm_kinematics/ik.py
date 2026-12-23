"""Inverse kinematics (position only). YOU write the body of ``solve_ik`` (and any helpers).

Method: iterative damped least squares (DLS), with random restarts. A restart is a new
attempt from a random pose, used when an attempt gets stuck (mostly at a joint limit).
Keep this file numpy-only: no mujoco import.
"""
from dataclasses import dataclass

import numpy as np

from arm_kinematics.chain import Chain
from arm_kinematics.fk import forward_kinematics
from arm_kinematics.jacobian import position_jacobian


@dataclass(frozen=True, eq=False)
class IKResult:
    """What ``solve_ik`` returns.

    q:          (n,) joint angles in radians, always inside the joint limits.
    success:    True if the tip is closer to the target than ``tol`` (see solve_ik).
                A Python bool, not a numpy bool: wrap a comparison like ``bool(err < tol)``.
    error:      distance in metres from the tip to the target, for THIS ``q``.
    iterations: number of steps taken, TOTAL over all attempts (0 if q0 already met the
                tolerance).
    attempts:   number of attempts used: 1 = q0 worked (or restarts = 0), up to restarts + 1.
    """

    q: np.ndarray
    success: bool
    error: float
    iterations: int
    attempts: int

def one_attempt(chain, target, q, lower, upper, tol, max_iters, damping, max_step):
    for i in range(max_iters + 1):
        T = forward_kinematics(chain, q)
        tip = T[:3, 3]
        e = target - tip
        err = np.linalg.norm(e)
        if err < tol:
            return q, err, i, True
        elif i == max_iters:
            return q, err, i, False

        J = position_jacobian(chain, q)
        A = J@J.T + damping**2*np.eye(3)
        x = np.linalg.solve(A, e)
        dq = J.T@x
        step_length = np.linalg.norm(dq)

        if step_length > max_step:
            multiplier = max_step/step_length
            dq = dq * multiplier

        q = q + dq

        q = np.clip(q, lower, upper)


def solve_ik(
    chain: Chain,
    target,
    q0,
    tol: float = 1e-3,
    max_iters: int = 200,
    damping: float = 0.01,
    max_step: float = 0.2,
    restarts: int = 5,
    seed: int = 0,
) -> IKResult:
    """Joint angles that put the tool point at ``target``, starting the search from ``q0``.

    Inputs
    ------
    chain : Chain
        See chain.py.
    target : array-like, shape (3,)
        Wanted tool-point position in metres, written in the chain's base frame.
    q0 : array-like, shape (chain.n_joints,)
        Start pose of the FIRST attempt, in radians. It is only read: the caller's array
        must not change.
    tol : float
        Success when the distance from the tip to the target is below ``tol`` (metres).
    max_iters : int
        Most steps allowed PER ATTEMPT. An attempt that needs more fails.
    damping : float
        lambda in the DLS formula (metres). Bigger = slower but steadier near singular poses.
    max_step : float
        Largest allowed length (norm) of one step dq, in radians.
        ``damping`` and ``max_step`` are starting values: tune them.
    restarts : int
        Extra attempts allowed after the first one fails. 0 = a single attempt.
        Attempt 1 starts from ``q0``. Every later attempt starts from a random pose, drawn
        uniformly within the joint limits.
    seed : int
        Seed of the random generator that draws the restart starts, so a solve can be
        repeated exactly.

    Output
    ------
    IKResult with ``q`` (n,), ``success``, ``error``, ``iterations`` and ``attempts``.
    The first attempt that meets ``tol`` ends the solve: its ``q`` and ``error`` are returned.
    If every attempt fails: ``success`` is False, and ``q`` and ``error`` are those of the
    attempt with the LOWEST error. Either way ``q`` is finite and inside the limits.

    Iterations
    ----------
    ``iterations`` is the sum of the steps taken over all attempts used. Each failed attempt
    adds ``max_iters``. A ``q0`` that already meets ``tol`` returns 0 (and attempts = 1).
    So ``iterations`` is at most ``max_iters * (restarts + 1)``.
    """
    target = np.asarray(target, dtype=float)
    if target.shape != (3,):
        raise ValueError(f"target must have shape (3,), got {target.shape}")
    if len(q0) != chain.n_joints:
        raise ValueError(f"q0 has {len(q0)} angles, chain has {chain.n_joints} joints")
    if restarts < 0:
        raise ValueError(f"restarts must be >= 0, got {restarts}")
    if restarts > 0 and not all(
        np.isfinite(j.lower) and np.isfinite(j.upper) for j in chain.joints
    ):
        raise ValueError("restarts need finite joint limits to draw random start poses from")

    # EMPTY BLOCK: solve_ik    Checked by: test/test_ik_planar.py, test/test_ik_so101.py
    lower = np.array([j.lower for j in chain.joints])
    upper = np.array([j.upper for j in chain.joints])

    rng = np.random.default_rng(seed)
    target = np.asarray(target, dtype=float)

    best_q = None
    best_err = np.inf
    total_iters = 0

    for attempt in range(restarts + 1):
        q_start = np.clip(np.array(q0, dtype=float), lower, upper) if attempt == 0 else rng.uniform(lower, upper)
        q, err, steps, success = one_attempt(chain, target, q_start, lower, upper, tol, max_iters, damping, max_step)
        total_iters += steps
        
        if success:
            return IKResult(q = q, success= bool(success), error = float(err), attempts = attempt +1, iterations = total_iters)

        elif err < best_err:
            best_q = q
            best_err = err
    return IKResult(q= best_q, success= False, error= float(best_err), attempts= restarts + 1, iterations=total_iters)



