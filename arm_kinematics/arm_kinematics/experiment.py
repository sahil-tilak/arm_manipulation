"""The fixed numbers and formulas of the control-loop test. They follow NOTES.md."""
import math

import numpy as np

from arm_kinematics.chain import Chain
from arm_kinematics.fk import forward_kinematics

TEST_SEED = 1001
CALIBRATION_SEED = 2002
N_TEST = 25
N_CALIBRATION = 3
MIN_Z = 0.05  # m, lowest allowed target height
MAX_CALIBRATION_ERROR = 0.010  # m, above this: stop and decide a sag fix
PASS_MIN_REACHED = 24

# Joint angles whose tip is the viewer demo's default goal. Picked by hand, from no seed.
DEMO_Q = (0.5, -0.6, 0.6, 0.6, 0.0)


def make_targets(chain: Chain, n: int, seed: int, home_tip, min_z: float = MIN_Z):
    """``n`` reachable targets: tips of random joint angles within limits.

    A draw is kept if the tip is at least ``min_z`` high and in front of the robot, meaning
    its (x, y) has a positive dot product with the (x, y) of ``home_tip``.

    Returns (targets, q): arrays of shape (n, 3) and (n, chain.n_joints).
    """
    lower = np.array([j.lower for j in chain.joints])
    upper = np.array([j.upper for j in chain.joints])
    front = np.asarray(home_tip, dtype=float)[:2]
    rng = np.random.default_rng(seed)

    targets, angles = [], []
    for _ in range(100 * n):
        q = rng.uniform(lower, upper)
        tip = forward_kinematics(chain, q)[:3, 3]
        if tip[2] >= min_z and np.dot(tip[:2], front) > 0:
            targets.append(tip.copy())
            angles.append(q)
            if len(targets) == n:
                return np.array(targets), np.array(angles)
    raise RuntimeError(f"Only {len(targets)} of {n} targets found in {100 * n} draws")


def tol_from_calibration(errors) -> float:
    """tol in metres = 2 x the worst settled error, rounded UP to a whole mm."""
    errors = np.asarray(errors, dtype=float)
    if errors.size == 0 or not np.all(np.isfinite(errors)) or np.any(errors < 0):
        raise ValueError(f"errors must be finite and >= 0, got {errors}")
    worst = float(errors.max())
    if worst > MAX_CALIBRATION_ERROR:
        raise ValueError(
            f"worst calibration error {worst * 1000:.2f} mm is above "
            f"{MAX_CALIBRATION_ERROR * 1000:.0f} mm: stop and decide a sag fix first"
        )
    # The 1e-9 stops float noise from turning an exact 2.0 mm into 3 mm.
    return math.ceil(2 * worst * 1000 - 1e-9) / 1000


def passed(n_reached: int) -> bool:
    return n_reached >= PASS_MIN_REACHED
