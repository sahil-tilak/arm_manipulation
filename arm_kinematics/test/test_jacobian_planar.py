"""Position Jacobian of the 2-link planar arm from test_fk_planar (L1 = 2, L2 = 1).

These fail with NotImplementedError until you write position_jacobian.
"""
import numpy as np
import pytest

from arm_kinematics.jacobian import position_jacobian
from test_fk_planar import planar_chain


@pytest.mark.parametrize(
    "theta1, theta2, expected",
    [
        (np.deg2rad(90), np.deg2rad(-90), [[-2, 0], [1, 1], [0, 0]]),
        (0.0, np.deg2rad(90), [[-1, -1], [2, 0], [0, 0]]),
    ],
    ids=["90_-90", "0_90"],
)
def test_planar_jacobian(theta1, theta2, expected):
    J = position_jacobian(planar_chain(), [theta1, theta2])
    assert J.shape == (3, 2)
    # Exact answers, so only floating-point rounding is allowed.
    np.testing.assert_allclose(J, expected, rtol=0, atol=1e-9)
