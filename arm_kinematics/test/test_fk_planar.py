"""2-link planar arm. L1 = 2, L2 = 1. theta2 is measured from link 1, counter-clockwise positive.

These fail with NotImplementedError until you write forward_kinematics.
"""
import numpy as np
import pytest

from arm_kinematics.chain import Chain, Joint
from arm_kinematics.fk import forward_kinematics

L1, L2 = 2.0, 1.0


def _translation(x, y=0.0, z=0.0):
    T = np.eye(4)
    T[:3, 3] = [x, y, z]
    return T


def planar_chain() -> Chain:
    """Both joints turn about +z. Link 1 lies along its own +x; so does link 2."""
    return Chain(
        joints=(
            Joint("joint1", _translation(0.0), [0, 0, 1], -np.pi, np.pi),
            Joint("joint2", _translation(L1), [0, 0, 1], -np.pi, np.pi),
        ),
        tool=_translation(L2),
    )


@pytest.mark.parametrize(
    "theta1, theta2, expected_xy",
    [
        (np.deg2rad(90), np.deg2rad(-90), (1.0, 2.0)),
        (np.arctan2(3, 4), np.deg2rad(90), (1.0, 2.0)),
        (0.0, np.deg2rad(90), (2.0, 1.0)),
    ],
    ids=["90_-90", "atan2(3,4)_90", "0_90"],
)
def test_planar_tip_position(theta1, theta2, expected_xy):
    T = forward_kinematics(planar_chain(), [theta1, theta2])
    np.testing.assert_allclose(T[:3, 3], [expected_xy[0], expected_xy[1], 0.0], atol=1e-9)
