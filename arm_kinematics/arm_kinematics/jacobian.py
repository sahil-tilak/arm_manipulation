"""Position Jacobian. YOU write the body of ``position_jacobian`` (and any helpers).

Keep this file numpy-only: no mujoco import.
"""
import numpy as np

from arm_kinematics.chain import Chain
from arm_kinematics.fk import rotation_about_axis



def position_jacobian(chain: Chain, q) -> np.ndarray:
    """How fast the tool point moves when each joint turns, at the joint angles ``q``.

    Inputs
    ------
    chain : Chain
        See chain.py.
    q : array-like, shape (chain.n_joints,)
        Joint angles in radians, in the same order as ``chain.joints``.

    Output
    ------
    J : np.ndarray, shape (3, chain.n_joints)
        Column i is the velocity of the tool point (m/s, written in the chain's base frame)
        when joint i turns at 1 rad/s and every other joint is still. So for joint speeds
        ``qdot`` (rad/s), the tool point velocity is ``J @ qdot``.
        Position only: how the tool's orientation changes is not included.

    Joint limits are NOT enforced here.
    """
    q = np.asarray(q, dtype=float)
    if len(q) != chain.n_joints:
        raise ValueError(f"q has {len(q)} angles, chain has {chain.n_joints} joints")

    # EMPTY BLOCK: position_jacobian    Checked by: test/test_jacobian_planar.py,
    T = np.eye(4)
    positions = []
    axes = []

    for joint, qi in zip(chain.joints, q):
        T = T @ joint.origin
        positions.append(T[:3, 3])
        axes.append(T[:3,:3] @ joint.axis)
        T = T @ rotation_about_axis(joint.axis, qi)
    T = T @ chain.tool
    p_tool = T[:3, 3]

    J = np.zeros((3, chain.n_joints))
    for i in range(chain.n_joints):
        r = p_tool - positions[i]
        J[:, i] = np.cross(axes[i], r)
    return J

