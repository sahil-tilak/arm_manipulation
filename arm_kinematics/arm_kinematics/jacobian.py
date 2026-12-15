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
    #                                               test/test_jacobian_so101.py
    #
    # Idea: a revolute joint swings the tool point around its axis. If joint i turns at
    # 1 rad/s and every other joint is still, the tool point moves with velocity
    #     column_i = z_i x (p_tool - p_i)
    #   z_i    = joint i's unit axis, written in the BASE frame
    #   p_i    = joint i's frame origin (a point on its axis), in the base frame
    #   p_tool = the tool point, in the base frame
    #
    # Steps:
    #   1. Make an empty (3, n) array, n = chain.n_joints.
    #   2. Walk the chain exactly as forward_kinematics does: start from identity; per joint,
    #      first multiply by joint.origin, then by the rotation about joint.axis by q_i.
    #   3. For joint i, read p_i and z_i from the running transform T:
    #        p_i = translation part of T,  z_i = rotation part of T times joint.axis.
    #      Store them in lists; you need p_tool before you can build any column.
    #   4. After the loop, multiply by chain.tool and read p_tool.
    #   5. Fill column i with the cross product above.
    #
    # WATCH OUT:
    #   - joint.axis is written in the joint's OWN frame. Using it as z_i directly is wrong
    #     once an earlier joint has tilted the frame. The planar tests can't catch this
    #     (every axis is +z there), so they may pass while SO-101 fails.
    #   - Read p_i and z_i after multiplying by joint.origin. Before or after the q_i
    #     rotation both work: turning about an axis leaves that axis and the origin in place.
    #     Reading them before joint.origin gives the PREVIOUS joint's frame: wrong.
    #   - Order matters: p_tool - p_i, not p_i - p_tool, and z_i x r, not r x z_i.
    #     Either swap flips the sign of every column.
    #
    # Sizes: planar chain -> (3, 2); SO-101 -> (3, 5). Row 0/1/2 = x/y/z velocity.
    # Hand check: planar at (0 deg, 90 deg): z_0 = (0,0,1), p_0 = (0,0,0), p_tool = (2,1,0),
    #   so column 0 = (0,0,1) x (2,1,0) = (-1, 2, 0).
    #
    # Library calls you may need (list only): np.zeros, np.cross, np.asarray,
    # rotation_about_axis (from fk.py).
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

