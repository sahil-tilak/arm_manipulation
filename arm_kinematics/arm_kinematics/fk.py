"""Forward kinematics. YOU write the body of ``forward_kinematics`` (and any helpers).

Put rotation helpers (e.g. a rotation about an arbitrary axis) in this file, below the stub.
Keep this file numpy-only: no mujoco import.
"""
import numpy as np

from arm_kinematics.chain import Chain


def forward_kinematics(chain: Chain, q) -> np.ndarray:
    """Pose of the tool point for the joint angles ``q``.

    Inputs
    ------
    chain : Chain
        See chain.py. Each joint has ``origin`` (4x4, pose of the joint frame in the
        previous joint's frame at q = 0) and ``axis`` (unit 3-vector in the joint's own
        frame). ``chain.tool`` is the tool pose in the last joint's frame.
    q : array-like, shape (chain.n_joints,)
        Joint angles in radians, one per joint, in the same order as ``chain.joints``.
        Zero means "at the origin pose". Positive = right-hand rule about ``axis``.

    Output
    ------
    T_base_tool : np.ndarray, shape (4, 4)
        Pose of the tool point written in the chain's base frame (the frame that joint 0's
        ``origin`` is measured from). Position in metres is ``T_base_tool[:3, 3]``;
        orientation is ``T_base_tool[:3, :3]``.

    Frame convention
    ----------------
    ``T_a_b`` = pose of frame b written in frame a. Going from the base to the tool, each
    joint contributes its fixed ``origin`` offset first, then its rotation by q_i about its
    own axis. After the last joint comes ``chain.tool``. Joint limits are NOT enforced here.
    """
    q = np.asarray(q, dtype=float)
    if len(q) != chain.n_joints:
        raise ValueError(f"q has {len(q)} angles, chain has {chain.n_joints} joints")
    T = np.eye(4)
    for joint, qi in zip(chain.joints, q):
        T = T @ joint.origin
        T = T @ rotation_about_axis(joint.axis, qi)
    T = T @ chain.tool
    return T


def rotation_about_axis(axis, angle):
    """4x4 transform: turn by `angle` (radians) about unit `axis`. No move."""
    # 1. Build the 3x3 rotation R (formula below).
    # 2. Start from a 4x4 identity and put R in its top-left 3x3 block.
    x, y, z = axis[0], axis[1], axis[2]
    K = np.array([[0,-z,y], 
                  [z,0,-x], 
                  [-y,x,0]], dtype=float)
    R = np.eye(3) + np.sin(angle)*K + (1-np.cos(angle))*(K@K)

    T = np.eye(4)
    T[:3, :3] = R

    return T