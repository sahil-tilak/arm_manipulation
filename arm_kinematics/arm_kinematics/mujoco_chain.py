"""Build a ``Chain`` from a compiled MuJoCo model.

This is the only file in the package that imports mujoco. The kinematics code
(chain.py, fk.py) never does, so it stays usable under ROS's system Python.
"""
import mujoco
import numpy as np

from arm_kinematics.chain import Chain, Joint


def _pose(pos, quat) -> np.ndarray:
    """4x4 pose from a translation and a (w, x, y, z) quaternion (MuJoCo's own conversion)."""
    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, np.asarray(quat, dtype=float))
    T = np.eye(4)
    T[:3, :3] = rot.reshape(3, 3)
    T[:3, 3] = pos
    return T


def _translation(p) -> np.ndarray:
    T = np.eye(4)
    T[:3, 3] = p
    return T


def chain_from_mujoco(model: "mujoco.MjModel", tip_site: str) -> Chain:
    """Chain from the world frame to the site ``tip_site``.

    Only joints on the path world -> site's body are included, in order from the base.
    Bodies without a joint are folded into the next joint's ``origin`` (or into ``tool``).
    The chain's base frame is MuJoCo's world frame.

    Uses the compiled model, so quaternions are already normalised.
    Supports hinge joints only, at most one joint per body.
    """
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, tip_site)
    if site_id < 0:
        raise ValueError(f"No site named '{tip_site}' in the model")

    # Walk up from the site's body to the world, then reverse: base -> tip.
    path = []
    body = int(model.site_bodyid[site_id])
    while body != 0:
        path.append(body)
        body = int(model.body_parentid[body])
    path.reverse()

    joints = []
    # Pose of the current body's parent reference (previous joint frame, or world), in
    # the sense: "from the last joint frame to where we are now".
    acc = np.eye(4)
    for body in path:
        acc = acc @ _pose(model.body_pos[body], model.body_quat[body])
        n_jnt = int(model.body_jntnum[body])
        if n_jnt == 0:
            continue
        if n_jnt > 1:
            raise ValueError(f"Body '{model.body(body).name}' has {n_jnt} joints; only 1 supported")

        jid = int(model.body_jntadr[body])
        jname = model.joint(jid).name
        if model.jnt_type[jid] != mujoco.mjtJoint.mjJNT_HINGE:
            raise ValueError(f"Joint '{jname}' is not a hinge; only hinge joints supported")

        # A MuJoCo joint frame has the body's orientation, shifted by jnt_pos.
        joint_pos = model.jnt_pos[jid]
        origin = acc @ _translation(joint_pos)
        if model.jnt_limited[jid]:
            lower, upper = (float(x) for x in model.jnt_range[jid])
        else:
            lower, upper = -np.inf, np.inf
        joints.append(Joint(jname, origin, model.jnt_axis[jid].copy(), lower, upper))

        # Next offset is measured from this joint's frame, not the body frame.
        acc = _translation(-joint_pos)

    tool = acc @ _pose(model.site_pos[site_id], model.site_quat[site_id])
    return Chain(tuple(joints), tool)
