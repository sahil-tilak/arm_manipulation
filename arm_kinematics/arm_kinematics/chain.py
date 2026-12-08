"""Chain description: a serial arm as a list of revolute joints.

Same idea as a URDF: every joint has a fixed offset from its parent and a rotation axis.
This file uses only numpy (no mujoco), so it also works under ROS's system Python.

Conventions (shared by every function in this package):
  - Units: metres and radians.
  - A 4x4 homogeneous transform ("pose") holds a 3x3 rotation and a 3-vector translation:
        [ R  p ]
        [ 0  1 ]
  - ``T_a_b`` means "the pose of frame b, written in frame a". Its translation is where
    b's origin is, seen from a.
  - Joint i has its own frame. When q_i = 0 this frame sits at ``origin_i`` relative to
    the previous joint's frame (for joint 0: relative to the chain's base frame).
  - The joint turns its frame about ``axis`` (a unit vector written in the joint's own frame),
    right-hand rule: positive q_i = counter-clockwise when looking down the axis toward
    the joint.
  - ``Chain.tool`` is the fixed pose of the tool point in the LAST joint's frame.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, eq=False)
class Joint:
    """One revolute joint.

    name:   label, e.g. "shoulder_lift".
    origin: (4, 4) pose of this joint's frame in the previous joint's frame, at q = 0.
    axis:   (3,) unit rotation axis, written in this joint's own frame.
    lower, upper: joint limits in radians.
    """

    name: str
    origin: np.ndarray
    axis: np.ndarray
    lower: float
    upper: float

    def __post_init__(self):
        # frozen dataclass: use object.__setattr__ to store the cleaned-up arrays.
        origin = np.asarray(self.origin, dtype=float)
        axis = np.asarray(self.axis, dtype=float)
        if origin.shape != (4, 4):
            raise ValueError(f"Joint '{self.name}': origin must be (4, 4), got {origin.shape}")
        if axis.shape != (3,):
            raise ValueError(f"Joint '{self.name}': axis must be (3,), got {axis.shape}")
        if not np.isclose(np.linalg.norm(axis), 1.0):
            raise ValueError(f"Joint '{self.name}': axis must have unit length")
        object.__setattr__(self, "origin", origin)
        object.__setattr__(self, "axis", axis)


@dataclass(frozen=True, eq=False)
class Chain:
    """A serial chain of revolute joints, base -> tool.

    joints: tuple of Joint, ordered from the base outward.
    tool:   (4, 4) pose of the tool point in the last joint's frame.
    """

    joints: tuple
    tool: np.ndarray

    def __post_init__(self):
        tool = np.asarray(self.tool, dtype=float)
        if tool.shape != (4, 4):
            raise ValueError(f"Chain: tool must be (4, 4), got {tool.shape}")
        object.__setattr__(self, "joints", tuple(self.joints))
        object.__setattr__(self, "tool", tool)

    @property
    def n_joints(self) -> int:
        return len(self.joints)
