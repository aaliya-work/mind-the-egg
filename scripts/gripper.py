"""Gripper helpers. The gripper is force-controlled like the real Franka Hand
(70 N continuous, 140 N max per datasheet): ctrl[7] = squeeze force per finger in N.
"""
OPEN = -10.0          # N, pushes the fingers apart (they stop at 4 cm each)
CLOSED_PRESS = 2.0    # N, fingers held together lightly, used when pressing with the fingertips
MAX_CONTINUOUS = 70.0


def open_gripper(data, force=10.0):
    data.ctrl[7] = -abs(force)


def grasp(data, force):
    """Close and squeeze with `force` newtons per finger."""
    data.ctrl[7] = min(abs(force), MAX_CONTINUOUS)
