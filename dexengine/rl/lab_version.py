"""Settings needed by CPU launch planning before the simulator is imported."""

from importlib.util import find_spec

LAB3 = find_spec("isaaclab_isaacsim") is not None
EFFORT = "joint_effort_limit" if LAB3 else "effort_limit_sim"
VELOCITY = "joint_velocity_limit" if LAB3 else "velocity_limit_sim"
