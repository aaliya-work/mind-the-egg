"""Make models/panda_torque.xml from Menagerie's models/panda.xml.

Changes:
  1. Arm actuators 1-7: position servos -> torque motors (ctrl = joint torque, N*m).
  2. Adds two sites on the hand: ft_site (wrist, for the force/torque sensor)
     and ee_site (tool center point, between the fingertips).
  3. Gripper (actuator8): force-controlled, like the real Franka Hand (70 N continuous).
     ctrl = squeeze force per finger in N. Positive closes, negative opens.
     Finger joint damping 100 N*s/m limits finger speed (about 0.1 m/s at 10 N).
  4. Fixes the "home" keyframe so its ctrl matches (arm torques 0, gripper opening with 10 N).
"""
import re
from pathlib import Path

MODELS = Path(__file__).resolve().parent.parent / "models"
src = (MODELS / "panda.xml").read_text()

# 1. Replace the 7 arm actuators with motors (real Panda torque limits).
limits = [87, 87, 87, 87, 12, 12, 12]
motors = "\n".join(
    f'    <motor name="actuator{i}" joint="joint{i}" ctrlrange="-{t} {t}"/>'
    for i, t in enumerate(limits, start=1)
)
src, n = re.subn(
    r'    <general class="panda" name="actuator1".*?(?=    <!-- Remap)',
    motors + "\n",
    src,
    flags=re.S,
)
assert n == 1, "could not find arm actuators"

# 2. Add sites inside the hand body (right after its inertial line).
hand_inertial = '<inertial mass="0.73" pos="-0.01 0 0.03" diaginertia="0.001 0.0025 0.0017"/>'
sites = (
    hand_inertial
    + '\n                      <site name="ft_site" pos="0 0 0" size="0.01" rgba="1 0 0 1"/>'
    + '\n                      <site name="ee_site" pos="0 0 0.1034" size="0.01" rgba="0 1 0 1"/>'
)
assert src.count(hand_inertial) == 1, "could not find hand body"
src = src.replace(hand_inertial, sites)

# 3. Gripper: force control. The tendon "split" is 0.5*(finger1 + finger2), so gear -2 gives
#    each finger a closing force equal to ctrl (in N).
src, n = re.subn(r'    <!-- Remap original ctrlrange.*?</actuator>',
                 '    <motor name="actuator8" tendon="split" gear="-2" ctrlrange="-70 70"/>\n  </actuator>',
                 src, flags=re.S)
assert n == 1, "could not find gripper actuator"
src, n = re.subn(r'(<default class="finger">\s*<joint axis="0 1 0" type="slide" range="0 0.04")',
                 r'\1 damping="100"', src)
assert n == 1, "could not find finger joint default"

# 4. Keyframe: torques start at 0, gripper opening (-10 N).
src, n = re.subn(r'ctrl="0 0 0 -1.57079 0 1.57079 -0.7853 255"', 'ctrl="0 0 0 0 0 0 0 -10"', src)
assert n == 1, "could not find home keyframe"

(MODELS / "panda_torque.xml").write_text(src)
print("wrote", MODELS / "panda_torque.xml")
