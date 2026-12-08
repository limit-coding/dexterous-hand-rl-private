"""Continuous-rotation options for the GMH15 cube task (Aero-style rotation, same observations).

Adds two config keys to the dense reward mode:
  goalRequireStill (default true): when false, a goal counts as reached as soon as the
      orientation error is inside tolerance, without the cube having to stop. With a fixed
      goalAxis and holdSteps=1 the goal becomes a carrot that keeps moving ahead of the cube.
  axisSpinScale (default 0): reward per radian of rotation about the goal axis since the
      previous step (capped by spinMaxRate, zero once the cube leaves spinPositionRadius).
Usage: python patch_continuous.py path/to/gmh15_cube.py
"""
import sys

path = sys.argv[1]
source = open(path).read()
if "require_still" in source:
    print("already patched")
    sys.exit(0)

anchor = "        goal_axis = cfg[\"env\"].get(\"goalAxis\")\n"
addition = (
    "        self.require_still = bool(cfg[\"env\"].get(\"goalRequireStill\", True))\n"
    "        self.axis_spin_scale = float(cfg[\"env\"].get(\"axisSpinScale\", 0.0))\n"
)
assert source.count(anchor) == 1, "apply patch_goal_axis.py first"
source = source.replace(anchor, addition + anchor)

anchor = "        near = (self.angle_error < self.success_tolerance) & (cube[:, 10:13].norm(dim=-1) < 1) & ~drop\n"
replacement = (
    "        still = (cube[:, 10:13].norm(dim=-1) < 1) | (not self.require_still)\n"
    "        near = (self.angle_error < self.success_tolerance) & still & ~drop\n"
)
assert source.count(anchor) == 1
source = source.replace(anchor, replacement)

anchor = (
    "                                       joint_velocity, self.reward_weights)\n"
)
addition = (
    "            if self.axis_spin_scale > 0:\n"
    "                spin = rotation_toward_goal.nan_to_num().clamp(-self.spin_max_step, self.spin_max_step)\n"
    "                spin = torch.where(distance < self.spin_radius, spin, torch.zeros_like(spin))\n"
    "                terms[\"axis_spin\"] = self.axis_spin_scale * spin\n"
)
assert source.count(anchor) == 1
source = source.replace(anchor, anchor + addition)

open(path, "w").write(source)
print("patched")
