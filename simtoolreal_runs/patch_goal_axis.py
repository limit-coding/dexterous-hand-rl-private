"""Add an optional fixed world goal axis (cfg env.goalAxis) to the GMH15 cube task.

With goalAxis set, every successive goal rotates the cube further about the same axis,
which gives continuous rotation while keeping the dense reward and observations unchanged.
Usage: python patch_goal_axis.py path/to/gmh15_cube.py
"""
import sys

path = sys.argv[1]
source = open(path).read()
if "fixed_goal_axis" in source:
    print("already patched")
    sys.exit(0)

anchor = "        self.spin_axis = torch.nn.functional.normalize(self.tensor(self.spin_axis_list), dim=0)\n"
addition = (
    "        # Optional fixed world axis for every goal: successive goals keep turning the cube\n"
    "        # the same way (continuous rotation); dense reward and observations are unchanged.\n"
    "        goal_axis = cfg[\"env\"].get(\"goalAxis\")\n"
    "        self.fixed_goal_axis = None if goal_axis is None else torch.nn.functional.normalize(\n"
    "            self.tensor(list(goal_axis)), dim=0)\n"
)
assert source.count(anchor) == 1
source = source.replace(anchor, anchor + addition)

anchor = (
    "        if axis is None:\n"
    "            axis = torch.randn((len(ids), 3), device=self.device)\n"
)
replacement = (
    "        if axis is None and self.fixed_goal_axis is not None:\n"
    "            axis = self.fixed_goal_axis.expand(len(ids), 3)\n"
) + anchor
assert source.count(anchor) == 1
source = source.replace(anchor, replacement)

open(path, "w").write(source)
print("patched")
