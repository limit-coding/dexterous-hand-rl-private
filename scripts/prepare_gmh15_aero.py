"""Adapt only the hand-dependent parts of a disposable Aero worktree."""
import argparse
import json
from pathlib import Path
import re
import subprocess


REVISION = "1bd244fa9c51fa7074c7a449934f556d898f7a15"


def prepare(playground: Path, model_dir: Path):
    revision = subprocess.check_output(["git", "-C", playground, "rev-parse", "HEAD"], text=True).strip()
    if revision != REVISION:
        raise ValueError(f"Expected pinned Aero revision {REVISION}, got {revision}")
    model = json.loads((model_dir / "gmh15.json").read_text())
    package = "mujoco_playground/_src/manipulation/aero_hand"

    def original(file):
        return subprocess.check_output(["git", "-C", playground, "show", f"HEAD:{package}/{file}"], text=True)

    def replace(source, old, new):
        if source.count(old) != 1:
            raise ValueError(f"Expected one occurrence of {old!r} in the pinned source")
        return source.replace(old, new)

    directory = playground / package
    constants = original("aero_hand_constants.py")
    constants += (
        "\n# GMH15 hardware adapter. The official task and PPO config are unchanged.\n"
        "from pathlib import Path\n"
        f"CUBE_XML = Path({str(model_dir / 'gmh15.xml')!r})\n"
        f"JOINT_NAMES = {model['joint_names']!r}\n"
        f"HAND_BODY_NAMES = {model['hand_body_names']!r}\n"
        f"CUBE_CENTER = {model['cube_center']!r}\n"
        f"NQ = NV = {len(model['joint_names'])}\n"
    )
    (directory / "aero_hand_constants.py").write_text(constants)

    base = original("base.py")
    # Vendor mesh references are absolute in the built XML.
    base = replace(base, "self._model_assets = get_assets()", "self._model_assets = {}")
    (directory / "base.py").write_text(base)

    task = original("rotate_z.py")
    task = replace(task, "jp.array([0.1, 0.0, 0.05])", "jp.array(consts.CUBE_CENTER)")
    if model["sim_dt"] != 0.01:
        task = replace(task, "sim_dt=0.01,", f"sim_dt={model['sim_dt']},")
    task, modified = re.subn(r"  hand_body_names = \[\n.+?\n  \]", "  hand_body_names = consts.HAND_BODY_NAMES",
                             task, flags=re.DOTALL)
    if modified != 1 or task.count("(16,)") != 4:
        raise ValueError("Unexpected domain-randomization layout in pinned source")
    task = task.replace("(16,)", "(consts.NQ,)")
    (directory / "rotate_z.py").write_text(task)
    print("Applied GMH15 geometry, home pose, sensor units, and body/joint indexing to", revision)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("playground", type=Path)
    parser.add_argument("model_dir", type=Path)
    args = parser.parse_args()
    prepare(args.playground.resolve(), args.model_dir.resolve())
