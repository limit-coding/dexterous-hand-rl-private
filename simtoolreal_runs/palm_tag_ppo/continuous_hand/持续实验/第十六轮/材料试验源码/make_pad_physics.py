"""Produce an isolated fixed-link variant of the exact installed GMH15 simulation task."""
import argparse
from pathlib import Path


def build(src,dst):
    s=src.read_text()
    edits=[
        ('import itertools','import os\nimport itertools'),
        ('Path(__file__).resolve().parents[2] / "assets/gmh15"','Path(os.environ["GMH15_PAD_ASSETS"]).resolve()'),
        ('options.collapse_fixed_joints = True','''self.split_pads = os.environ.get("GMH15_PAD_SEPARATE") == "1"
        options.collapse_fixed_joints = not self.split_pads'''),
        ('        props = self.gym.get_asset_rigid_shape_properties(hand)','''        fingers = ("thumb","index","middle","ring","pinky")
        self.pad_indices = []
        if self.split_pads:
            fixed = {f"right_{f}_tactile_link_0": f"right_{f}_link_2" for f in fingers}
            fixed["right_index_camera_link_0"] = "right_palm_link"
            assert len(names)==22 and all(child in names for child in fixed), names
            for child,parent in fixed.items():
                filters[child] = filters[parent]
            self.pad_indices = [names.index(f"right_{f}_tactile_link_0") for f in fingers]
        else:
            assert len(names)==16, names
        self.pad_body_names = list(names)
        props = self.gym.get_asset_rigid_shape_properties(hand)''')]
    for old,new in edits:
        assert s.count(old)==1,old
        s=s.replace(old,new)
    dst.write_text(s)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('destination',type=Path)
    a=p.parse_args()
    build(a.source,a.destination)
