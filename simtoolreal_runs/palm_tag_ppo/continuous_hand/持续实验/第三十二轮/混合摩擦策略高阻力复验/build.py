from pathlib import Path
here=Path(__file__).resolve().parent
src=here.parent/'friction31_src/surface_handoff.py'
s=src.read_text()
before='    assert len(layout)==4\n    modes[layout]=np.arange(4)[:,None]'
assert s.count(before)==1
(here/'surface_handoff.py').write_text(s.replace(before,'    assert len(layout)==3\n    modes.fill(3)'))
