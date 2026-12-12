"""Track held, dropped and recovered outcomes in episodes that first fail on early slow rotation."""
from pathlib import Path
import json
import numpy as np

folder = Path(__file__).resolve().parent
source = folder.parent / "第二十二轮"
seeds = [862714, 354981]
results = {}
for seed in seeds:
    stem = f"fusion_padtrain22_{seed}"
    report = json.loads((source / f"{stem}.json").read_text())
    gates = json.loads((folder / f"{stem}_gates.json").read_text())
    late = json.loads((folder / f"{stem}_late.json").read_text())
    assert all(record["seed"] == seed for record in (report, gates, late))
    for row, gate, tail in zip(report["rows"], gates["rows"], late["rows"], strict=True):
        name = row["condition"]
        assert gate["condition"] == tail["condition"] == name and not any(row["invalid"])
        first_slow = np.asarray(gate["first_slow_end_tick"])
        drop = np.asarray(gate["first_drop_tick"])
        mask = (first_slow > 100) & (first_slow <= 210) & (first_slow < drop)
        assert not np.any(np.asarray(row["passed"])[mask])
        held = np.logical_not(row["drops"])
        np.testing.assert_array_equal(held, drop > 3000)
        recovered = np.asarray(tail["qualified_late48"])
        assert np.all(~recovered | held)
        stats = dict(slow_first=int(mask.sum()), later_dropped=int((mask & ~held).sum()),
                     held_missed_late=int((mask & held & ~recovered).sum()),
                     held_passed_late=int((mask & recovered).sum()))
        assert stats["slow_first"] == sum(v for k,v in stats.items() if k != "slow_first")
        results.setdefault(name, []).append(stats)
counts = {name:{k:sum(r[k] for r in rows) for k in rows[0]} for name,rows in results.items()}
expected = json.loads((folder / "多摩擦首次失利时段.json").read_text())["pooled"]
assert all(v["slow_first"] == expected[k]["bins"][1]["first_slow"] for k,v in counts.items())
(folder / "起手慢转后续表现.json").write_text(json.dumps(dict(seeds=seeds,counts=counts,by_seed=results),indent=2))
