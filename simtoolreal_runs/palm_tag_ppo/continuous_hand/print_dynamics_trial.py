"""Separate the mass and diagonal inertia effects of the 54 mm yellow/black print toolpath."""
import argparse
import json
from common import here, np
from matched_handoff import compare
from finger_palm_material import settled_policy


from cube_dynamics import set_cube_dynamics


def run(args):
    root=here/'run'
    estimate=json.loads((root/'printed_cube_inertia.json').read_text())
    weights=json.loads((root/'entry_library8.json').read_text())['weights'][1]
    print_mass=estimate['slicer_mass_g']/1000.
    ratios=np.array(estimate['diag_ratios_to_uniform'])
    names=['uniform_120g','uniform_slicer_mass','infill_slicer_mass']
    masses=[.120,print_mass,print_mass]
    inertias=[m*.054**2/6*r for m,r in zip(masses,(np.ones(3),np.ones(3),ratios))]
    force_write=None
    if args.sham:
        names.insert(1,'uniform_120g_rewritten')
        masses.insert(1,.120)
        inertias.insert(1,inertias[0].copy())
        force_write=[False,True,True,True]
    def configure(sim,layout):
        set_cube_dynamics(sim,layout,masses,inertias,force_write)
    args.steps=3000
    rows=compare(args,[0]*len(names),configure,settled_policy(weights))
    for name,moment,mass,row in zip(names,inertias,masses,rows):
        row.update(condition=name,mass_kg=mass,inertia_kg_m2=moment.tolist(),hold_ticks=30)
    meta=dict(seed=args.seed,n=args.n,radius_mm=args.radius_mm,rows=rows,weights=weights,source=estimate)
    (root/(args.out+'.json')).write_text(json.dumps(meta,allow_nan=False))
    print([(r['condition'],sum(r['passed']),sum(r['drops'])) for r in rows],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--n',type=int,required=True)
    p.add_argument('--radius-mm',type=float,required=True)
    p.add_argument('--out',required=True)
    p.add_argument('--sham',action='store_true')
    run(p.parse_args())
