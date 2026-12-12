"""Audit contemporaneous paired trials without reranking on validation seeds."""
import argparse
import json
from pathlib import Path

import numpy as np

from material_results import compare


def analyze(report, rng):
    arms = report.get('rows',report.get('ranking'))
    assert report.get('steps',3000) == 3000
    n = report['n']
    names = [r.get('condition') for r in arms]
    if report.get('mode') == 'validate' and 'adjustment' in arms[0]:
        assert len(arms)==5 and [r['cps'] for r in arms]==[None,8000,8000,4500,4500]
        pairs = [(1,2),(3,4)]
        names = ['reference','original_8000','trained_8000','original_4500','trained_4500']
    elif report.get('mode') == 'curve_validate':
        assert arms[-1]['projected'] and not arms[-2]['projected'] and arms[-2]['curve']==arms[-1]['curve']
        pairs = [(len(arms)-2,len(arms)-1)]
        names = [('planned_' if r['projected'] else 'original_') + str(r['curve']) for r in arms]
    elif names == ['measured','regular_send','startup_cap20','startup_cap36','startup_cap60']:
        pairs=[(0,j) for j in range(1,5)]
    elif names==['cycle_0_cube_original','cycle_0_cube_half','cycle_1_cube_original','cycle_1_cube_half']:
        assert [r['cube_friction'] for r in arms]==[report['original_friction']*f for f in (1.,.5,1.,.5)]
        assert arms[0]['setting']==arms[1]['setting'] and arms[2]['setting']==arms[3]['setting']
        pairs=[(0,2),(1,3),(0,1),(2,3)]
    elif names==[f'cycle_{i}_{c}' for i in (0,1) for c in ('original','palm_cube_pair_disabled')]:
        assert all(r['contact'] in r['condition'] for r in arms)
        pairs=[(0,2),(1,3),(0,1),(2,3)]
    elif names==[f'rhythm_{i//2}_warp_{i%2}_touch_{lag}ms' for i in range(4) for lag in (0,40)]:
        assert report['clock'] in ('regular','sdk')
        for i,r in enumerate(arms):
            assert (r['slower'],r['warped'],r['touch_age_ms'])==(bool(i//4),bool((i//2)%2),40*(i%2))
        pairs=[(0,2),(1,3),(4,6),(5,7),(0,4),(1,5)]
    elif len(names)==4 and names[0]=='ppo_0_touch_age_0ms':
        chosen=arms[2]['iteration']
        assert chosen in (5,10,20) and names==[f'ppo_{i}_touch_age_{lag}ms' for i in (0,chosen) for lag in (0,40)]
        assert all(r['peak_motor_residual']==0 for r in arms[:2])
        assert all(0<r['peak_motor_residual']<=.050001 for r in arms[2:])
        pairs=[(0,2),(1,3),(0,1),(2,3)]
    elif names == [f'cycle_{i}_{s}' for i in (0,1) for s in ('combined','pad','pad_quantized')]:
        assert report['split'] and len(report['body_names'])==22
        for row in arms:
            live,combined,pad,only=row['live_force_samples']
            assert 0<=only<=combined<=live and 0<=combined-only<=pad<=live
        pairs=[(3,5),(2,5),(0,2),(0,3),(3,4),(4,5),(0,1),(1,2)]
    elif names == [f'ppo_{20*(i//2)}_warp_{i%2}_{timing}' for i in range(4) for timing in ('sync','scan')]:
        assert len(report['checkpoint_sha256'])==64
        assert all(row['peak_motor_residual']==0 for row in arms[:4])
        assert all(0<row['peak_motor_residual']<=.050001 for row in arms[4:])
        pairs=[(3,7),(2,6),(1,5),(0,4),(5,7),(4,6)]
    elif names == [f'warp_{i}_{timing}' for i in (0,1) for timing in ('sync','common40','scan')]:
        for row in arms:
            lag=np.asarray(row['finger_lag_ms'])
            ages=np.asarray(row['mean_age_ms'])
            expected={'scan':[0,80,60,40,20],'common40':[40]*5,'sync':[0]*5}[row['schedule']]
            np.testing.assert_array_equal(lag,expected)
            assert np.ptp(ages-lag)<.5 and min(row['max_age_ms'])>=max(ages)-max(lag)
        pairs=[(4,5),(2,5),(0,3),(1,4),(3,5)]
    elif names == [f'support_{i}_{timing}' for i in (0,1,2) for timing in ('sync','scan')]:
        assert report['mode']=='validate'
        assert [r['choice'][2] for r in arms]==[0,0,2,2,1,1]
        assert arms[2]['choice'][:2]==arms[4]['choice'][:2]
        assert all(0<r['peak_pinky_adjustment']<=r['choice'][0]+1.e-6 for r in arms[2:])
        pairs=[(1,5),(3,5),(0,4),(2,4),(1,3),(0,2)]
    elif names == ['cycle_0_combined','cycle_1_combined']:
        assert not report['split'] and len(report['body_names'])==16
        pairs=[(0,1)]
    elif names == ['cycle_0','cycle_1']:
        assert arms[0]['setting'][0]==0 and arms[1]['setting'][0]!=0
        assert all(r['bins']==550 and sum(r['passed'])==len(r['backward_per_pass']) for r in arms)
        pairs=[(0,1)]
    elif names == ['stroke_0_touch_age_0ms','stroke_0_touch_age_40ms','stroke_1_touch_age_0ms','stroke_1_touch_age_40ms']:
        assert [r['touch_age_ms'] for r in arms]==[0,40,0,40]
        assert arms[0]['setting']==arms[1]['setting']==[1.,1.,0.,0.]
        assert arms[2]['setting']==arms[3]['setting']
        if report.get('mode')=='sdk_validate':
            assert report['usb_source']=='sdk-retry-usb.txt' and report['previous']=='fusion_sharedloop12_select'
            expected=60*80/report['cycle_s']
            assert all(abs(count-expected)<3 for r in arms for count in r['writes_per_episode_minmax'])
        else:
            assert all(r['writes_per_episode_minmax'][0]>=599 and r['writes_per_episode_minmax'][1]<=600 for r in arms)
        pairs=[(0,2),(1,3),(0,1),(2,3)]
    elif names == ['fixed_entry','clock_aligned','shuffled_wait']:
        waits=[np.asarray(r['wait_ticks'],int) for r in arms]
        assert not waits[0].any() and waits[1].min()>=0 and waits[1].max()<=report['max_wait_ticks']
        donor=np.asarray(report['shuffled_donor'],int)
        np.testing.assert_array_equal(np.sort(donor),np.arange(n))
        assert np.all(donor!=np.arange(n))
        np.testing.assert_array_equal(waits[1][donor],waits[2])
        pairs=[(2,1),(0,1),(0,2)]
    elif names == ['phase_baseline','incoming_1','incoming_2']:
        assert arms[1]['support_settings'][2]==0 and abs(arms[2]['support_settings'][2])==1
        assert arms[1]['support_settings'][:2]==arms[2]['support_settings'][:2]
        pairs=[(0,2),(1,2),(0,1)]
    elif names == ['fused_baseline','support_1','support_2']:
        assert not arms[1]['support_settings'][2] and arms[2]['support_settings'][2]
        assert arms[1]['support_settings'][:2]==arms[2]['support_settings'][:2]
        pairs = [(0,2),(1,2),(0,1)]
    elif names == ['reference','cadence','slew','both','both_trained']:
        pairs = [(3,4),(0,1),(0,2),(0,3)]
    elif names == ['original','palm_friction_zero','palm_cube_pair_disabled']:
        pairs = [(0,2),(0,1)]
    elif 'speed_and_all_leads' in names:
        pairs = [(0,1),(0,2)]
    elif 'optimized_read_write_trained' in names:
        pairs = [(2,4),(0,1),(1,2),(2,3)]
        if 'optimized_read_write_both' in names:
            pairs += [(2,5),(4,6),(2,6)]
    elif report.get('mode') == 'validate' and 'entry' in arms[0]:
        assert len(arms)==2 and arms[0]['entry']==[0.,0.] and any(arms[1]['entry'])
        pairs = [(0,1)]
        names = ['original_entry','trained_entry']
    else:
        raise ValueError('Unrecognized validation layout')
    out = []
    for r,name in zip(arms,names):
        passed,drop,bad = (np.asarray(r[k],bool) for k in ('passed','drops','invalid'))
        turns,tail,slow = (np.asarray(r[k]) for k in ('turns','last10','min2'))
        assert len(passed)==n
        np.testing.assert_array_equal(passed,~(drop|bad)&(turns>=6)&(tail>=1)&(slow>=15))
        kept = ~(drop|bad)
        out.append(dict(condition=name,passed=int(passed.sum()),dropped=int(drop.sum()),
                        intact_slow=int((kept & (slow<15)).sum()),intact_low_turns=int((kept & (turns<6)).sum()),
                        intact_low_tail=int((kept & (tail<1)).sum()),
                        median_success_turns=float(np.median(turns[passed])) if passed.any() else None))
    differences = []
    for i,j in pairs:
        difference = {k:compare(np.asarray(arms[i][k]),np.asarray(arms[j][k]),rng) for k in ('passed','drops')}
        differences.append(dict(left=names[i],right=names[j],**difference))
    return dict(seed=report['seed'],n=n,radius_mm=report['radius_mm'],rows=out,contrasts=differences)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('reports',type=Path,nargs='+')
    args=p.parse_args()
    for path in args.reports:
        report=json.loads(path.read_text())
        result=analyze(report,np.random.default_rng(np.random.SeedSequence([report['seed'],491])))
        path.with_name(path.stem+'_paired.json').write_text(json.dumps(result,indent=2,allow_nan=False))
        print([(r['condition'],r['passed'],r['dropped']) for r in result['rows']])
        print([(r['left'],r['right'],r['passed']['ci_pp']) for r in result['contrasts']])
