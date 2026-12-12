import hashlib
from pathlib import Path
here=Path(__file__).resolve().parent
src=here.parent/'friction31_src'
raw=(src/'gmh15_task.py').read_bytes()
assert hashlib.sha256(raw).hexdigest()=='3cc04b005be135480d3c7e33a022af7c99953070af5a89402638f9bd5db74af5'
def edited(s,pairs):
    for a,b in pairs:
        assert s.count(a)==1,a
        s=s.replace(a,b)
    return s
(here/'gmh15_task.py').write_text(edited(raw.decode(),[
    ('from split import twin_asset,route','from split import twin_asset\n        from materials import material_route'),
    ('env,twin if modes[i] else cube,cube_pose','env,twin,cube_pose'),
    ('            route(self.gym,env,hand_actor,actor','            material_route(self.gym,env,hand_actor,actor')]))
s=(src/'calibrate.py').read_text()
s=edited(s,[('from split import twin_asset','from split import twin_asset\nfrom materials import PAIRS'),
            ('529817','318659'),('twin if mode else stock','twin'),("0. if mode==2 else .1","PAIRS[mode][0]"),
            ('cprops[0].filter=1 if mode else 0','cprops[0].filter=1'),
            ('            if mode:\n                cprops[1].filter=3 if mode==3 else 2\n                cprops[1].friction=0. if mode==2 else .8',
             '            cprops[1].filter=2\n            cprops[1].friction=PAIRS[mode][1]'),
            ('fusion_friction31_coupon','fusion_highmu32_coupon')])
i=s.index('        checks={}')
j=s.index('        out=dict',i)
s=s[:i]+"""        checks={}
        for angle in [0,20,42]:
            f=lambda site,m,k:np.array(rows[f'{site}_{m}_{angle}'][k])
            for m in range(4):
                checks[f'support_{m}_{angle}']=max(abs(f('palm',m,'normal')))<4
                checks[f'finger_{m}_{angle}']=max(abs(f('finger',m,'down')-f('finger',0,'down').mean()))<4
            zero=f('palm',1,'down')
            expected=1000*.5*9.81*np.sin(np.radians(angle))*.3**2
            checks[f'frictionless_{angle}']=max(abs(zero-expected))<8
            if angle==42:
                means=[f('palm',m,'down').mean() for m in range(4)]
                checks['high_slides_less_than_nominal']=means[0]-means[3]>10
                checks['nominal_slides_less_than_zero']=means[1]-means[0]>10
                checks['middle_between_extremes']=means[3]-3<=means[2]<=means[0]+3
"""+s[j:]
(here/'calibrate.py').write_text(s)
