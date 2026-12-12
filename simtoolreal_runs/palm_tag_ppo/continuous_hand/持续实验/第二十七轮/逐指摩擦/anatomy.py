from finger_groups import FINGERS,shape_groups

def anatomical_groups(names,ranges):
    palm,pads,shell=shape_groups(names,ranges)
    groups=[]
    for finger in FINGERS:
        span=ranges[names.index('right_'+finger+'_tactile_link_0')]
        ids=set(range(span.start,span.start+span.count))
        assert len(ids)==1
        groups.append(ids)
    assert set.union(*groups)==pads and len(pads)==5
    return [palm,*groups,shell]
