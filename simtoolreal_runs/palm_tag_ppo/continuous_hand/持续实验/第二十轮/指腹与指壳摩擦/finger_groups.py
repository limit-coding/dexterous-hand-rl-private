FINGERS = ('thumb', 'index', 'middle', 'ring', 'pinky')


def shape_groups(body_names, ranges):
    groups = []
    for parts in [
        ['right_palm_link', 'right_index_camera_link_0'],
        ['right_' + f + '_tactile_link_0' for f in FINGERS],
        ['right_' + f + '_link_2' for f in FINGERS],
    ]:
        ids = set()
        for name in parts:
            shapes = ranges[body_names.index(name)]
            assert shapes.count >= 1
            ids.update(range(shapes.start, shapes.start + shapes.count))
        groups.append(ids)
    assert len(set.union(*groups)) == sum(map(len, groups))
    return groups
