from split import route
# First entry reproduces the nominal asymmetric material pair from the minute test.
PAIRS=[(.1,.8),(0.,0.),(.8,.8),(1.2,1.2)]
NAMES=['nominal','zero','both080','both120']
def material_route(gym,env,hand,cube,palm,mode):
    route(gym,env,hand,cube,palm,1)
    hp=gym.get_actor_rigid_shape_properties(env,hand)
    cp=gym.get_actor_rigid_shape_properties(env,cube)
    mu,cube_mu=PAIRS[mode]
    for j in palm:hp[j].friction=mu
    cp[1].friction=cube_mu
    gym.set_actor_rigid_shape_properties(env,hand,hp)
    gym.set_actor_rigid_shape_properties(env,cube,cp)
