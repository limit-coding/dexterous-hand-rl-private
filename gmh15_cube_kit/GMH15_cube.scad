// Dimensions in mm. The build plate is z=0 and the cube center is z=edge/2.
edge = 54;
bevel = 0.8;
assert(edge > 0 && bevel >= 0 && bevel < edge/2);
translate([0, 0, edge/2])
    hull()
        for (axis = [0:2])
            cube([for (i = [0:2]) i == axis ? edge : edge-2*bevel], center=true);
