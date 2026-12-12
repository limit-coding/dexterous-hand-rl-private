#include <math.h>
#include <stdio.h>
#include <mujoco/mujoco.h>

static mjModel *model;
static mjData *data;
static int obstacle[2], cube;

int init_gap(const char *path) {
    char error[1024] = {0};
    model = mj_loadXML(path, NULL, error, sizeof(error));
    if (!model) {
        fprintf(stderr, "%s\n", error);
        return 1;
    }
    data = mj_makeData(model);
    cube = mj_name2id(model, mjOBJ_GEOM, "cube");
    obstacle[0] = mj_name2id(model, mjOBJ_GEOM, "palm");
    obstacle[1] = mj_name2id(model, mjOBJ_GEOM, "housing");
    return cube < 0 || obstacle[0] < 0 || obstacle[1] < 0;
}

// Closest-point derivative for a rigid transformation of the moving cube.
// Inputs are centre + row-major rotation. Derivatives apply along SO(3).
void gap_batch(int n, const double *pose, double *distance, double *gradient) {
    for (int i = 0; i < n; ++i, pose += 12, gradient += 12) {
        mju_copy3(data->qpos, pose);
        mju_mat2Quat(data->qpos + 3, pose + 3);
        mj_forward(model, data);
        distance[i] = 0.2;
        mju_zero(gradient, 12);
        for (int g = 0; g < 2; ++g) {
            double witness[6];
            double d = mj_geomDistance(model, data, obstacle[g], cube, .2, witness);
            if (d >= distance[i]) continue;
            distance[i] = d;
            mju_zero(gradient, 12);
            if (fabs(d) < 1e-10) continue;
            double normal[3], lever[3], local[3];
            mju_sub3(normal, witness+3, witness);
            mju_scl3(normal, normal, 1. / d);
            mju_sub3(lever, witness+3, pose);
            mju_mulMatTVec3(local, data->geom_xmat + 9*cube, lever);
            for (int j=0; j<3; ++j) {
                gradient[j] = normal[j];
                for (int k=0; k<3; ++k)
                    gradient[3+3*j+k] = normal[j]*local[k];
            }
        }
    }
}
