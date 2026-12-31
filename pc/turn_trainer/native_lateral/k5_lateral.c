/* Offline, fixed dimensions. The Python wrapper validates sizes and finiteness.
 * Same references and warm start as lat_mpc.py and assist_response._seed_solver.
 * One capsule per thread. No file, network, vehicle or control interfaces.
 */
#include <stddef.h>
#include "acados_solver_lat.h"
#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT __attribute__((visibility("default")))
#endif
#if LAT_N != 32 || LAT_NX != 4 || LAT_NU != 1 || LAT_NP != 2 || LAT_NY != 5 || LAT_NYN != 3
#error Incompatible lateral solver
#endif

EXPORT void k5_free(lat_solver_capsule *s) {
    if (s) {
        lat_acados_free(s);
        lat_acados_free_capsule(s);
    }
}

EXPORT lat_solver_capsule *k5_create(const double *weights) {
    lat_solver_capsule *s = lat_acados_create_capsule();
    if (!s) return NULL;
    if (lat_acados_create(s)) {
        lat_acados_free_capsule(s);
        return NULL;
    }
    double W[25] = {0}, WN[9] = {0};
    for (int i = 0; i < 5; ++i) W[6*i] = weights[i];
    for (int i = 0; i < 3; ++i) WN[4*i] = weights[i];
    for (int i = 0; i <= LAT_N; ++i)
        ocp_nlp_cost_model_set(s->nlp_config, s->nlp_dims, s->nlp_in, i, "W", i < LAT_N ? W : WN);
    return s;
}

EXPORT int k5_solve(lat_solver_capsule *s, double *prior, double *initial, double *p,
                    const double *reference, double *out) {
    ocp_nlp_config *cfg = s->nlp_config;
    ocp_nlp_dims *dims = s->nlp_dims;
    const int first_u = (LAT_N + 1) * LAT_NX;
    const double gain = p[0] + 10.0;
    for (int i = 0; i <= LAT_N; ++i) {
        ocp_nlp_out_set(cfg, dims, s->nlp_out, i, "x", prior + 4*i);
        if (i < LAT_N) ocp_nlp_out_set(cfg, dims, s->nlp_out, i, "u", prior + first_u + i);
    }
    ocp_nlp_constraints_model_set(cfg, dims, s->nlp_in, 0, "lbx", initial);
    ocp_nlp_constraints_model_set(cfg, dims, s->nlp_in, 0, "ubx", initial);
    for (int i = 0; i <= LAT_N; ++i) {
        double y[5] = {reference[3*i], gain * reference[3*i+1], gain * reference[3*i+2], 0., 0.};
        ocp_nlp_cost_model_set(cfg, dims, s->nlp_in, i, "yref", y);
        if (lat_acados_update_params(s, i, p + 2*i, LAT_NP)) return -1;
    }
    int status = lat_acados_solve(s);
    if (status) return status;
    for (int i = 0; i <= LAT_N; ++i) {
        ocp_nlp_out_get(cfg, dims, s->nlp_out, i, "x", out + 4*i);
        if (i < LAT_N) ocp_nlp_out_get(cfg, dims, s->nlp_out, i, "u", out + first_u + i);
    }
    ocp_nlp_eval_cost(s->nlp_solver, s->nlp_in, s->nlp_out);
    ocp_nlp_get(cfg, s->nlp_solver, "cost_value", out + first_u + LAT_N);
    return 0;
}
