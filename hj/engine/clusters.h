#ifndef HJ_ENGINE_CLUSTERS_H
#define HJ_ENGINE_CLUSTERS_H

#include <math.h>

#ifndef HJ_G
#define HJ_G (4.0 * M_PI * M_PI)
#endif
#define HJ_AU_PER_PC 206265.0
#define HJ_A_OVER_RH 0.766

typedef enum {
    HJ_CLUSTER_PLUMMER = 0,
    HJ_CLUSTER_TABULATED = 1,
} HJClusterKind;

typedef struct {
    double r0;
    double expansion_rate;
    double m_fixed;
    double inv_m_avg_e6;
    double m0;
    double m1;
    double t_age;
} HJPlummerParams;

typedef struct {
    int n_lag;
    int n_t;
    double lag_min;
    double inv_dlag;
    double t_min;
    double inv_dt;
    const double* n_tot_grid;   /* row-major [n_lag * n_t] */
    const double* sigma_v_grid; /* row-major [n_lag * n_t] */
} HJTabulatedCluster;

typedef struct {
    HJClusterKind kind;
    HJPlummerParams plummer;
    HJTabulatedCluster tab;
} HJCluster;

typedef struct {
    double m_min;
    double m_br;
    double m_max;
    double p1;
    double p2;
    double y_crit;
    double m_min_p1;
    double m_br_p1_diff;
    double m_br_p2;
    double m_max_p2_diff;
} HJIMFParams;

static inline void hj_plummer_env(
    const HJPlummerParams* p,
    double lagrange,
    double t,
    double* n_tot,
    double* sigma_v
) {
    double rh = pow(pow(p->r0, 1.5) + p->expansion_rate * t, 2.0 / 3.0);
    double a_t = HJ_A_OVER_RH * rh;
    double u = pow(lagrange, 2.0 / 3.0);
    double r = sqrt(u / (1.0 - u)) * a_t;
    double x = r / a_t;
    double rho = (3.0 * p->m_fixed / (4.0 * M_PI * a_t * a_t * a_t)) * pow(1.0 + x * x, -2.5);
    *n_tot = rho * p->inv_m_avg_e6;
    double r_au = r * HJ_AU_PER_PC;
    double a_au = a_t * HJ_AU_PER_PC;
    double M_t = p->m0 + (p->m1 - p->m0) * (t / p->t_age);
    *sigma_v = sqrt(HJ_G * M_t / (6.0 * sqrt(r_au * r_au + a_au * a_au)));
}

static inline void hj_tabulated_env(
    const HJTabulatedCluster* tab,
    double lagrange,
    double t,
    double* n_tot,
    double* sigma_v
) {
    int i0 = 0, i1 = 0;
    double fl = 0.0;
    if (tab->n_lag > 1) {
        double pos = (lagrange - tab->lag_min) * tab->inv_dlag;
        if (pos <= 0.0) {
            i0 = 0; i1 = 0; fl = 0.0;
        } else if (pos >= (double)(tab->n_lag - 1)) {
            i0 = tab->n_lag - 1; i1 = i0; fl = 0.0;
        } else {
            i0 = (int)pos;
            i1 = i0 + 1;
            fl = pos - (double)i0;
        }
    }

    int j0 = 0, j1 = 0;
    double ft = 0.0;
    if (tab->n_t > 1) {
        double pos = (t - tab->t_min) * tab->inv_dt;
        if (pos <= 0.0) {
            j0 = 0; j1 = 0; ft = 0.0;
        } else if (pos >= (double)(tab->n_t - 1)) {
            j0 = tab->n_t - 1; j1 = j0; ft = 0.0;
        } else {
            j0 = (int)pos;
            j1 = j0 + 1;
            ft = pos - (double)j0;
        }
    }

    int stride = tab->n_t;
    int idx00 = i0 * stride + j0;
    int idx01 = i0 * stride + j1;
    int idx10 = i1 * stride + j0;
    int idx11 = i1 * stride + j1;

    double w00 = (1.0 - fl) * (1.0 - ft);
    double w01 = (1.0 - fl) * ft;
    double w10 = fl * (1.0 - ft);
    double w11 = fl * ft;

    *n_tot = w00 * tab->n_tot_grid[idx00] + w01 * tab->n_tot_grid[idx01]
           + w10 * tab->n_tot_grid[idx10] + w11 * tab->n_tot_grid[idx11];
    *sigma_v = w00 * tab->sigma_v_grid[idx00] + w01 * tab->sigma_v_grid[idx01]
             + w10 * tab->sigma_v_grid[idx10] + w11 * tab->sigma_v_grid[idx11];
}

static inline void hj_cluster_env(
    const HJCluster* c,
    double lagrange,
    double t,
    double* n_tot,
    double* sigma_v
) {
    if (c->kind == HJ_CLUSTER_PLUMMER) {
        hj_plummer_env(&c->plummer, lagrange, t, n_tot, sigma_v);
    } else {
        hj_tabulated_env(&c->tab, lagrange, t, n_tot, sigma_v);
    }
}

static inline double hj_sample_m3(double u, const HJIMFParams* imf) {
    if (imf->y_crit > 0.0 && (imf->y_crit >= 1.0 || u <= imf->y_crit)) {
        double w = u / imf->y_crit;
        if (imf->p1 == 0.0) {
            return imf->m_min * exp(w * imf->m_br_p1_diff);
        }
        return pow(imf->m_min_p1 + w * imf->m_br_p1_diff, 1.0 / imf->p1);
    }
    double w = (u - imf->y_crit) / (1.0 - imf->y_crit);
    if (imf->p2 == 0.0) {
        return imf->m_br * exp(w * imf->m_max_p2_diff);
    }
    return pow(imf->m_br_p2 + w * imf->m_max_p2_diff, 1.0 / imf->p2);
}

#endif /* HJ_ENGINE_CLUSTERS_H */
