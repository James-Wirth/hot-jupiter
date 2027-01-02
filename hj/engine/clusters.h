#ifndef HJ_ENGINE_CLUSTERS_H
#define HJ_ENGINE_CLUSTERS_H

#include <math.h>

#ifndef HJ_G
#define HJ_G (4.0 * M_PI * M_PI)
#endif
#ifndef HJ_R_SUN_AU
#define HJ_R_SUN_AU 0.004650467260962157
#endif
#define HJ_AU_PER_PC 206265.0
#define HJ_A_OVER_RH 0.766
/* Standard deviation of logit(U(0,1)) = pi / sqrt(3) */
#define HJ_LOGIT_STD 1.8137993642342178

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

/* Main-sequence lifetime [Myr] fit across 0.1 - 100 M_sun */
static inline double hj_ms_lifetime_myr(double m_zams) {
    if (m_zams <= 0.0) {
        return 1.0e12;
    }
    return 10000.0 * pow(m_zams, -2.5) + 3.0;
}

/* Initial-Final Mass Relation (Kalirai et al. 2008 WD; standard NS/BH).
 * out_kind: 1 = WD, 2 = NS, 3 = BH. */
static inline double hj_remnant_mass(double m_zams, int* out_kind) {
    if (m_zams < 8.0) {
        if (out_kind) *out_kind = 1;
        double m_wd = 0.109 * m_zams + 0.394;
        return m_wd < m_zams ? m_wd : m_zams;
    }
    if (m_zams < 20.0) {
        if (out_kind) *out_kind = 2;
        return 1.4;
    }
    if (out_kind) *out_kind = 3;
    double m_bh = 0.35 * m_zams;
    return m_bh > 30.0 ? 30.0 : m_bh;
}

/* Map ZAMS mass to present-day mass at age t_myr. out_kind: 0=MS, 1=WD, 2=NS, 3=BH */
static inline double hj_evolve_perturber_mass(double m_zams, double t_myr, int* out_kind) {
    if (t_myr <= hj_ms_lifetime_myr(m_zams)) {
        if (out_kind) *out_kind = 0;
        return m_zams;
    }
    return hj_remnant_mass(m_zams, out_kind);
}

/* Host-star evolutionary state (MS -> RGB expansion -> adiabatic WD/remnant) */
static inline void hj_host_star_state(
    double m1_zams,
    double t_myr,
    double stellar_radius_exp,
    double rgb_max_radius_au,
    double* out_m1,
    double* out_r_star,
    double* out_r_rgb_peak,
    int* out_is_remnant
) {
    double t_ms = hj_ms_lifetime_myr(m1_zams);
    double t_gb = 0.12 * t_ms;
    double r_ms = HJ_R_SUN_AU * pow(m1_zams, stellar_radius_exp);
    double m_cap = m1_zams < 2.0 ? m1_zams : 2.0;
    double r_rgb = rgb_max_radius_au * sqrt(m_cap);
    if (r_rgb < r_ms) r_rgb = r_ms;
    if (out_r_rgb_peak) *out_r_rgb_peak = r_rgb;

    if (t_myr <= t_ms) {
        *out_m1 = m1_zams;
        *out_r_star = r_ms;
        *out_is_remnant = 0;
    } else if (t_myr < t_ms + t_gb) {
        double frac = (t_myr - t_ms) / t_gb;
        *out_m1 = m1_zams;
        *out_r_star = r_ms * pow(r_rgb / r_ms, frac);
        *out_is_remnant = 0;
    } else {
        int kind = 0;
        *out_m1 = hj_remnant_mass(m1_zams, &kind);
        *out_r_star = 0.01 * HJ_R_SUN_AU;
        *out_is_remnant = 1;
    }
}

/* Exact discrete-time Ornstein-Uhlenbeck radial diffusion + mass segregation in logit(L) */
static inline double hj_diffuse_lagrange(
    double lag,
    double dt_myr,
    double m_host,
    double m_avg,
    double t_rh,
    double beta_seg,
    double lag_max,
    double normal_draw
) {
    if (dt_myr <= 0.0 || t_rh <= 0.0) {
        return lag;
    }
    double lag_c = lag;
    if (lag_c < 1.0e-5) lag_c = 1.0e-5;
    if (lag_c > 1.0 - 1.0e-5) lag_c = 1.0 - 1.0e-5;

    double z = log(lag_c / (1.0 - lag_c));
    double z_eq = (beta_seg > 0.0 && m_host > 0.0 && m_avg > 0.0)
        ? (-beta_seg * log(m_host / m_avg))
        : 0.0;
    double phi = exp(-dt_myr / t_rh);
    double z_new = z_eq + (z - z_eq) * phi
                 + HJ_LOGIT_STD * sqrt(fmax(0.0, 1.0 - phi * phi)) * normal_draw;
    double lag_new = 1.0 / (1.0 + exp(-z_new));
    if (lag_new < 1.0e-5) lag_new = 1.0e-5;
    if (lag_new > lag_max) lag_new = lag_max;
    return lag_new;
}

#endif /* HJ_ENGINE_CLUSTERS_H */
