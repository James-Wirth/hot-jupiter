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
    HJ_CLUSTER_DEHNEN = 2,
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
    double m0;
    double m1;
    double a0;
    double a1;
    double gamma;
    double inv_m_avg_e6;
    double t_age;
    double t_exp;
} HJDehnenParams;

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
    HJDehnenParams dehnen;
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

static inline void hj_dehnen_env(
    const HJDehnenParams* p,
    double lagrange,
    double t,
    double* n_tot,
    double* sigma_v
) {
    double t_pos = t > 0.0 ? t : 0.0;
    double frac = (p->t_age > 0.0) ? (t_pos / p->t_age) : 0.0;
    if (frac > 1.0) frac = 1.0;

    double a_t;
    if (p->a1 == p->a0) {
        a_t = p->a0;
    } else if (p->t_exp > 0.0) {
        a_t = p->a0 + (p->a1 - p->a0) * (1.0 - exp(-t_pos / p->t_exp));
    } else {
        a_t = p->a0 + (p->a1 - p->a0) * frac;
    }
    double M_t = p->m0 + (p->m1 - p->m0) * frac;

    double lag_c = lagrange;
    if (lag_c < 1.0e-15) lag_c = 1.0e-15;
    if (lag_c > 1.0 - 1.0e-15) lag_c = 1.0 - 1.0e-15;
    double u = pow(lag_c, 1.0 / (3.0 - p->gamma));
    if (u < 1.0e-12) u = 1.0e-12;
    if (u > 1.0 - 1.0e-12) u = 1.0 - 1.0e-12;

    double om_u = 1.0 - u;
    double om_u2 = om_u * om_u;
    double om_u4 = om_u2 * om_u2;
    double rho = ((3.0 - p->gamma) * M_t / (4.0 * M_PI * a_t * a_t * a_t))
               * pow(u, -p->gamma) * om_u4;
    *n_tot = rho * p->inv_m_avg_e6;

    double sig2_tilde = 0.0;
    if (u < 0.5) {
        static const double coeffs[5] = {1.0, -4.0, 6.0, -4.0, 1.0};
        double ln_u = log(u);
        double integral = 0.0;
        for (int k = 0; k < 5; k++) {
            double q = (double)(k + 2) - 2.0 * p->gamma;
            double term = (fabs(q) < 1.0e-10) ? (-ln_u) : (-expm1(q * ln_u) / q);
            integral += coeffs[k] * term;
        }
        sig2_tilde = pow(u, p->gamma) * (integral / om_u4);
    } else {
        /* 8-point Gauss-Legendre on [0, 1] for int_0^1 (1 - v*t)^(1 - 2*gamma) * t^4 dt */
        static const double gl_t[8] = {
            0.019855071751231884, 0.10166676129318663,
            0.23723379504183550,  0.40828267875217509,
            0.59171732124782491,  0.76276620495816450,
            0.89833323870681337,  0.98014492824876812
        };
        static const double gl_w[8] = {
            0.050614268145188130, 0.11119051722668723,
            0.15685332293894364,  0.18134189168918099,
            0.18134189168918099,  0.15685332293894364,
            0.11119051722668723,  0.050614268145188130
        };
        double acc = 0.0;
        double exp_g = 1.0 - 2.0 * p->gamma;
        for (int k = 0; k < 8; k++) {
            double tk = gl_t[k];
            double tk2 = tk * tk;
            acc += gl_w[k] * pow(1.0 - om_u * tk, exp_g) * (tk2 * tk2);
        }
        sig2_tilde = pow(u, p->gamma) * om_u * acc;
    }
    if (sig2_tilde < 0.0) sig2_tilde = 0.0;
    *sigma_v = sqrt(HJ_G * M_t / (a_t * HJ_AU_PER_PC) * sig2_tilde);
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
    } else if (c->kind == HJ_CLUSTER_DEHNEN) {
        hj_dehnen_env(&c->dehnen, lagrange, t, n_tot, sigma_v);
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

/* Helper: integral of broken power-law IMF over [lo, hi] (unnormalized) */
static inline double hj_imf_segment_int(
    double lo, double hi, double p, double scale
) {
    if (hi <= lo) return 0.0;
    if (p == 0.0) return scale * log(hi / lo);
    return scale * (pow(hi, p) - pow(lo, p)) / p;
}

/* Sample from broken power-law IMF restricted to [lo, hi] given u in [0, 1]. */
static inline double hj_imf_interval_mass(
    const HJIMFParams* imf,
    double lo,
    double hi,
    double* out_weight,
    double u_draw
) {
    double a = lo > imf->m_min ? lo : imf->m_min;
    double b = hi < imf->m_max ? hi : imf->m_max;
    if (b <= a) {
        if (out_weight) *out_weight = 0.0;
        return a;
    }
    double scale2 = pow(imf->m_br, imf->p1 - imf->p2);
    double a1 = a;
    double b1 = b < imf->m_br ? b : imf->m_br;
    double w1 = hj_imf_segment_int(a1, b1, imf->p1, 1.0);
    double a2 = a > imf->m_br ? a : imf->m_br;
    double b2 = b;
    double w2 = hj_imf_segment_int(a2, b2, imf->p2, scale2);
    double w_tot = w1 + w2;
    if (out_weight) *out_weight = w_tot;
    if (w_tot <= 0.0) return a;

    if (w1 > 0.0 && (w2 <= 0.0 || u_draw * w_tot <= w1)) {
        double v = (w2 <= 0.0) ? u_draw : (u_draw * w_tot / w1);
        if (imf->p1 == 0.0) return a1 * pow(b1 / a1, v);
        double ap = pow(a1, imf->p1);
        return pow(ap + v * (pow(b1, imf->p1) - ap), 1.0 / imf->p1);
    }
    double v = (w1 <= 0.0) ? u_draw : ((u_draw * w_tot - w1) / w2);
    if (imf->p2 == 0.0) return a2 * pow(b2 / a2, v);
    double ap = pow(a2, imf->p2);
    return pow(ap + v * (pow(b2, imf->p2) - ap), 1.0 / imf->p2);
}

/* Multi-mass segregated perturber sampler p(m3 | lagrange, t_myr).
 * Decomposes the cluster into 5 physical species:
 *   0: Low-mass MS  [m_min, min(m_br, m_to)]
 *   1: High-mass MS [m_br, m_to]
 *   2: White dwarfs (m_to, 8 M_sun)
 *   3: Neutron stars [8, 20 M_sun)  (weighted by ns_ret)
 *   4: Black holes   [20, m_max]    (weighted by bh_ret)
 * Each species k has radial distribution N(z_k, sigma_z^2) in logit(L) where
 * z_k = -beta_seg * ln(m_char_k / m_avg), concentrating remnants in the core
 * and low-mass MS stars in the halo. Exact O(1) draw with zero rejection. */
static inline double hj_sample_segregated_m3(
    double u_comp,
    double u_mass,
    double lagrange,
    double t_myr,
    const HJIMFParams* imf,
    double m_avg,
    double beta_seg,
    double ns_ret,
    double bh_ret,
    int* out_kind
) {
    /* Main-sequence turnoff mass at t_myr */
    double m_to = (t_myr > 3.0) ? pow((t_myr - 3.0) / 10000.0, -0.4) : 1.0e9;

    double lo[5], hi[5], ret[5], m_char[5];
    /* 0: Low-mass MS */
    lo[0] = imf->m_min;
    hi[0] = imf->m_br < m_to ? imf->m_br : m_to;
    ret[0] = 1.0;
    m_char[0] = sqrt(imf->m_min * (hi[0] > imf->m_min ? hi[0] : imf->m_min));

    /* 1: High-mass MS */
    lo[1] = imf->m_br;
    hi[1] = m_to < imf->m_max ? m_to : imf->m_max;
    ret[1] = 1.0;
    m_char[1] = sqrt(lo[1] * (hi[1] > lo[1] ? hi[1] : lo[1]));

    /* 2: White dwarfs */
    lo[2] = m_to;
    hi[2] = 8.0;
    ret[2] = 1.0;
    double m_wd_mid = 0.5 * ((lo[2] < 8.0 ? lo[2] : 8.0) + 8.0);
    m_char[2] = 0.109 * m_wd_mid + 0.394;

    /* 3: Neutron stars */
    lo[3] = m_to > 8.0 ? m_to : 8.0;
    hi[3] = 20.0;
    ret[3] = ns_ret;
    m_char[3] = 1.4;

    /* 4: Black holes */
    lo[4] = m_to > 20.0 ? m_to : 20.0;
    hi[4] = imf->m_max;
    ret[4] = bh_ret;
    double bh_mid = 0.5 * (lo[4] + (imf->m_max > lo[4] ? imf->m_max : lo[4]));
    double m_bh_c = 0.35 * bh_mid;
    m_char[4] = m_bh_c > 30.0 ? 30.0 : (m_bh_c > 5.0 ? m_bh_c : 7.0);

    double lag_c = lagrange;
    if (lag_c < 1.0e-5) lag_c = 1.0e-5;
    if (lag_c > 1.0 - 1.0e-5) lag_c = 1.0 - 1.0e-5;
    double z = log(lag_c / (1.0 - lag_c));
    double inv_2sig2 = 1.0 / (2.0 * HJ_LOGIT_STD * HJ_LOGIT_STD);
    double m_ref = m_avg > 0.0 ? m_avg : 0.5;

    double log_w[5];
    double max_log = -1.0e300;
    int valid[5] = {0, 0, 0, 0, 0};

    for (int k = 0; k < 5; k++) {
        double w_imf = 0.0;
        if (ret[k] > 0.0 && hi[k] > lo[k]) {
            hj_imf_interval_mass(imf, lo[k], hi[k], &w_imf, 0.5);
        }
        double f_k = w_imf * ret[k];
        if (f_k > 0.0) {
            double z_k = (beta_seg > 0.0) ? (-beta_seg * log(m_char[k] / m_ref)) : 0.0;
            double dz = z - z_k;
            log_w[k] = log(f_k) - dz * dz * inv_2sig2;
            valid[k] = 1;
            if (log_w[k] > max_log) max_log = log_w[k];
        } else {
            log_w[k] = -1.0e300;
        }
    }

    double w_sum = 0.0;
    double w_norm[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
    for (int k = 0; k < 5; k++) {
        if (valid[k]) {
            w_norm[k] = exp(log_w[k] - max_log);
            w_sum += w_norm[k];
        }
    }
    if (w_sum <= 0.0) {
        if (out_kind) *out_kind = 0;
        return hj_sample_m3(u_mass, imf);
    }

    double target = u_comp * w_sum;
    double acc = 0.0;
    int chosen = 0;
    for (int k = 0; k < 5; k++) {
        if (!valid[k]) continue;
        acc += w_norm[k];
        chosen = k;
        if (target <= acc) break;
    }

    double m_zams = hj_imf_interval_mass(imf, lo[chosen], hi[chosen], NULL, u_mass);
    return hj_evolve_perturber_mass(m_zams, t_myr, out_kind);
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

/* Exact discrete-time Ornstein-Uhlenbeck radial diffusion + mass segregation in logit(L).
 * If allow_escape is non-zero and the diffused Lagrangian coordinate crosses lag_escape,
 * sets *escaped_out = 1 and returns lag_escape. */
static inline double hj_diffuse_lagrange(
    double lag,
    double dt_myr,
    double m_host,
    double m_avg,
    double t_rh,
    double beta_seg,
    double lag_max,
    double normal_draw,
    int allow_escape,
    double lag_escape,
    int* escaped_out
) {
    if (escaped_out) *escaped_out = 0;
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
    if (allow_escape && lag_new >= lag_escape) {
        if (escaped_out) *escaped_out = 1;
        return lag_escape;
    }
    if (lag_new > lag_max) lag_new = lag_max;
    return lag_new;
}

#endif /* HJ_ENGINE_CLUSTERS_H */
