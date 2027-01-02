#ifndef HJ_ENGINE_TIDES_H
#define HJ_ENGINE_TIDES_H

#include <math.h>

#ifndef HJ_G
#define HJ_G (4.0 * M_PI * M_PI)
#endif

#ifndef HJ_R_SUN_AU
#define HJ_R_SUN_AU 0.004650467260962157
#endif

typedef struct {
    /* Core Hut (1981) planetary equilibrium tide parameters */
    double k_p;
    double tau_p;   /* Myr */
    double r_p0;    /* uninflated planet radius [au] */
    double e_floor;
    double eta;     /* tidal disruption factor R_td = eta * r_p * (m1/m2)^(1/3) */

    /* Dynamical / chaotic f-mode tides (Vick, Lai & Anderson 2019; Wu 2018) */
    int chaotic_tides;
    double fmode_omega_tilde;
    double fmode_overlap_q;
    double chaotic_threshold;

    /* Tidal inflation & radius feedback (Rozner et al. 2022) */
    int tidal_inflation;
    double inflation_efficiency;
    double cooling_time_myr;
    double binding_kappa;
    double max_radius_factor;

    /* Stellar tides & post-HJ orbital decay (Goldreich & Soter 1966; Hut 1981) */
    int stellar_tides;
    double stellar_q_prime;
    double stellar_radius_exp;

    /* Coupled host-star spin evolution, magnetic braking & obliquity damping */
    int coupled_stellar_spin;
    double magnetic_braking_alpha; /* yr^2 rad^-2 Myr^-1 */
    double kraft_mass_msun;
    double hot_star_q_prime;
    double stellar_gyration;
} HJTidalParams;

typedef struct {
    double u_min;
    double u_max;
    double du;
    double inv_du;
    double z_max;
    const double* F_vals;
    const double* Fp_vals;
    const double* u_inv_guess;
    int n_pts;
} HJTidalTable;

static inline int hj_tides_has_extended(const HJTidalParams* tp) {
    return tp->chaotic_tides || tp->tidal_inflation
        || tp->stellar_tides || tp->coupled_stellar_spin;
}

static inline double hj_effective_stellar_q_prime(double m1, const HJTidalParams* tp) {
    if (tp->coupled_stellar_spin && m1 >= tp->kraft_mass_msun) {
        return tp->hot_star_q_prime;
    }
    return tp->stellar_q_prime;
}

static inline double hj_effective_mb_alpha(double m1, const HJTidalParams* tp) {
    if (!tp->coupled_stellar_spin || m1 >= tp->kraft_mass_msun) {
        return 0.0;
    }
    return tp->magnetic_braking_alpha;
}

static inline double hj_stellar_radius_au(double m1, double radius_exp) {
    return HJ_R_SUN_AU * pow(m1, radius_exp);
}

static inline double hj_r_td_from_rp(double r_p, double m1, double m2, double eta) {
    return eta * r_p * cbrt(m1 / m2);
}

static inline void hj_eval_F_Fp(
    double u,
    const HJTidalTable* tbl,
    double* out_val,
    double* out_deriv
) {
    double pos = (u - tbl->u_min) * tbl->inv_du;
    int idx = (int)pos;
    if (idx < 0) idx = 0;
    else if (idx >= tbl->n_pts - 1) idx = tbl->n_pts - 2;
    double s = pos - (double)idx;
    double f0 = tbl->F_vals[idx];
    double f1 = tbl->F_vals[idx + 1];
    double m0 = tbl->Fp_vals[idx] * tbl->du;
    double m1 = tbl->Fp_vals[idx + 1] * tbl->du;
    double s2 = s * s;
    double s3 = s2 * s;
    *out_val = (2.0 * s3 - 3.0 * s2 + 1.0) * f0
             + (s3 - 2.0 * s2 + s) * m0
             + (-2.0 * s3 + 3.0 * s2) * f1
             + (s3 - s2) * m1;
    *out_deriv = ((6.0 * s2 - 6.0 * s) * f0
                + (3.0 * s2 - 4.0 * s + 1.0) * m0
                + (-6.0 * s2 + 6.0 * s) * f1
                + (3.0 * s2 - 2.0 * s) * m1) * tbl->inv_du;
}

/* Exact O(1) Hut (1981) equilibrium-tide solver conserving alpha = a(1 - e^2) */
static inline void hj_apply_tidal_exact_eq(
    double* e_io,
    double* a_io,
    double m1,
    double m2,
    double dt_total,
    const HJTidalParams* tp,
    const HJTidalTable* tbl
) {
    double e = *e_io;
    double a = *a_io;
    if (dt_total <= 0.0 || e <= tp->e_floor || e >= 1.0 || tp->k_p <= 0.0 || tp->tau_p <= 0.0) {
        return;
    }

    double ome2 = 1.0 - e * e;
    double alpha = a * ome2;
    double mr = m2 / m1;
    double roa = tp->r_p0 / alpha;
    double roa2 = roa * roa;
    double roa5 = roa2 * roa2 * roa;
    double rate_k = 10.5 * tp->k_p * tp->tau_p
                  * (1.0e12 * HJ_G * (1.0 + mr) * m1 / (alpha * alpha * alpha))
                  / mr * roa5;
    double delta_F = rate_k * dt_total;
    if (delta_F <= 0.0) {
        return;
    }

    double u0 = log(e / sqrt(ome2));
    if (u0 < tbl->u_min) {
        *e_io = tp->e_floor;
        *a_io = alpha / (1.0 - tp->e_floor * tp->e_floor);
        return;
    }
    if (u0 > tbl->u_max) {
        u0 = tbl->u_max;
    }

    double F0, Fp0;
    hj_eval_F_Fp(u0, tbl, &F0, &Fp0);
    if (delta_F <= 1.0e-15 * Fp0) {
        return;
    }

    double target_F = F0 - delta_F;
    double u_floor = log(tp->e_floor / sqrt(1.0 - tp->e_floor * tp->e_floor));
    double F_floor, Fp_unused;
    hj_eval_F_Fp(u_floor, tbl, &F_floor, &Fp_unused);
    if (target_F <= F_floor) {
        *e_io = tp->e_floor;
        *a_io = alpha / (1.0 - tp->e_floor * tp->e_floor);
        return;
    }

    double z = log1p(target_F);
    double pos = z * ((double)(tbl->n_pts - 1) / tbl->z_max);
    int idx = (int)pos;
    if (idx < 0) idx = 0;
    else if (idx >= tbl->n_pts - 1) idx = tbl->n_pts - 2;
    double frac = pos - (double)idx;
    double u = tbl->u_inv_guess[idx]
             + frac * (tbl->u_inv_guess[idx + 1] - tbl->u_inv_guess[idx]);

    for (int it = 0; it < 4; it++) {
        double Fu, Fpu;
        hj_eval_F_Fp(u, tbl, &Fu, &Fpu);
        double step = (Fu - target_F) / Fpu;
        u -= step;
        if (fabs(step) <= 1.0e-14) {
            break;
        }
    }

    *e_io = 1.0 / sqrt(1.0 + exp(-2.0 * u));
    *a_io = alpha * (1.0 + exp(2.0 * u));
}

/* -------------------------------------------------------------------------
 * Extended coupled tidal ODE:
 *   state y = (u, ln_a, r_p, omega_star, psi)
 *   where u = ln(e / sqrt(1 - e^2)), ln_a = ln(a), omega_star [rad/yr], psi [rad]
 *   Combines:
 *     1) Hut (1981) planetary equilibrium tides (with live r_p)
 *     2) Dynamical / chaotic f-mode tides (Vick, Lai & Anderson 2019; Wu 2018)
 *     3) Stellar equilibrium tides (Goldreich & Soter 1966; Hut 1981),
 *        optionally coupled to host-star spin omega_star(t), Skumanich magnetic
 *        braking, Kraft-break Q'_*, and tidal obliquity realignment psi(t)
 *     4) Tidal inflation & Kelvin-Helmholtz cooling of r_p (Rozner et al. 2022)
 * ------------------------------------------------------------------------- */

#define HJ_OMEGA_STAR_MIN 1.0e-4 /* rad/yr floor to avoid 1/S_* singularity */

static inline void hj_tidal_extended_rhs(
    double u,
    double ln_a,
    double r_p,
    double omega_star,
    double psi,
    double m1,
    double m2,
    double r_star,
    const HJTidalParams* tp,
    double* du_dt,
    double* dln_a_dt,
    double* drp_dt,
    double* domega_dt,
    double* dpsi_dt
) {
    double a = exp(ln_a);
    double exp_2u = exp(2.0 * u);
    double exp_m2u = exp(-2.0 * u);
    double ome2 = 1.0 / (1.0 + exp_2u);     /* 1 - e^2, no cancellation */
    double e2 = 1.0 / (1.0 + exp_m2u);      /* e^2 */
    double e = sqrt(e2);
    double one_minus_e = ome2 / (1.0 + e);  /* 1 - e, no cancellation */
    double q = a * one_minus_e;

    double r_p_eff = tp->tidal_inflation ? r_p : tp->r_p0;
    double r_p_max = tp->r_p0 * tp->max_radius_factor;
    if (r_p_eff < tp->r_p0) r_p_eff = tp->r_p0;
    else if (r_p_eff > r_p_max) r_p_eff = r_p_max;

    double m12 = m1 + m2;
    double n_yr = sqrt(HJ_G * m12 / (a * a * a));
    double n_myr = 1.0e6 * n_yr;
    double n2_myr = n_myr * n_myr;

    double dln_a_p = 0.0;
    double du_p = 0.0;

    /* 1) Planetary equilibrium tides (Hut 1981) */
    if (tp->k_p > 0.0 && tp->tau_p > 0.0) {
        double e4 = e2 * e2;
        double e6 = e4 * e2;
        double e8 = e4 * e4;
        double e10 = e8 * e2;
        double f_e = (
            1.0
            + (45.0 / 14.0) * e2
            + 8.0 * e4
            + (685.0 / 224.0) * e6
            + (255.0 / 448.0) * e8
            + (25.0 / 1792.0) * e10
        ) / (1.0 + 3.0 * e2 + (3.0 / 8.0) * e4);

        double roa = r_p_eff / a;
        double roa2 = roa * roa;
        double roa5 = roa2 * roa2 * roa;
        double mr = m2 / m1;
        double common = -21.0 * tp->k_p * tp->tau_p * n2_myr / mr * roa5 * f_e;
        double ome2_75 = pow(ome2, 7.5);
        /* du/dt = (1 / (e * (1 - e^2))) * de/dt = 0.5 * common / (1 - e^2)^7.5 */
        du_p += 0.5 * common / ome2_75;
        dln_a_p += common * e2 / ome2_75;
    }

    /* 2) Dynamical / chaotic f-mode tides (Vick, Lai & Anderson 2019; Wu 2018) */
    if (tp->chaotic_tides && q > 0.0) {
        double q_over_rp = q / r_p_eff;
        double eta_pt = pow(q_over_rp, 1.5) * sqrt(m2 / m12);
        double y = 1.41421356237309504880 * tp->fmode_omega_tilde * eta_pt;
        if (y < 100.0) {
            double Q22 = tp->fmode_overlap_q;
            double T2 = (8.0 * M_PI * M_PI / 15.0) * (Q22 * Q22)
                      * (eta_pt * eta_pt) * (y * y * y) * exp(-4.0 * y / 3.0);
            double rp_over_q = r_p_eff / q;
            double rp_over_q3 = rp_over_q * rp_over_q * rp_over_q;
            double rp_over_q6 = rp_over_q3 * rp_over_q3;
            double dE0 = (HJ_G * m1 * m1 / r_p_eff) * rp_over_q6 * T2;
            double E_orb_abs = 0.5 * HJ_G * m1 * m2 / a;
            double frac_E = dE0 / E_orb_abs;
            double omega0_Porb = (2.0 * M_PI) * tp->fmode_omega_tilde
                               * sqrt(m2 / m12) * pow(a / r_p_eff, 1.5);
            double dP_hat = 1.5 * omega0_Porb * frac_E;
            if (dP_hat >= tp->chaotic_threshold) {
                double inv_P_myr = n_myr / (2.0 * M_PI);
                double dln_a_ch = -frac_E * inv_P_myr;
                /* alpha = a(1-e^2) conserved => du/dt = (1 / (2 e^2)) * d(ln a)/dt */
                dln_a_p += dln_a_ch;
                du_p += 0.5 * dln_a_ch / e2;
            }
        }
    }

    /* 3) Stellar equilibrium tides + optional coupled spin/braking/obliquity */
    double dln_a_star = 0.0;
    double du_star = 0.0;
    double dom = 0.0;
    double dpsi = 0.0;
    double q_prime = hj_effective_stellar_q_prime(m1, tp);
    if ((tp->stellar_tides || tp->coupled_stellar_spin) && q_prime > 0.0 && r_star > 0.0) {
        double rsoa = r_star / a;
        double rsoa2 = rsoa * rsoa;
        double rsoa5 = rsoa2 * rsoa2 * rsoa;
        double pref = -4.5 * (1.0 / q_prime) * (m2 / m1) * rsoa5 * n_myr;
        double e4 = e2 * e2;
        double e6 = e4 * e2;
        double e8 = e4 * e4;
        double f1 = 1.0 + 15.5 * e2 + 31.875 * e4 + 11.5625 * e6 + 0.390625 * e8;
        double f3 = 1.0 + 3.75 * e2 + 1.875 * e4 + 0.078125 * e6;
        double ome2_75 = pow(ome2, 7.5);
        if (!tp->coupled_stellar_spin) {
            dln_a_star = pref * f1 / ome2_75;
            du_star = 4.5 * pref * f3 / ome2_75;
        } else {
            double om = omega_star > HJ_OMEGA_STAR_MIN ? omega_star : HJ_OMEGA_STAR_MIN;
            double om_r = om / n_yr;
            double cos_psi = cos(psi);
            double sin_psi = sin(psi);
            double f2 = 1.0 + 7.5 * e2 + 5.625 * e4 + 0.3125 * e6;
            double f4 = 1.0 + 1.5 * e2 + 0.125 * e4;
            double f5 = 1.0 + 3.0 * e2 + 0.375 * e4;
            double ome2_45 = pow(ome2, 4.5);
            double ome2_60 = pow(ome2, 6.0);
            double f2_6 = f2 / ome2_60;
            double f5_45 = f5 / ome2_45;

            dln_a_star = pref * (f1 / ome2_75 - f2_6 * om_r * cos_psi);
            du_star = 4.5 * pref * (f3 / ome2_75 - (11.0 / 18.0) * (f4 / ome2_60) * om_r * cos_psi);

            double I_star = tp->stellar_gyration * m1 * r_star * r_star;
            double L_orb = (m1 * m2 / m12) * sqrt(HJ_G * m12 * a * ome2);
            double K_tide = -0.5 * pref; /* +9/4 / Q' * (m2/m1) * (R_star/a)^5 * n_myr */
            double domega_tide = K_tide * (L_orb / I_star)
                               * (f2_6 * cos_psi - 0.5 * f5_45 * om_r * (1.0 + cos_psi * cos_psi));
            double alpha_mb = hj_effective_mb_alpha(m1, tp);
            double domega_mb = -alpha_mb * om * om * om;
            dom = domega_tide + domega_mb;

            double S_star = I_star * om;
            dpsi = -K_tide * (L_orb / S_star) * sin_psi
                 * (f2_6 - 0.5 * f5_45 * om_r * (cos_psi - S_star / L_orb));
        }
    } else if (tp->coupled_stellar_spin) {
        double om = omega_star > HJ_OMEGA_STAR_MIN ? omega_star : HJ_OMEGA_STAR_MIN;
        double alpha_mb = hj_effective_mb_alpha(m1, tp);
        dom = -alpha_mb * om * om * om;
    }

    *dln_a_dt = dln_a_p + dln_a_star;
    *du_dt = du_p + du_star;
    *domega_dt = dom;
    *dpsi_dt = dpsi;

    /* 4) Planetary tidal inflation & Kelvin-Helmholtz cooling (Rozner et al. 2022) */
    if (tp->tidal_inflation) {
        /* da_p/dt = a * dln_a_p <= 0 */
        double heat = -0.5 * tp->inflation_efficiency * (m1 / (tp->binding_kappa * m2))
                    * (r_p_eff * r_p_eff / a) * dln_a_p;
        double cool = (r_p_eff - tp->r_p0) / tp->cooling_time_myr;
        double drp = heat - cool;
        if (r_p_eff >= r_p_max && drp > 0.0) {
            drp = 0.0;
        }
        *drp_dt = drp;
    } else {
        *drp_dt = 0.0;
    }
}

/* Circular (e = 0) coupled stellar-tide RHS for (ln_a, omega_star, psi). */
static inline void hj_circular_spin_rhs(
    double ln_a,
    double omega_star,
    double psi,
    double m1,
    double m2,
    double r_star,
    const HJTidalParams* tp,
    double* dln_a_dt,
    double* domega_dt,
    double* dpsi_dt
) {
    double om = omega_star > HJ_OMEGA_STAR_MIN ? omega_star : HJ_OMEGA_STAR_MIN;
    double alpha_mb = hj_effective_mb_alpha(m1, tp);
    double domega_mb = -alpha_mb * om * om * om;
    double q_prime = hj_effective_stellar_q_prime(m1, tp);
    if (q_prime <= 0.0 || r_star <= 0.0) {
        *dln_a_dt = 0.0;
        *domega_dt = domega_mb;
        *dpsi_dt = 0.0;
        return;
    }
    double a = exp(ln_a);
    double m12 = m1 + m2;
    double n_yr = sqrt(HJ_G * m12 / (a * a * a));
    double n_myr = 1.0e6 * n_yr;
    double rsoa = r_star / a;
    double rsoa2 = rsoa * rsoa;
    double rsoa5 = rsoa2 * rsoa2 * rsoa;
    double pref = -4.5 * (1.0 / q_prime) * (m2 / m1) * rsoa5 * n_myr;
    double om_r = om / n_yr;
    double cos_psi = cos(psi);
    double sin_psi = sin(psi);

    *dln_a_dt = pref * (1.0 - om_r * cos_psi);
    double I_star = tp->stellar_gyration * m1 * r_star * r_star;
    double L_orb = (m1 * m2 / m12) * sqrt(HJ_G * m12 * a);
    double K_tide = -0.5 * pref;
    double S_star = I_star * om;
    *domega_dt = K_tide * (L_orb / I_star)
               * (cos_psi - 0.5 * om_r * (1.0 + cos_psi * cos_psi))
               + domega_mb;
    *dpsi_dt = -K_tide * (L_orb / S_star) * sin_psi
             * (1.0 - 0.5 * om_r * (cos_psi - S_star / L_orb));
}

/* Adaptive DP54 integrator for circularized coupled stellar-tide + spin + obliquity ODE. */
static inline double hj_apply_circular_coupled_spin(
    double* a_io,
    double* r_p_io,
    double* omega_io,
    double* psi_io,
    double m1,
    double m2,
    double r_star,
    double dt_total,
    const HJTidalParams* tp,
    int* hit_td_out
) {
    if (hit_td_out) *hit_td_out = 0;
    if (dt_total <= 0.0) return 0.0;

    double a = *a_io;
    double r_p0_init = *r_p_io;
    double om = *omega_io > HJ_OMEGA_STAR_MIN ? *omega_io : HJ_OMEGA_STAR_MIN;
    double psi = *psi_io;
    if (psi < 0.0) psi = 0.0;
    else if (psi > M_PI) psi = M_PI;

    if (a <= hj_r_td_from_rp(r_p0_init, m1, m2, tp->eta)) {
        if (hit_td_out) *hit_td_out = 1;
        return 0.0;
    }

    double ln_a = log(a);
    const double rtol = 1.0e-8;
    const double atol = 1.0e-11;
    const int max_substeps = 20000;

    const double a21 = 1.0 / 5.0;
    const double a31 = 3.0 / 40.0, a32 = 9.0 / 40.0;
    const double a41 = 44.0 / 45.0, a42 = -56.0 / 15.0, a43 = 32.0 / 9.0;
    const double a51 = 19372.0 / 6561.0, a52 = -25360.0 / 2187.0,
                 a53 = 64448.0 / 6561.0, a54 = -212.0 / 729.0;
    const double a61 = 9017.0 / 3168.0, a62 = -355.0 / 33.0,
                 a63 = 46732.0 / 5247.0, a64 = 49.0 / 176.0, a65 = -5103.0 / 18656.0;
    const double b1 = 35.0 / 384.0, b3 = 500.0 / 1113.0, b4 = 125.0 / 192.0,
                 b5 = -2187.0 / 6784.0, b6 = 11.0 / 84.0;
    const double e1 = 71.0 / 57600.0, e3 = -71.0 / 16695.0, e4 = 71.0 / 1920.0,
                 e5 = -17253.0 / 339200.0, e6 = 22.0 / 525.0, e7 = -1.0 / 40.0;

    double k1_a, k1_o, k1_p;
    hj_circular_spin_rhs(ln_a, om, psi, m1, m2, r_star, tp, &k1_a, &k1_o, &k1_p);

    double t_elapsed = 0.0;
    double h = dt_total;
    double rate0 = fmax(fabs(k1_a), fmax(fabs(k1_o) / fmax(om, 1.0), fabs(k1_p)));
    if (rate0 * h > 0.1) {
        h = 0.1 / rate0;
    }

    for (int step = 0; step < max_substeps && t_elapsed < dt_total; step++) {
        double dt_rem = dt_total - t_elapsed;
        if (h > dt_rem) h = dt_rem;
        if (h <= 1.0e-15 * dt_total) break;

        double k2_a, k2_o, k2_p;
        hj_circular_spin_rhs(
            ln_a + h * a21 * k1_a, om + h * a21 * k1_o, psi + h * a21 * k1_p,
            m1, m2, r_star, tp, &k2_a, &k2_o, &k2_p
        );
        double k3_a, k3_o, k3_p;
        hj_circular_spin_rhs(
            ln_a + h * (a31 * k1_a + a32 * k2_a),
            om + h * (a31 * k1_o + a32 * k2_o),
            psi + h * (a31 * k1_p + a32 * k2_p),
            m1, m2, r_star, tp, &k3_a, &k3_o, &k3_p
        );
        double k4_a, k4_o, k4_p;
        hj_circular_spin_rhs(
            ln_a + h * (a41 * k1_a + a42 * k2_a + a43 * k3_a),
            om + h * (a41 * k1_o + a42 * k2_o + a43 * k3_o),
            psi + h * (a41 * k1_p + a42 * k2_p + a43 * k3_p),
            m1, m2, r_star, tp, &k4_a, &k4_o, &k4_p
        );
        double k5_a, k5_o, k5_p;
        hj_circular_spin_rhs(
            ln_a + h * (a51 * k1_a + a52 * k2_a + a53 * k3_a + a54 * k4_a),
            om + h * (a51 * k1_o + a52 * k2_o + a53 * k3_o + a54 * k4_o),
            psi + h * (a51 * k1_p + a52 * k2_p + a53 * k3_p + a54 * k4_p),
            m1, m2, r_star, tp, &k5_a, &k5_o, &k5_p
        );
        double k6_a, k6_o, k6_p;
        hj_circular_spin_rhs(
            ln_a + h * (a61 * k1_a + a62 * k2_a + a63 * k3_a + a64 * k4_a + a65 * k5_a),
            om + h * (a61 * k1_o + a62 * k2_o + a63 * k3_o + a64 * k4_o + a65 * k5_o),
            psi + h * (a61 * k1_p + a62 * k2_p + a63 * k3_p + a64 * k4_p + a65 * k5_p),
            m1, m2, r_star, tp, &k6_a, &k6_o, &k6_p
        );

        double ln_a_new = ln_a + h * (b1 * k1_a + b3 * k3_a + b4 * k4_a + b5 * k5_a + b6 * k6_a);
        double om_new = om + h * (b1 * k1_o + b3 * k3_o + b4 * k4_o + b5 * k5_o + b6 * k6_o);
        double psi_new = psi + h * (b1 * k1_p + b3 * k3_p + b4 * k4_p + b5 * k5_p + b6 * k6_p);

        if (!isfinite(ln_a_new) || !isfinite(om_new) || !isfinite(psi_new) || ln_a_new < -25.0) {
            h *= 0.25;
            continue;
        }
        if (om_new < HJ_OMEGA_STAR_MIN) om_new = HJ_OMEGA_STAR_MIN;
        if (psi_new < 0.0) psi_new = 0.0;
        else if (psi_new > M_PI) psi_new = M_PI;

        double k7_a, k7_o, k7_p;
        hj_circular_spin_rhs(ln_a_new, om_new, psi_new, m1, m2, r_star, tp, &k7_a, &k7_o, &k7_p);

        double err_a = h * (e1 * k1_a + e3 * k3_a + e4 * k4_a + e5 * k5_a + e6 * k6_a + e7 * k7_a);
        double err_o = h * (e1 * k1_o + e3 * k3_o + e4 * k4_o + e5 * k5_o + e6 * k6_o + e7 * k7_o);
        double err_p = h * (e1 * k1_p + e3 * k3_p + e4 * k4_p + e5 * k5_p + e6 * k6_p + e7 * k7_p);

        double sc_a = atol + rtol * fmax(fabs(ln_a), fabs(ln_a_new));
        double sc_o = atol + rtol * fmax(fabs(om), fabs(om_new));
        double sc_p = atol + rtol * fmax(fabs(psi), fabs(psi_new));
        double err_norm = fmax(fabs(err_a) / sc_a, fmax(fabs(err_o) / sc_o, fabs(err_p) / sc_p));

        if (err_norm <= 1.0) {
            t_elapsed += h;
            ln_a = ln_a_new;
            om = om_new;
            psi = psi_new;
            k1_a = k7_a;
            k1_o = k7_o;
            k1_p = k7_p;

            double r_p_cur = (tp->tidal_inflation && r_p0_init > tp->r_p0)
                ? (tp->r_p0 + (r_p0_init - tp->r_p0) * exp(-t_elapsed / tp->cooling_time_myr))
                : r_p0_init;
            double a_cur = exp(ln_a);
            if (a_cur <= hj_r_td_from_rp(r_p_cur, m1, m2, tp->eta)) {
                *a_io = a_cur;
                *r_p_io = r_p_cur;
                *omega_io = om;
                *psi_io = psi;
                if (hit_td_out) *hit_td_out = 1;
                return t_elapsed;
            }

            double fac = (err_norm == 0.0) ? 5.0 : 0.9 * pow(err_norm, -0.2);
            if (fac > 5.0) fac = 5.0;
            else if (fac < 0.2) fac = 0.2;
            h *= fac;
        } else {
            double fac = 0.9 * pow(err_norm, -0.25);
            if (fac < 0.1) fac = 0.1;
            else if (fac > 0.5) fac = 0.5;
            h *= fac;
        }
    }

    *a_io = exp(ln_a);
    if (tp->tidal_inflation && r_p0_init > tp->r_p0) {
        *r_p_io = tp->r_p0 + (r_p0_init - tp->r_p0) * exp(-t_elapsed / tp->cooling_time_myr);
    }
    *omega_io = om;
    *psi_io = psi;
    return t_elapsed;
}

/* Exact O(1) circularized stellar-tide inspiral + exponential radius cooling
 * (dispatches to circular DP54 when coupled_stellar_spin is enabled).
 * Returns the elapsed time used (<= dt_rem; < dt_rem if tidal disruption occurs). */
static inline double hj_apply_circular_stellar_tides(
    double* a_io,
    double* r_p_io,
    double* omega_io,
    double* psi_io,
    double m1,
    double m2,
    double r_star,
    double dt_rem,
    const HJTidalParams* tp,
    int* hit_td_out
) {
    if (tp->coupled_stellar_spin) {
        return hj_apply_circular_coupled_spin(
            a_io, r_p_io, omega_io, psi_io, m1, m2, r_star, dt_rem, tp, hit_td_out
        );
    }

    double a = *a_io;
    double r_p = *r_p_io;
    if (dt_rem <= 0.0) {
        return 0.0;
    }

    /* Cool planet radius if inflated (circular planetary tides have zero heating) */
    if (tp->tidal_inflation && r_p > tp->r_p0) {
        r_p = tp->r_p0 + (r_p - tp->r_p0) * exp(-dt_rem / tp->cooling_time_myr);
    }

    if (!tp->stellar_tides || tp->stellar_q_prime <= 0.0) {
        *r_p_io = r_p;
        return dt_rem;
    }

    double r_star5 = r_star * r_star * r_star * r_star * r_star;
    double C_star = 4.5 * (1.0 / tp->stellar_q_prime) * (m2 / m1)
                  * r_star5 * sqrt(HJ_G * (m1 + m2)) * 1.0e6;
    if (C_star <= 0.0) {
        *r_p_io = r_p;
        return dt_rem;
    }

    double r_td = hj_r_td_from_rp(r_p, m1, m2, tp->eta);
    if (a <= r_td) {
        *r_p_io = r_p;
        if (hit_td_out) *hit_td_out = 1;
        return 0.0;
    }

    double a_65 = pow(a, 6.5);
    double r_td_65 = pow(r_td, 6.5);
    double delta = 6.5 * C_star * dt_rem;
    if (a_65 - delta <= r_td_65) {
        double dt_td = (a_65 - r_td_65) / (6.5 * C_star);
        if (dt_td < 0.0) dt_td = 0.0;
        if (dt_td > dt_rem) dt_td = dt_rem;
        if (tp->tidal_inflation && *r_p_io > tp->r_p0) {
            r_p = tp->r_p0 + (*r_p_io - tp->r_p0) * exp(-dt_td / tp->cooling_time_myr);
        }
        *a_io = hj_r_td_from_rp(r_p, m1, m2, tp->eta) * (1.0 - 1.0e-9);
        *r_p_io = r_p;
        if (hit_td_out) *hit_td_out = 1;
        return dt_td;
    }

    *a_io = pow(a_65 - delta, 2.0 / 13.0);
    *r_p_io = r_p;
    return dt_rem;
}

/* Adaptive Dormand-Prince 5(4) integrator for coupled extended tidal ODEs.
 * Returns elapsed time used (<= dt_total; < dt_total if TD occurs mid-step). */
static inline double hj_apply_tidal_extended(
    double* e_io,
    double* a_io,
    double* r_p_io,
    double* omega_io,
    double* psi_io,
    double m1,
    double m2,
    double dt_total,
    const HJTidalParams* tp,
    int* hit_td_out
) {
    if (hit_td_out) *hit_td_out = 0;
    double e = *e_io;
    double a = *a_io;
    double r_p = tp->tidal_inflation ? *r_p_io : tp->r_p0;
    double om = (tp->coupled_stellar_spin && omega_io) ? *omega_io : 0.0;
    double psi = (tp->coupled_stellar_spin && psi_io) ? *psi_io : 0.0;
    if (tp->coupled_stellar_spin) {
        if (om < HJ_OMEGA_STAR_MIN) om = HJ_OMEGA_STAR_MIN;
        if (psi < 0.0) psi = 0.0;
        else if (psi > M_PI) psi = M_PI;
    }

    if (dt_total <= 0.0 || e >= 1.0 || a <= 0.0) {
        return 0.0;
    }

    double r_star = (tp->stellar_tides || tp->coupled_stellar_spin)
        ? hj_stellar_radius_au(m1, tp->stellar_radius_exp)
        : 0.0;
    double r_p_max = tp->r_p0 * tp->max_radius_factor;

    /* Already tidally disrupted? */
    if (a * (1.0 - e) < hj_r_td_from_rp(r_p, m1, m2, tp->eta)) {
        if (hit_td_out) *hit_td_out = 1;
        return 0.0;
    }

    /* Already circularized: use circular stellar-tide / coupled-spin solver */
    if (e <= tp->e_floor) {
        double dt_c = hj_apply_circular_stellar_tides(
            a_io, r_p_io, &om, &psi, m1, m2, r_star, dt_total, tp, hit_td_out
        );
        if (tp->coupled_stellar_spin) {
            if (omega_io) *omega_io = om;
            if (psi_io) *psi_io = psi;
        }
        return dt_c;
    }

    double u = log(e / sqrt(1.0 - e * e));
    double u_floor = log(tp->e_floor / sqrt(1.0 - tp->e_floor * tp->e_floor));
    double ln_a = log(a);

    const double rtol = 1.0e-8;
    const double atol = 1.0e-11;
    const int max_substeps = 20000;

    double t_elapsed = 0.0;
    double h = dt_total;

    /* Dormand-Prince 5(4) Butcher tableau coefficients */
    const double a21 = 1.0 / 5.0;
    const double a31 = 3.0 / 40.0, a32 = 9.0 / 40.0;
    const double a41 = 44.0 / 45.0, a42 = -56.0 / 15.0, a43 = 32.0 / 9.0;
    const double a51 = 19372.0 / 6561.0, a52 = -25360.0 / 2187.0,
                 a53 = 64448.0 / 6561.0, a54 = -212.0 / 729.0;
    const double a61 = 9017.0 / 3168.0, a62 = -355.0 / 33.0,
                 a63 = 46732.0 / 5247.0, a64 = 49.0 / 176.0, a65 = -5103.0 / 18656.0;
    const double b1 = 35.0 / 384.0, b3 = 500.0 / 1113.0, b4 = 125.0 / 192.0,
                 b5 = -2187.0 / 6784.0, b6 = 11.0 / 84.0;
    const double e1 = 71.0 / 57600.0, e3 = -71.0 / 16695.0, e4 = 71.0 / 1920.0,
                 e5 = -17253.0 / 339200.0, e6 = 22.0 / 525.0, e7 = -1.0 / 40.0;

    double k1_u, k1_a, k1_r, k1_o, k1_p;
    hj_tidal_extended_rhs(
        u, ln_a, r_p, om, psi, m1, m2, r_star, tp,
        &k1_u, &k1_a, &k1_r, &k1_o, &k1_p
    );

    /* Initial step-size safeguard if derivatives are large */
    double rate0 = fmax(fabs(k1_u), fabs(k1_a));
    if (tp->tidal_inflation && r_p > 0.0) {
        rate0 = fmax(rate0, fabs(k1_r) / r_p);
    }
    if (tp->coupled_stellar_spin) {
        rate0 = fmax(rate0, fmax(fabs(k1_o) / fmax(om, 1.0), fabs(k1_p)));
    }
    if (rate0 * h > 0.1) {
        h = 0.1 / rate0;
    }

    for (int step = 0; step < max_substeps && t_elapsed < dt_total; step++) {
        double dt_rem = dt_total - t_elapsed;
        if (h > dt_rem) h = dt_rem;
        if (h <= 1.0e-15 * dt_total) {
            break;
        }

        double k2_u, k2_a, k2_r, k2_o, k2_p;
        hj_tidal_extended_rhs(
            u + h * a21 * k1_u,
            ln_a + h * a21 * k1_a,
            r_p + h * a21 * k1_r,
            om + h * a21 * k1_o,
            psi + h * a21 * k1_p,
            m1, m2, r_star, tp, &k2_u, &k2_a, &k2_r, &k2_o, &k2_p
        );

        double k3_u, k3_a, k3_r, k3_o, k3_p;
        hj_tidal_extended_rhs(
            u + h * (a31 * k1_u + a32 * k2_u),
            ln_a + h * (a31 * k1_a + a32 * k2_a),
            r_p + h * (a31 * k1_r + a32 * k2_r),
            om + h * (a31 * k1_o + a32 * k2_o),
            psi + h * (a31 * k1_p + a32 * k2_p),
            m1, m2, r_star, tp, &k3_u, &k3_a, &k3_r, &k3_o, &k3_p
        );

        double k4_u, k4_a, k4_r, k4_o, k4_p;
        hj_tidal_extended_rhs(
            u + h * (a41 * k1_u + a42 * k2_u + a43 * k3_u),
            ln_a + h * (a41 * k1_a + a42 * k2_a + a43 * k3_a),
            r_p + h * (a41 * k1_r + a42 * k2_r + a43 * k3_r),
            om + h * (a41 * k1_o + a42 * k2_o + a43 * k3_o),
            psi + h * (a41 * k1_p + a42 * k2_p + a43 * k3_p),
            m1, m2, r_star, tp, &k4_u, &k4_a, &k4_r, &k4_o, &k4_p
        );

        double k5_u, k5_a, k5_r, k5_o, k5_p;
        hj_tidal_extended_rhs(
            u + h * (a51 * k1_u + a52 * k2_u + a53 * k3_u + a54 * k4_u),
            ln_a + h * (a51 * k1_a + a52 * k2_a + a53 * k3_a + a54 * k4_a),
            r_p + h * (a51 * k1_r + a52 * k2_r + a53 * k3_r + a54 * k4_r),
            om + h * (a51 * k1_o + a52 * k2_o + a53 * k3_o + a54 * k4_o),
            psi + h * (a51 * k1_p + a52 * k2_p + a53 * k3_p + a54 * k4_p),
            m1, m2, r_star, tp, &k5_u, &k5_a, &k5_r, &k5_o, &k5_p
        );

        double k6_u, k6_a, k6_r, k6_o, k6_p;
        hj_tidal_extended_rhs(
            u + h * (a61 * k1_u + a62 * k2_u + a63 * k3_u + a64 * k4_u + a65 * k5_u),
            ln_a + h * (a61 * k1_a + a62 * k2_a + a63 * k3_a + a64 * k4_a + a65 * k5_a),
            r_p + h * (a61 * k1_r + a62 * k2_r + a63 * k3_r + a64 * k4_r + a65 * k5_r),
            om + h * (a61 * k1_o + a62 * k2_o + a63 * k3_o + a64 * k4_o + a65 * k5_o),
            psi + h * (a61 * k1_p + a62 * k2_p + a63 * k3_p + a64 * k4_p + a65 * k5_p),
            m1, m2, r_star, tp, &k6_u, &k6_a, &k6_r, &k6_o, &k6_p
        );

        double u_new = u + h * (b1 * k1_u + b3 * k3_u + b4 * k4_u + b5 * k5_u + b6 * k6_u);
        double ln_a_new = ln_a + h * (b1 * k1_a + b3 * k3_a + b4 * k4_a + b5 * k5_a + b6 * k6_a);
        double r_p_new = r_p + h * (b1 * k1_r + b3 * k3_r + b4 * k4_r + b5 * k5_r + b6 * k6_r);
        double om_new = om + h * (b1 * k1_o + b3 * k3_o + b4 * k4_o + b5 * k5_o + b6 * k6_o);
        double psi_new = psi + h * (b1 * k1_p + b3 * k3_p + b4 * k4_p + b5 * k5_p + b6 * k6_p);

        if (!isfinite(u_new) || !isfinite(ln_a_new) || !isfinite(r_p_new)
            || !isfinite(om_new) || !isfinite(psi_new) || ln_a_new < -25.0) {
            h *= 0.25;
            continue;
        }
        if (tp->tidal_inflation) {
            if (r_p_new < tp->r_p0) r_p_new = tp->r_p0;
            else if (r_p_new > r_p_max) r_p_new = r_p_max;
        } else {
            r_p_new = tp->r_p0;
        }
        if (tp->coupled_stellar_spin) {
            if (om_new < HJ_OMEGA_STAR_MIN) om_new = HJ_OMEGA_STAR_MIN;
            if (psi_new < 0.0) psi_new = 0.0;
            else if (psi_new > M_PI) psi_new = M_PI;
        }

        double k7_u, k7_a, k7_r, k7_o, k7_p;
        hj_tidal_extended_rhs(
            u_new, ln_a_new, r_p_new, om_new, psi_new, m1, m2, r_star, tp,
            &k7_u, &k7_a, &k7_r, &k7_o, &k7_p
        );

        double err_u = h * (e1 * k1_u + e3 * k3_u + e4 * k4_u + e5 * k5_u + e6 * k6_u + e7 * k7_u);
        double err_a = h * (e1 * k1_a + e3 * k3_a + e4 * k4_a + e5 * k5_a + e6 * k6_a + e7 * k7_a);
        double err_r = tp->tidal_inflation
            ? h * (e1 * k1_r + e3 * k3_r + e4 * k4_r + e5 * k5_r + e6 * k6_r + e7 * k7_r)
            : 0.0;
        double err_o = tp->coupled_stellar_spin
            ? h * (e1 * k1_o + e3 * k3_o + e4 * k4_o + e5 * k5_o + e6 * k6_o + e7 * k7_o)
            : 0.0;
        double err_p = tp->coupled_stellar_spin
            ? h * (e1 * k1_p + e3 * k3_p + e4 * k4_p + e5 * k5_p + e6 * k6_p + e7 * k7_p)
            : 0.0;

        double sc_u = atol + rtol * fmax(fabs(u), fabs(u_new));
        double sc_a = atol + rtol * fmax(fabs(ln_a), fabs(ln_a_new));
        double sc_r = atol * tp->r_p0 + rtol * fmax(r_p, r_p_new);
        double err_norm = fmax(fabs(err_u) / sc_u, fabs(err_a) / sc_a);
        if (tp->tidal_inflation) {
            err_norm = fmax(err_norm, fabs(err_r) / sc_r);
        }
        if (tp->coupled_stellar_spin) {
            double sc_o = atol + rtol * fmax(fabs(om), fabs(om_new));
            double sc_p = atol + rtol * fmax(fabs(psi), fabs(psi_new));
            err_norm = fmax(err_norm, fmax(fabs(err_o) / sc_o, fabs(err_p) / sc_p));
        }

        if (err_norm <= 1.0) {
            /* Step accepted */
            t_elapsed += h;
            u = u_new;
            ln_a = ln_a_new;
            r_p = r_p_new;
            om = om_new;
            psi = psi_new;
            k1_u = k7_u;
            k1_a = k7_a;
            k1_r = k7_r;
            k1_o = k7_o;
            k1_p = k7_p;

            /* Check tidal disruption with live r_p */
            double a_cur = exp(ln_a);
            double e_cur = 1.0 / sqrt(1.0 + exp(-2.0 * u));
            double ome2_cur = 1.0 / (1.0 + exp(2.0 * u));
            double q_cur = a_cur * (ome2_cur / (1.0 + e_cur));
            if (q_cur < hj_r_td_from_rp(r_p, m1, m2, tp->eta)) {
                *e_io = e_cur;
                *a_io = a_cur;
                *r_p_io = r_p;
                if (tp->coupled_stellar_spin) {
                    if (omega_io) *omega_io = om;
                    if (psi_io) *psi_io = psi;
                }
                if (hit_td_out) *hit_td_out = 1;
                return t_elapsed;
            }

            /* Check circularization floor */
            if (u <= u_floor) {
                *e_io = tp->e_floor;
                *a_io = a_cur;
                *r_p_io = r_p;
                if (t_elapsed < dt_total
                    && (tp->stellar_tides || tp->coupled_stellar_spin || tp->tidal_inflation)) {
                    t_elapsed += hj_apply_circular_stellar_tides(
                        a_io, r_p_io, &om, &psi, m1, m2, r_star,
                        dt_total - t_elapsed, tp, hit_td_out
                    );
                }
                if (tp->coupled_stellar_spin) {
                    if (omega_io) *omega_io = om;
                    if (psi_io) *psi_io = psi;
                }
                return t_elapsed;
            }

            double fac = (err_norm == 0.0) ? 5.0 : 0.9 * pow(err_norm, -0.2);
            if (fac > 5.0) fac = 5.0;
            else if (fac < 0.2) fac = 0.2;
            h *= fac;
        } else {
            double fac = 0.9 * pow(err_norm, -0.25);
            if (fac < 0.1) fac = 0.1;
            else if (fac > 0.5) fac = 0.5;
            h *= fac;
        }
    }

    *e_io = 1.0 / sqrt(1.0 + exp(-2.0 * u));
    *a_io = exp(ln_a);
    *r_p_io = r_p;
    if (tp->coupled_stellar_spin) {
        if (omega_io) *omega_io = om;
        if (psi_io) *psi_io = psi;
    }
    return t_elapsed;
}

/* Unified entry point: uses exact O(1) solver for pure equilibrium tides,
 * or coupled Dormand-Prince 5(4) solver when extended tidal physics is enabled. */
static inline double hj_apply_tidal(
    double* e_io,
    double* a_io,
    double* r_p_io,
    double* omega_io,
    double* psi_io,
    double m1,
    double m2,
    double dt_total,
    const HJTidalParams* tp,
    const HJTidalTable* tbl,
    int* hit_td_out
) {
    if (hit_td_out) *hit_td_out = 0;
    if (!hj_tides_has_extended(tp)) {
        hj_apply_tidal_exact_eq(e_io, a_io, m1, m2, dt_total, tp, tbl);
        return dt_total;
    }
    return hj_apply_tidal_extended(
        e_io, a_io, r_p_io, omega_io, psi_io, m1, m2, dt_total, tp, hit_td_out
    );
}

/* Early protoplanetary gas-disk eccentricity damping & Type II migration (t < t_disk) */
static inline void hj_apply_gas_disk(
    double* e_io,
    double* a_io,
    double t0,
    double t1,
    double t_disk,
    double tau_e_myr,
    double tau_a_myr,
    double a_inner_au
) {
    if (t0 >= t_disk || t1 <= t0 || *e_io >= 1.0 || *a_io <= 0.0) {
        return;
    }
    double t_end = t1 < t_disk ? t1 : t_disk;
    double dt_disk = t_end - t0;
    if (dt_disk <= 0.0) {
        return;
    }
    if (tau_e_myr > 0.0 && *e_io > 0.0) {
        *e_io *= exp(-dt_disk / tau_e_myr);
    }
    if (tau_a_myr > 0.0 && *a_io > a_inner_au) {
        double a_new = (*a_io) * exp(-dt_disk / tau_a_myr);
        *a_io = a_new < a_inner_au ? a_inner_au : a_new;
    }
}

/* Energy-limited XUV photoevaporation (Ribas et al. 2005; Owen & Wu 2013) +
 * partial Roche-lobe overflow for grazing orbits (R_td <= q < rlof_factor * R_td).
 * Exact closed-form update over [t0, t1] with rocky-core mass floor m_core. */
#define HJ_XUV_COEFF 1.7120e-3 /* (1e-3 L_sun * au * Myr) / (4 G M_sun^2) */

static inline void hj_apply_planetary_mass_loss(
    double* m2_io,
    double* r_p_io,
    double r_p0,
    double m2_init,
    double m1,
    double a,
    double e,
    double eta,
    double t0,
    double t1,
    double xuv_eff,
    double t_sat_myr,
    double rlof_factor,
    double tau_rlof_myr,
    double m_core
) {
    double m2 = *m2_io;
    if (t1 <= t0 || m2 <= m_core || a <= 0.0 || e >= 1.0 || m1 <= 0.0) {
        return;
    }
    double r_p = *r_p_io;

    /* 1) Energy-limited XUV photoevaporation with exact analytical fluence */
    if (xuv_eff > 0.0 && t_sat_myr > 0.0) {
        double dt_sat = (t0 < t_sat_myr)
            ? ((t1 < t_sat_myr ? t1 : t_sat_myr) - t0)
            : 0.0;
        double t_a = t0 > t_sat_myr ? t0 : t_sat_myr;
        double dt_dec = (t1 > t_a)
            ? (t_sat_myr / 0.23) * (pow(t_a / t_sat_myr, -0.23) - pow(t1 / t_sat_myr, -0.23))
            : 0.0;
        double dt_eff = dt_sat + dt_dec;
        if (dt_eff > 0.0) {
            double m1_c = m1 < 0.1 ? 0.1 : (m1 > 3.0 ? 3.0 : m1);
            double l_ratio = pow(m1_c, 3.5);
            double ome2 = 1.0 - e * e;
            if (ome2 < 1.0e-8) ome2 = 1.0e-8;
            double rp3 = r_p * r_p * r_p;
            double A_xuv = HJ_XUV_COEFF * xuv_eff * l_ratio * rp3 / (a * a * sqrt(ome2));
            double m2_sq = m2 * m2 - 2.0 * A_xuv * dt_eff;
            m2 = (m2_sq > m_core * m_core) ? sqrt(m2_sq) : m_core;
        }
    }

    /* 2) Partial Roche-lobe overflow for grazing orbits (R_td <= q < rlof_factor * R_td) */
    if (rlof_factor > 1.0 && tau_rlof_myr > 0.0 && m2 > m_core) {
        double r_td = hj_r_td_from_rp(r_p, m1, m2, eta);
        double q = a * (1.0 - e);
        if (q >= r_td && q < rlof_factor * r_td) {
            double x = (rlof_factor - q / r_td) / (rlof_factor - 1.0);
            double rate_rlof = (x * x) / tau_rlof_myr;
            m2 = m_core + (m2 - m_core) * exp(-rate_rlof * (t1 - t0));
        }
    }

    /* 3) Envelope-stripping radius contraction below giant-planet plateau (0.3 M_J) */
    if (m2 < m2_init && m2 < 3.0e-4) {
        double denom = 3.0e-4 - m_core;
        double frac = denom > 0.0 ? (m2 - m_core) / denom : 0.0;
        if (frac < 0.0) frac = 0.0;
        else if (frac > 1.0) frac = 1.0;
        double r_target = r_p0 * (0.25 + 0.75 * cbrt(frac));
        if (r_target < r_p) {
            *r_p_io = r_target;
        }
    }

    *m2_io = m2;
}

#endif /* HJ_ENGINE_TIDES_H */
