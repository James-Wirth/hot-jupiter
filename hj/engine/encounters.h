#ifndef HJ_ENGINE_ENCOUNTERS_H
#define HJ_ENGINE_ENCOUNTERS_H

#include <math.h>
#include "rebound.h"

#ifndef HJ_G
#define HJ_G (4.0 * M_PI * M_PI)
#endif
#ifndef HJ_TWO_PI
#define HJ_TWO_PI (2.0 * M_PI)
#endif
#define HJ_EPS15 1.0e-15
/* Speed of light in au / yr (IAU 2012 au, Julian year 365.25 d) */
#define HJ_C_AU_YR 63241.07708426628
#define HJ_C2_AU2_YR2 (HJ_C_AU_YR * HJ_C_AU_YR)

static inline double hj_wrap_angle(double x) {
    x = fmod(x + M_PI, HJ_TWO_PI);
    if (x <= 0.0) {
        x += HJ_TWO_PI;
    }
    return x - M_PI;
}

static inline double hj_solve_kepler(double mean_anom, double e) {
    if (mean_anom < -M_PI || mean_anom > M_PI) {
        mean_anom = hj_wrap_angle(mean_anom);
    }
    if (mean_anom == 0.0 || e == 0.0) {
        return mean_anom;
    }
    double sign = mean_anom > 0.0 ? 1.0 : -1.0;
    double target = fabs(mean_anom);
    double lower = 0.0;
    double upper = M_PI;
    double ecc_anom = target + 0.85 * e;
    if (ecc_anom > upper) {
        ecc_anom = upper;
    }
    for (int iter = 0; iter < 64; iter++) {
        double residual = ecc_anom - e * sin(ecc_anom) - target;
        if (residual > 0.0) {
            upper = ecc_anom;
        } else {
            lower = ecc_anom;
        }
        double deriv = 1.0 - e * cos(ecc_anom);
        double cand = ecc_anom - residual / deriv;
        if (!(lower <= cand && cand <= upper)) {
            cand = 0.5 * (lower + upper);
        }
        double scale = fabs(ecc_anom) > 1.0 ? fabs(ecc_anom) : 1.0;
        if (fabs(cand - ecc_anom) <= 2.0e-15 * scale) {
            return sign * cand;
        }
        ecc_anom = cand;
    }
    return sign * ecc_anom;
}

static inline double hj_mean_to_true_anomaly(double mean_anom, double e) {
    double E = hj_solve_kepler(mean_anom, e);
    double cosE = cos(E);
    double sinE = sin(E);
    double denom = 1.0 - e * cosE;
    if (fabs(denom) < HJ_EPS15) {
        denom = denom >= 0.0 ? HJ_EPS15 : -HJ_EPS15;
    }
    double ome2 = 1.0 - e * e;
    if (ome2 < 0.0) {
        ome2 = 0.0;
    }
    return hj_wrap_angle(atan2(sqrt(ome2) * sinE / denom, (cosE - e) / denom));
}

typedef struct {
    double r_td_sq;
    int early_exit;
    int hit_td;
    int enable_gr;
    int enable_tides;
    double k_p;
    double tau_p_yr;
    double r_p;
} HJHeartbeatCtx;

static void hj_encounter_additional_forces(struct reb_simulation* r) {
    HJHeartbeatCtx* ctx = (HJHeartbeatCtx*)r->extras;
    if (!ctx || (!ctx->enable_gr && !ctx->enable_tides) || r->N < 2) {
        return;
    }
    struct reb_particle* p0 = &r->particles[0];
    struct reb_particle* p1 = &r->particles[1];
    double m1 = p0->m;
    double m2 = p1->m;
    double m12 = m1 + m2;
    if (m1 <= 0.0 || m2 <= 0.0) {
        return;
    }

    double dx = p1->x - p0->x;
    double dy = p1->y - p0->y;
    double dz = p1->z - p0->z;
    double r2 = dx * dx + dy * dy + dz * dz;
    if (r2 <= 0.0) {
        return;
    }
    double r_dist = sqrt(r2);
    double dvx = p1->vx - p0->vx;
    double dvy = p1->vy - p0->vy;
    double dvz = p1->vz - p0->vz;
    double r_dot_v = dx * dvx + dy * dvy + dz * dvz;

    double ax_rel = 0.0;
    double ay_rel = 0.0;
    double az_rel = 0.0;

    if (ctx->enable_gr) {
        double v2 = dvx * dvx + dvy * dvy + dvz * dvz;
        double mu = HJ_G * m12;
        double pref = mu / (HJ_C2_AU2_YR2 * r2 * r_dist);
        double rad_fac = 4.0 * mu / r_dist - v2;
        double vel_fac = 4.0 * r_dot_v;
        ax_rel += pref * (rad_fac * dx + vel_fac * dvx);
        ay_rel += pref * (rad_fac * dy + vel_fac * dvy);
        az_rel += pref * (rad_fac * dz + vel_fac * dvz);
    }

    if (ctx->enable_tides && ctx->k_p > 0.0 && ctx->r_p > 0.0) {
        double rp2 = ctx->r_p * ctx->r_p;
        double rp5 = rp2 * rp2 * ctx->r_p;
        double r4 = r2 * r2;
        double r8 = r4 * r4;
        double pref = -3.0 * ctx->k_p * HJ_G * m1 * m12 * rp5 / (m2 * r8);
        double tau = ctx->tau_p_yr;
        double rad_lag = 1.0 + 2.0 * tau * (r_dot_v / r2);
        ax_rel += pref * (rad_lag * dx + tau * dvx);
        ay_rel += pref * (rad_lag * dy + tau * dvy);
        az_rel += pref * (rad_lag * dz + tau * dvz);
    }

    double f1 = m1 / m12;
    double f0 = m2 / m12;
    p1->ax += f1 * ax_rel;
    p1->ay += f1 * ay_rel;
    p1->az += f1 * az_rel;
    p0->ax -= f0 * ax_rel;
    p0->ay -= f0 * ay_rel;
    p0->az -= f0 * az_rel;
}

static void hj_td_heartbeat(struct reb_simulation* r) {
    HJHeartbeatCtx* ctx = (HJHeartbeatCtx*)r->extras;
    if (!ctx || !ctx->early_exit) {
        return;
    }
    struct reb_particle p0 = r->particles[0];
    struct reb_particle p1 = r->particles[1];
    double dx = p1.x - p0.x;
    double dy = p1.y - p0.y;
    double dz = p1.z - p0.z;
    if (dx * dx + dy * dy + dz * dz < ctx->r_td_sq) {
        ctx->hit_td = 1;
        r->status = REB_STATUS_USER;
    }
}

typedef struct {
    double m_tot;
    double a_pert;
    double e_pert;
    double r_p;
    double theta_crit;
    double half_t;
    int valid;
} HJEncounterKinematics;

static inline HJEncounterKinematics hj_encounter_kinematics(
    double v_inf,
    double b,
    double a,
    double m1,
    double m2,
    double m3,
    double inv_cbrt_xi,
    double tidal_threshold,
    double slow_threshold
) {
    if (v_inf <= 0.0 || !isfinite(v_inf)) {
        v_inf = 1.0e-12;
    }
    double m_tot = m1 + m2 + m3;
    double m_12 = m1 + m2;
    double a_pert = -HJ_G * m_12 / (v_inf * v_inf);
    double e_pert = sqrt(1.0 + (b / a_pert) * (b / a_pert));
    double r_p = -a_pert * (e_pert - 1.0);

    double r_crit = r_p * inv_cbrt_xi;
    double cos_th = (1.0 / e_pert)
                  * (((a_pert * (1.0 - e_pert * e_pert)) / r_crit) - 1.0);
    if (cos_th > 1.0) cos_th = 1.0;
    else if (cos_th < -1.0) cos_th = -1.0;
    double theta_crit = acos(cos_th);
    double acosh_arg = (e_pert + cos_th) / (1.0 + e_pert * cos_th);
    if (acosh_arg < 1.0) acosh_arg = 1.0;
    double H = acosh(acosh_arg);
    double half_t = (e_pert * sinh(H) - H)
                  * sqrt(pow(-a_pert, 3.0) / (HJ_G * m_12));

    int valid = 1;
    if (r_p / a <= tidal_threshold) {
        valid = 0;
    } else {
        double t_per = sqrt(a * a * a / (m1 + m2));
        if ((2.0 * half_t) / t_per <= slow_threshold) {
            valid = 0;
        }
    }
    HJEncounterKinematics k = {m_tot, a_pert, e_pert, r_p, theta_crit, half_t, valid};
    return k;
}

static inline double hj_analytic_encounter_de(
    double e,
    double a,
    double m1,
    double m2,
    double m3,
    double m_tot,
    double e_pert,
    double r_p,
    double lan,
    double inc,
    double aop
) {
    double ome2 = 1.0 - e * e;
    if (ome2 < 0.0) {
        ome2 = 0.0;
    }
    double mass_fac = e * sqrt(ome2) * (m3 / sqrt((m1 + m2) * m_tot));
    double alpha = -3.75 * pow(1.0 + e_pert, -1.5);
    double chi = acos(-1.0 / e_pert) + sqrt(e_pert * e_pert - 1.0);
    double psi = (1.0 / 3.0) * pow(e_pert * e_pert - 1.0, 1.5) / (e_pert * e_pert);
    double cos_inc = cos(inc);
    double sin_2aop = sin(2.0 * aop);
    double cos_2aop = cos(2.0 * aop);
    double sin_2lan = sin(2.0 * lan);
    double cos_2lan = cos(2.0 * lan);
    double th1 = (1.0 - cos_inc * cos_inc) * sin_2lan;
    double th2 = (1.0 + cos_inc * cos_inc) * cos_2aop * sin_2lan;
    double th3 = 2.0 * cos_inc * sin_2aop * cos_2lan;
    return alpha * mass_fac * pow(a / r_p, 1.5) * (th1 * chi + (th2 + th3) * psi);
}

static inline void hj_setup_rebound_encounter(
    struct reb_simulation* sim,
    HJHeartbeatCtx* hb,
    double a_pert,
    double e_pert,
    double theta_crit,
    double half_t,
    double lan,
    double inc,
    double aop,
    double e,
    double a,
    double m1,
    double m2,
    double m3,
    double mean_anom,
    double r_td,
    double epsilon,
    int phase_at_pericentre,
    int early_exit
) {
    if (phase_at_pericentre) {
        mean_anom -= sqrt(HJ_G * (m1 + m2) / (a * a * a)) * half_t;
    }
    double f_phase = hj_mean_to_true_anomaly(mean_anom, e);

    reb_simulation_remove_all_particles(sim);
    reb_simulation_reset_integrator(sim);
    sim->t = 0.0;
    sim->dt = 0.001;
    sim->status = REB_STATUS_RUNNING;
    sim->ri_ias15.epsilon = epsilon;
    sim->ri_ias15.min_dt = 0.0;
    sim->ri_ias15.adaptive_mode = 2;

    if (hb) {
        hb->r_td_sq = r_td * r_td;
        hb->early_exit = early_exit;
        hb->hit_td = 0;
        if (hb->enable_gr || hb->enable_tides) {
            sim->additional_forces = hj_encounter_additional_forces;
            sim->force_is_velocity_dependent = 1;
        } else {
            sim->additional_forces = NULL;
            sim->force_is_velocity_dependent = 0;
        }
    } else {
        sim->additional_forces = NULL;
        sim->force_is_velocity_dependent = 0;
    }

    struct reb_particle p0 = {0};
    p0.m = m1;
    reb_simulation_add(sim, p0);

    struct reb_particle p1 = reb_particle_from_orbit(
        HJ_G, p0, m2, a, e, 0.0, 0.0, 0.0, f_phase
    );
    reb_simulation_add(sim, p1);

    /* Primary for p2 is COM of (p0, p1), matching REBOUND's default Jacobi add() */
    struct reb_particle com01 = {0};
    double m12 = m1 + m2;
    com01.m = m12;
    com01.x = (m1 * p0.x + m2 * p1.x) / m12;
    com01.y = (m1 * p0.y + m2 * p1.y) / m12;
    com01.z = (m1 * p0.z + m2 * p1.z) / m12;
    com01.vx = (m1 * p0.vx + m2 * p1.vx) / m12;
    com01.vy = (m1 * p0.vy + m2 * p1.vy) / m12;
    com01.vz = (m1 * p0.vz + m2 * p1.vz) / m12;

    struct reb_particle p2 = reb_particle_from_orbit(
        HJ_G, com01, m3, a_pert, e_pert, inc, lan, aop, -theta_crit
    );
    reb_simulation_add(sim, p2);
    reb_simulation_move_to_com(sim);
}

static inline void hj_run_rebound_encounter(
    struct reb_simulation* sim,
    HJHeartbeatCtx* hb,
    double a_pert,
    double e_pert,
    double theta_crit,
    double half_t,
    double lan,
    double inc,
    double aop,
    double e,
    double a,
    double m1,
    double m2,
    double m3,
    double mean_anom,
    double r_td,
    double epsilon,
    int phase_at_pericentre,
    int early_exit,
    double* out_de,
    double* out_da
) {
    hj_setup_rebound_encounter(
        sim, hb, a_pert, e_pert, theta_crit, half_t,
        lan, inc, aop, e, a, m1, m2, m3, mean_anom,
        r_td, epsilon, phase_at_pericentre, early_exit
    );
    reb_simulation_integrate(sim, 2.0 * half_t);

    struct reb_orbit orb = reb_orbit_from_particle(
        HJ_G, sim->particles[1], sim->particles[0]
    );
    if (hb && hb->hit_td) {
        double q_now = orb.a * (1.0 - orb.e);
        if (orb.e < 1.0 && (q_now >= r_td || !isfinite(q_now))) {
            *out_de = (1.0 - 0.5 * r_td / a) - e;
            *out_da = 0.0;
            return;
        }
    }
    *out_de = orb.e - e;
    *out_da = orb.a - a;
}

#endif /* HJ_ENGINE_ENCOUNTERS_H */
