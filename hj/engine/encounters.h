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
    double a_pert = -HJ_G * m_tot / (v_inf * v_inf);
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
                  * sqrt(pow(-a_pert, 3.0) / (HJ_G * m_tot));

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

static inline void hj_analytic_quadrupole_tilt(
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
    double aop,
    double* sx_io,
    double* sy_io,
    double* sz_io
) {
    double ome2 = 1.0 - e * e;
    if (ome2 <= 1.0e-12 || r_p <= 0.0 || e_pert <= 1.0) {
        return;
    }
    double cO = cos(lan), sO = sin(lan);
    double cw = cos(aop), sw = sin(aop);
    double ci = cos(inc), si = sin(inc);

    /* Perturber pericentre (P) and in-plane normal (Q) unit vectors */
    double Px = cO * cw - sO * sw * ci;
    double Py = sO * cw + cO * sw * ci;
    double Pz = sw * si;
    double Qx = -cO * sw - sO * cw * ci;
    double Qy = -sO * sw + cO * cw * ci;
    double Qz = cw * si;

    double th_inf = acos(-1.0 / e_pert);
    double s = sqrt(e_pert * e_pert - 1.0);
    double inv_ep2 = 1.0 / (e_pert * e_pert);
    double Ip = th_inf + s * inv_ep2 * ((4.0 / 3.0) * e_pert * e_pert - (1.0 / 3.0));
    double Iq = th_inf + s * inv_ep2 * (1.0 + (2.0 / 3.0) * s * s);

    double Mzx = Ip * Pz * Px + Iq * Qz * Qx;
    double Mzy = Ip * Pz * Py + Iq * Qz * Qy;

    double Kh = 3.0 * (m3 / sqrt((m1 + m2) * m_tot))
              * pow(a / r_p, 1.5)
              * pow(1.0 + e_pert, -1.5)
              / sqrt(ome2);

    double dhx = Kh * (0.5 * ome2) * Mzy;
    double dhy = -Kh * (0.5 * (1.0 + 4.0 * e * e)) * Mzx;

    /* New unit orbital normal h1 = normalize(dhx, dhy, 1) */
    double h_norm = sqrt(dhx * dhx + dhy * dhy + 1.0);
    double hx = dhx / h_norm;
    double hy = dhy / h_norm;
    double hz = 1.0 / h_norm;

    /* Orthonormalize e1 from e0 = (1, 0, 0) against h1 */
    double ex = 1.0 - hx * hx;
    double ey = -hx * hy;
    double ez = -hx * hz;
    double e_norm = sqrt(ex * ex + ey * ey + ez * ez);
    if (e_norm < 1.0e-12) {
        ex = 0.0; ey = 1.0 - hy * hy; ez = -hy * hz;
        e_norm = sqrt(ex * ex + ey * ey + ez * ez);
    }
    ex /= e_norm; ey /= e_norm; ez /= e_norm;

    /* q1 = h1 x e1 */
    double qx = hy * ez - hz * ey;
    double qy = hz * ex - hx * ez;
    double qz = hx * ey - hy * ex;

    double sx = *sx_io, sy = *sy_io, sz = *sz_io;
    double nsx = sx * ex + sy * ey + sz * ez;
    double nsy = sx * qx + sy * qy + sz * qz;
    double nsz = sx * hx + sy * hy + sz * hz;
    double sn = sqrt(nsx * nsx + nsy * nsy + nsz * nsz);
    if (sn > 0.0) {
        *sx_io = nsx / sn;
        *sy_io = nsy / sn;
        *sz_io = nsz / sn;
    }
}

static inline void hj_project_spin_to_rebound_orbit(
    const struct reb_particle* p_host,
    const struct reb_particle* p_planet,
    double* sx_io,
    double* sy_io,
    double* sz_io
) {
    double rx = p_planet->x - p_host->x;
    double ry = p_planet->y - p_host->y;
    double rz = p_planet->z - p_host->z;
    double vx = p_planet->vx - p_host->vx;
    double vy = p_planet->vy - p_host->vy;
    double vz = p_planet->vz - p_host->vz;

    double hx = ry * vz - rz * vy;
    double hy = rz * vx - rx * vz;
    double hz = rx * vy - ry * vx;
    double h_norm = sqrt(hx * hx + hy * hy + hz * hz);
    if (h_norm <= 0.0 || !isfinite(h_norm)) {
        return;
    }
    double hux = hx / h_norm;
    double huy = hy / h_norm;
    double huz = hz / h_norm;

    double r_norm = sqrt(rx * rx + ry * ry + rz * rz);
    double mu = HJ_G * (p_host->m + p_planet->m);
    double ex = (vy * hz - vz * hy) / mu - rx / r_norm;
    double ey = (vz * hx - vx * hz) / mu - ry / r_norm;
    double ez = (vx * hy - vy * hx) / mu - rz / r_norm;
    double e_norm = sqrt(ex * ex + ey * ey + ez * ez);
    double eux, euy, euz;
    if (e_norm > 1.0e-10 && isfinite(e_norm)) {
        eux = ex / e_norm;
        euy = ey / e_norm;
        euz = ez / e_norm;
    } else {
        /* Circular fallback: pick an orthonormal vector perpendicular to h */
        double ax = (fabs(hux) < 0.9) ? 1.0 : 0.0;
        double ay = (fabs(hux) < 0.9) ? 0.0 : 1.0;
        double az = 0.0;
        double dot = ax * hux + ay * huy + az * huz;
        eux = ax - dot * hux;
        euy = ay - dot * huy;
        euz = az - dot * huz;
        double en = sqrt(eux * eux + euy * euy + euz * euz);
        eux /= en; euy /= en; euz /= en;
    }
    double qux = huy * euz - huz * euy;
    double quy = huz * eux - hux * euz;
    double quz = hux * euy - huy * eux;

    double sx = *sx_io, sy = *sy_io, sz = *sz_io;
    double nsx = sx * eux + sy * euy + sz * euz;
    double nsy = sx * qux + sy * quy + sz * quz;
    double nsz = sx * hux + sy * huy + sz * huz;
    double sn = sqrt(nsx * nsx + nsy * nsy + nsz * nsz);
    if (sn > 0.0) {
        *sx_io = nsx / sn;
        *sy_io = nsy / sn;
        *sz_io = nsz / sn;
    }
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

static inline void hj_setup_rebound_binary_encounter(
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
    double m3a,
    double m3b,
    double a_bin,
    double e_bin,
    double lan_b,
    double inc_b,
    double aop_b,
    double mean_anom_b,
    double mean_anom,
    double r_td,
    double epsilon,
    int phase_at_pericentre,
    int early_exit
) {
    double m3 = m3a + m3b;
    hj_setup_rebound_encounter(
        sim, hb, a_pert, e_pert, theta_crit, half_t,
        lan, inc, aop, e, a, m1, m2, m3, mean_anom,
        r_td, epsilon, phase_at_pericentre, early_exit
    );

    /* Replace single perturber p2 (at binary COM) with binary pair (p2, p3) */
    struct reb_particle bcom = sim->particles[2];

    struct reb_particle dummy_a = {0};
    dummy_a.m = m3a;
    double f_bin = hj_mean_to_true_anomaly(mean_anom_b, e_bin);
    struct reb_particle rel = reb_particle_from_orbit(
        HJ_G, dummy_a, m3b, a_bin, e_bin, inc_b, lan_b, aop_b, f_bin
    );

    double fa = m3b / m3;
    double fb = m3a / m3;
    struct reb_particle p2 = {0};
    p2.m = m3a;
    p2.x = bcom.x - fa * rel.x;
    p2.y = bcom.y - fa * rel.y;
    p2.z = bcom.z - fa * rel.z;
    p2.vx = bcom.vx - fa * rel.vx;
    p2.vy = bcom.vy - fa * rel.vy;
    p2.vz = bcom.vz - fa * rel.vz;

    struct reb_particle p3 = {0};
    p3.m = m3b;
    p3.x = bcom.x + fb * rel.x;
    p3.y = bcom.y + fb * rel.y;
    p3.z = bcom.z + fb * rel.z;
    p3.vx = bcom.vx + fb * rel.vx;
    p3.vy = bcom.vy + fb * rel.vy;
    p3.vz = bcom.vz + fb * rel.vz;

    sim->particles[2] = p2;
    reb_simulation_add(sim, p3);
    reb_simulation_move_to_com(sim);
}

static inline void hj_extract_encounter_outcome(
    const struct reb_simulation* sim,
    const HJHeartbeatCtx* hb,
    double e,
    double a,
    double r_td,
    int allow_exchange,
    int track_obliquity,
    double* sx_io,
    double* sy_io,
    double* sz_io,
    double* out_de,
    double* out_da,
    int* out_exchanged,
    double* out_new_m1
) {
    if (out_exchanged) *out_exchanged = 0;
    if (out_new_m1) *out_new_m1 = sim->particles[0].m;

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

    int bound_to_host = isfinite(orb.e) && isfinite(orb.a) && orb.a > 0.0 && orb.e < 1.0;
    if (!bound_to_host && allow_exchange && sim->N >= 3) {
        int best_idx = -1;
        double best_energy = 0.0;
        struct reb_orbit best_orb = orb;
        for (int idx = 2; idx < sim->N; idx++) {
            struct reb_orbit cand = reb_orbit_from_particle(
                HJ_G, sim->particles[1], sim->particles[idx]
            );
            if (isfinite(cand.e) && isfinite(cand.a) && cand.a > 0.0 && cand.e < 1.0) {
                double energy = -HJ_G * (sim->particles[idx].m + sim->particles[1].m)
                              / (2.0 * cand.a);
                if (best_idx < 0 || energy < best_energy) {
                    best_idx = idx;
                    best_energy = energy;
                    best_orb = cand;
                }
            }
        }
        if (best_idx >= 2) {
            if (out_exchanged) *out_exchanged = 1;
            if (out_new_m1) *out_new_m1 = sim->particles[best_idx].m;
            *out_de = best_orb.e - e;
            *out_da = best_orb.a - a;
            return;
        }
    }

    if (bound_to_host && track_obliquity && sx_io && sy_io && sz_io) {
        hj_project_spin_to_rebound_orbit(
            &sim->particles[0], &sim->particles[1], sx_io, sy_io, sz_io
        );
    }
    *out_de = orb.e - e;
    *out_da = orb.a - a;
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
    int allow_exchange,
    int track_obliquity,
    double* sx_io,
    double* sy_io,
    double* sz_io,
    double* out_de,
    double* out_da,
    int* out_exchanged,
    double* out_new_m1
) {
    hj_setup_rebound_encounter(
        sim, hb, a_pert, e_pert, theta_crit, half_t,
        lan, inc, aop, e, a, m1, m2, m3, mean_anom,
        r_td, epsilon, phase_at_pericentre, early_exit
    );
    reb_simulation_integrate(sim, 2.0 * half_t);
    hj_extract_encounter_outcome(
        sim, hb, e, a, r_td, allow_exchange, track_obliquity,
        sx_io, sy_io, sz_io, out_de, out_da, out_exchanged, out_new_m1
    );
}

static inline void hj_run_rebound_binary_encounter(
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
    double m3a,
    double m3b,
    double a_bin,
    double e_bin,
    double lan_b,
    double inc_b,
    double aop_b,
    double mean_anom_b,
    double mean_anom,
    double r_td,
    double epsilon,
    int phase_at_pericentre,
    int early_exit,
    int allow_exchange,
    int track_obliquity,
    double* sx_io,
    double* sy_io,
    double* sz_io,
    double* out_de,
    double* out_da,
    int* out_exchanged,
    double* out_new_m1
) {
    hj_setup_rebound_binary_encounter(
        sim, hb, a_pert, e_pert, theta_crit, half_t,
        lan, inc, aop, e, a, m1, m2, m3a, m3b,
        a_bin, e_bin, lan_b, inc_b, aop_b, mean_anom_b,
        mean_anom, r_td, epsilon, phase_at_pericentre, early_exit
    );
    reb_simulation_integrate(sim, 2.0 * half_t);
    hj_extract_encounter_outcome(
        sim, hb, e, a, r_td, allow_exchange, track_obliquity,
        sx_io, sy_io, sz_io, out_de, out_da, out_exchanged, out_new_m1
    );
}

/* -------------------------------------------------------------------------
 * Two-planet system dynamics:
 *   - Gladman (1993) Hill stability check
 *   - Quadrupole von Zeipel-Lidov-Kozai (ZLK) secular excitation (with 1PN GR quenching)
 *   - 4-body (star + 2 planets + perturber) flyby integration
 *   - 3-body (star + 2 planets) flyby-triggered planet-planet scattering
 * ------------------------------------------------------------------------- */

static inline int hj_hill_unstable(
    double a1,
    double e1,
    double m2,
    double a2,
    double e2,
    double mc,
    double m1
) {
    if (a1 <= 0.0 || a2 <= 0.0 || e1 >= 1.0 || e2 >= 1.0) {
        return 0;
    }
    if (a2 <= a1) {
        return 1;
    }
    double r_hill = 0.5 * (a1 + a2) * cbrt((m2 + mc) / (3.0 * m1));
    double q2 = a2 * (1.0 - e2);
    double Q1 = a1 * (1.0 + e1);
    return (q2 - Q1) < (3.4641016151377544 * r_hill);
}

static inline void hj_apply_zlk_secular(
    double* e_io,
    double a,
    double m1,
    double a_c,
    double e_c,
    double m_c,
    double inc_mut,
    double dt_myr
) {
    double e = *e_io;
    if (dt_myr <= 0.0 || a <= 0.0 || a_c <= a || m_c <= 0.0 || e >= 1.0 || e_c >= 1.0) {
        return;
    }
    double cos_i = cos(inc_mut);
    double cos2_i = cos_i * cos_i;
    if (cos2_i >= 0.6) {
        return; /* Below Kozai-Lidov critical inclination (~39.23 deg) */
    }
    double e_max = sqrt(1.0 - (5.0 / 3.0) * cos2_i);
    if (e_max <= e) {
        return;
    }
    double ome_c2 = 1.0 - e_c * e_c;
    if (ome_c2 <= 1.0e-8) {
        return;
    }
    double ome_c_15 = pow(ome_c2, 1.5);

    /* 1PN GR apsidal precession suppression parameter (Blaes et al. 2002; Naoz 2016) */
    double eps_gr = 3.0 * HJ_G * m1 * m1 * (a_c * a_c * a_c) * ome_c_15
                  / (HJ_C2_AU2_YR2 * (a * a * a * a) * m_c);
    if (eps_gr >= 3.0) {
        return;
    }
    double a_ratio = a_c / a;
    double p_in_yr = sqrt(a * a * a / m1);
    double tau_zlk_myr = 1.0e-6 * p_in_yr * (m1 / m_c)
                       * (a_ratio * a_ratio * a_ratio) * ome_c_15;
    if (tau_zlk_myr <= 0.0 || !isfinite(tau_zlk_myr)) {
        return;
    }
    double frac = -expm1(-dt_myr / tau_zlk_myr);
    double e_new = e + (e_max - e) * frac;
    if (e_new > 0.999999) e_new = 0.999999;
    *e_io = e_new;
}

/* Cluster-tide secular dynamics (Hamilton & Rafikov 2019, MNRAS 488, 5489 & 5512).
 * Smooth cluster potential with tidal shape parameter gamma_tide in (0.2, 1.0]
 * drives Kozai-Lidov-like eccentricity oscillations on wide orbits between flybys,
 * quenched by 1PN GR apsidal precession at small semi-major axes. */
static inline void hj_apply_cluster_tide_secular(
    double* e_io,
    double a,
    double m1,
    double n_tot,
    double m_avg,
    double cos_inc_cl,
    double gamma_tide,
    double dt_myr
) {
    double e = *e_io;
    if (dt_myr <= 0.0 || e >= 1.0 || a <= 0.0 || m1 <= 0.0
        || n_tot <= 0.0 || m_avg <= 0.0 || gamma_tide <= 0.2) {
        return;
    }
    double ome2 = 1.0 - e * e;
    double jz2 = ome2 * cos_inc_cl * cos_inc_cl;
    double coeff = (10.0 * gamma_tide) / (1.0 + 5.0 * gamma_tide);
    double e_max_sq = 1.0 - coeff * jz2;
    if (e_max_sq <= e * e) {
        return;
    }
    double e_max = sqrt(e_max_sq);

    /* Local cluster mass density in M_sun / au^3 */
    const double inv_au_per_pc3 = 1.0 / (206265.0 * 206265.0 * 206265.0);
    double rho_au = n_tot * 1.0e6 * m_avg * inv_au_per_pc3;
    double A_cl = 4.0 * M_PI * HJ_G * rho_au; /* yr^-2 */
    double n_orb = sqrt(HJ_G * m1 / (a * a * a)); /* rad / yr */
    double omega_sec = 0.75 * A_cl * gamma_tide / n_orb; /* rad / yr */
    if (omega_sec <= 0.0 || !isfinite(omega_sec)) {
        return;
    }

    /* 1PN GR apsidal precession quenching */
    double gm1 = HJ_G * m1;
    double omega_gr = 3.0 * gm1 * sqrt(gm1)
                    / (HJ_C2_AU2_YR2 * pow(a, 2.5) * ome2);
    if (omega_gr >= 3.0 * omega_sec) {
        return;
    }

    double tau_sec_myr = 1.0e-6 / omega_sec;
    double frac = -expm1(-dt_myr / tau_sec_myr);
    double e_new = e + (e_max - e) * frac;
    if (e_new > 0.999999) e_new = 0.999999;
    *e_io = e_new;
}

static inline double hj_mutual_inclination(
    const struct reb_particle* p0,
    const struct reb_particle* p1,
    const struct reb_particle* p2
) {
    double r1x = p1->x - p0->x, r1y = p1->y - p0->y, r1z = p1->z - p0->z;
    double v1x = p1->vx - p0->vx, v1y = p1->vy - p0->vy, v1z = p1->vz - p0->vz;
    double h1x = r1y * v1z - r1z * v1y;
    double h1y = r1z * v1x - r1x * v1z;
    double h1z = r1x * v1y - r1y * v1x;
    double n1 = sqrt(h1x * h1x + h1y * h1y + h1z * h1z);

    double r2x = p2->x - p0->x, r2y = p2->y - p0->y, r2z = p2->z - p0->z;
    double v2x = p2->vx - p0->vx, v2y = p2->vy - p0->vy, v2z = p2->vz - p0->vz;
    double h2x = r2y * v2z - r2z * v2y;
    double h2y = r2z * v2x - r2x * v2z;
    double h2z = r2x * v2y - r2y * v2x;
    double n2 = sqrt(h2x * h2x + h2y * h2y + h2z * h2z);

    if (n1 <= 0.0 || n2 <= 0.0) {
        return 0.0;
    }
    double c = (h1x * h2x + h1y * h2y + h1z * h2z) / (n1 * n2);
    if (c > 1.0) c = 1.0;
    else if (c < -1.0) c = -1.0;
    return acos(c);
}

static inline void hj_run_rebound_two_planet_encounter(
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
    double* comp_a_io,
    double* comp_e_io,
    double* comp_inc_io,
    double comp_m,
    double comp_lan,
    double comp_aop,
    double comp_M,
    int* comp_active_io,
    double mean_anom,
    double r_td,
    double epsilon,
    int phase_at_pericentre,
    int early_exit,
    int allow_exchange,
    int track_obliquity,
    double* sx_io,
    double* sy_io,
    double* sz_io,
    double* out_de,
    double* out_da,
    int* out_exchanged,
    double* out_new_m1
) {
    if (phase_at_pericentre) {
        mean_anom -= sqrt(HJ_G * (m1 + m2) / (a * a * a)) * half_t;
    }
    double f_phase = hj_mean_to_true_anomaly(mean_anom, e);
    double f_comp = hj_mean_to_true_anomaly(comp_M, *comp_e_io);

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
    }

    struct reb_particle p0 = {0};
    p0.m = m1;
    reb_simulation_add(sim, p0);

    struct reb_particle p1 = reb_particle_from_orbit(
        HJ_G, p0, m2, a, e, 0.0, 0.0, 0.0, f_phase
    );
    reb_simulation_add(sim, p1);

    struct reb_particle p2 = reb_particle_from_orbit(
        HJ_G, p0, comp_m, *comp_a_io, *comp_e_io, *comp_inc_io, comp_lan, comp_aop, f_comp
    );
    reb_simulation_add(sim, p2);

    struct reb_particle com012 = {0};
    double m012 = m1 + m2 + comp_m;
    com012.m = m012;
    com012.x = (m1 * p0.x + m2 * p1.x + comp_m * p2.x) / m012;
    com012.y = (m1 * p0.y + m2 * p1.y + comp_m * p2.y) / m012;
    com012.z = (m1 * p0.z + m2 * p1.z + comp_m * p2.z) / m012;
    com012.vx = (m1 * p0.vx + m2 * p1.vx + comp_m * p2.vx) / m012;
    com012.vy = (m1 * p0.vy + m2 * p1.vy + comp_m * p2.vy) / m012;
    com012.vz = (m1 * p0.vz + m2 * p1.vz + comp_m * p2.vz) / m012;

    struct reb_particle p3 = reb_particle_from_orbit(
        HJ_G, com012, m3, a_pert, e_pert, inc, lan, aop, -theta_crit
    );
    reb_simulation_add(sim, p3);
    reb_simulation_move_to_com(sim);

    reb_simulation_integrate(sim, 2.0 * half_t);

    /* Extract companion status around original host p0 */
    struct reb_orbit orb_c = reb_orbit_from_particle(
        HJ_G, sim->particles[2], sim->particles[0]
    );
    if (isfinite(orb_c.e) && isfinite(orb_c.a) && orb_c.a > 0.0 && orb_c.e < 1.0) {
        *comp_a_io = orb_c.a;
        *comp_e_io = orb_c.e;
        *comp_inc_io = hj_mutual_inclination(
            &sim->particles[0], &sim->particles[1], &sim->particles[2]
        );
    } else {
        *comp_active_io = 0;
    }

    /* Extract inner planet outcome (check exchange onto p3 if enabled) */
    if (out_exchanged) *out_exchanged = 0;
    if (out_new_m1) *out_new_m1 = m1;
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
    int bound_to_host = isfinite(orb.e) && isfinite(orb.a) && orb.a > 0.0 && orb.e < 1.0;
    if (!bound_to_host && allow_exchange) {
        struct reb_orbit cand = reb_orbit_from_particle(
            HJ_G, sim->particles[1], sim->particles[3]
        );
        if (isfinite(cand.e) && isfinite(cand.a) && cand.a > 0.0 && cand.e < 1.0) {
            if (out_exchanged) *out_exchanged = 1;
            if (out_new_m1) *out_new_m1 = sim->particles[3].m;
            *comp_active_io = 0;
            *out_de = cand.e - e;
            *out_da = cand.a - a;
            return;
        }
    }
    if (bound_to_host && track_obliquity && sx_io && sy_io && sz_io) {
        hj_project_spin_to_rebound_orbit(
            &sim->particles[0], &sim->particles[1], sx_io, sy_io, sz_io
        );
    }
    *out_de = orb.e - e;
    *out_da = orb.a - a;
}

static inline void hj_run_planet_scattering(
    struct reb_simulation* sim,
    HJHeartbeatCtx* hb,
    double* e_io,
    double* a_io,
    double m1,
    double m2,
    double* comp_a_io,
    double* comp_e_io,
    double* comp_inc_io,
    double comp_m,
    double comp_lan,
    double comp_aop,
    double comp_M,
    double mean_anom,
    int* comp_active_io,
    double r_td,
    double epsilon,
    int early_exit,
    int scattering_orbits,
    int track_obliquity,
    double* sx_io,
    double* sy_io,
    double* sz_io
) {
    double a = *a_io;
    double e = *e_io;
    if (a <= 0.0 || e >= 1.0 || !(*comp_active_io)) {
        return;
    }
    double f_in = hj_mean_to_true_anomaly(mean_anom, e);
    double f_c = hj_mean_to_true_anomaly(comp_M, *comp_e_io);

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
    }

    struct reb_particle p0 = {0};
    p0.m = m1;
    reb_simulation_add(sim, p0);

    struct reb_particle p1 = reb_particle_from_orbit(
        HJ_G, p0, m2, a, e, 0.0, 0.0, 0.0, f_in
    );
    reb_simulation_add(sim, p1);

    struct reb_particle p2 = reb_particle_from_orbit(
        HJ_G, p0, comp_m, *comp_a_io, *comp_e_io, *comp_inc_io, comp_lan, comp_aop, f_c
    );
    reb_simulation_add(sim, p2);
    reb_simulation_move_to_com(sim);

    double p_in_yr = sqrt(a * a * a / (m1 + m2));
    double t_scat = (double)scattering_orbits * p_in_yr;
    reb_simulation_integrate(sim, t_scat);

    struct reb_orbit orb1 = reb_orbit_from_particle(
        HJ_G, sim->particles[1], sim->particles[0]
    );
    struct reb_orbit orb2 = reb_orbit_from_particle(
        HJ_G, sim->particles[2], sim->particles[0]
    );

    if (hb && hb->hit_td) {
        double q_now = orb1.a * (1.0 - orb1.e);
        if (orb1.e < 1.0 && (q_now >= r_td || !isfinite(q_now))) {
            *e_io = 1.0 - 0.5 * r_td / a;
            return;
        }
    }

    int bound1 = isfinite(orb1.e) && isfinite(orb1.a) && orb1.a > 0.0 && orb1.e < 1.0;
    if (bound1 && track_obliquity && sx_io && sy_io && sz_io) {
        hj_project_spin_to_rebound_orbit(
            &sim->particles[0], &sim->particles[1], sx_io, sy_io, sz_io
        );
    }
    *e_io = orb1.e;
    *a_io = orb1.a;

    if (isfinite(orb2.e) && isfinite(orb2.a) && orb2.a > 0.0 && orb2.e < 1.0) {
        *comp_a_io = orb2.a;
        *comp_e_io = orb2.e;
        *comp_inc_io = hj_mutual_inclination(
            &sim->particles[0], &sim->particles[1], &sim->particles[2]
        );
    } else {
        *comp_active_io = 0;
    }
}

#endif /* HJ_ENGINE_ENCOUNTERS_H */
