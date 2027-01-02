#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>

#include "clusters.h"
#include "encounters.h"
#include "rng.h"
#include "tides.h"

#define HJ_SQRT_2 1.41421356237309504880
#define HJ_ADJUSTED_GAMMA 3.21
#define HJ_REFERENCE_B_MAX 75.0
/* pi * sqrt(8/pi) * 1e12 / 206265^3  [au^-2, converts (r_p_max^2 * n_tot * sigma_rel) to Myr^-1] */
#define HJ_RATE_COEFF_PER_AU2 (M_PI * 1.5957691216057308 * 1.0e12 / (206265.0 * 206265.0 * 206265.0))

#define HJ_STOP_UNSET (-1)
#define HJ_STOP_NM 0
#define HJ_STOP_ION 1
#define HJ_STOP_TD 2
#define HJ_STOP_HJ 3
#define HJ_STOP_WJ 4

static inline int hj_classify_stop(
    double e,
    double a,
    double t,
    double R_td,
    double R_hj,
    double R_wj,
    double time_total,
    double e_floor,
    int stellar_tides
) {
    if (e >= 1.0) {
        return HJ_STOP_ION;
    }
    if (a * (1.0 - e) < R_td) {
        return HJ_STOP_TD;
    }
    int cir = (e <= e_floor) && !stellar_tides;
    int timeout = (t >= time_total);
    if (a < R_hj && (cir || timeout)) {
        return HJ_STOP_HJ;
    }
    if (R_hj < a && a < R_wj && (cir || timeout)) {
        return HJ_STOP_WJ;
    }
    if (cir || timeout) {
        return HJ_STOP_NM;
    }
    return HJ_STOP_UNSET;
}

typedef struct {
    double b_max;
    double tidal_threshold;
    double slow_threshold;
    double xi;
    double epsilon;
    int phase_at_pericentre;
    int early_exit;
    int hybrid_switch;
    int encounter_gr;
    int encounter_tides;
    double time_total;
    int max_steps;
} HJSimConfig;

typedef struct {
    int flux_weighted_sampling;
    double r_p_max_over_a;
    double r_p_max_floor_au;
    double r_p_max_cap_au;
    double m3_mean;
    int allow_exchange;
    int track_obliquity;
    double binary_fraction;
    double binary_a_min_au;
    double binary_a_max_au;
    double binary_q_min;
    double max_hj_period_yr;
    double max_wj_period_yr;
} HJEncounterConfig;

typedef struct {
    int evolving_perturber_imf;
    double ns_retention_fraction;
    double bh_retention_fraction;
    int radial_diffusion;
    double relaxation_time_myr;
    double mass_segregation_strength;
    double cluster_m_avg;
    double lag_max;
    int host_stellar_evolution;
    double rgb_max_radius_au;
    int cluster_escape;
    double evaporation_time_myr;
    double cluster_dissolution_myr;
    double escape_lagrange;
    int segregated_perturber_imf;
    int cluster_tide_secular;
    double cluster_tide_gamma;
} HJEvolutionConfig;

typedef struct {
    int scattering_orbits;
    int enable_zlk;
    int gas_disk_damping;
    double disk_lifetime_myr;
    double disk_tau_e_myr;
    double disk_tau_a_myr;
    double disk_inner_edge_au;
    int planetary_mass_loss;
    double xuv_efficiency;
    double xuv_sat_time_myr;
    double rlof_factor;
    double rlof_timescale_myr;
    double core_mass_msun;
} HJArchConfig;

typedef struct {
    double* e_arr;
    double* a_arr;
    double* r_p_arr;
    const double* r_p0_arr;
    const double* m1_arr;
    double* m1_final_arr;
    const double* m2_arr;
    double* m2_final_arr;
    const double* lagrange_arr;
    double* lagrange_final_arr;
    double* t_arr;
    double* obliquity_arr;
    double* omega_star_arr;
    int32_t* n_exchanges_arr;
    double* comp_a_arr;
    double* comp_e_arr;
    double* comp_inc_arr;
    const double* comp_m_arr;
    int8_t* comp_active_arr;
    int32_t* n_scatterings_arr;
    int8_t* escaped_arr;
    double* escape_time_arr;
    int8_t* stop_code_arr;
    double* stop_time_arr;
    uint64_t* rng_state_arr;
    uint64_t* phase_rng_state_arr;
    const double* R_td_arr;
    const double* R_hj_arr;
    const double* R_wj_arr;
    const int64_t* order_idx;
    int n;
    int* next_pos;
    pthread_mutex_t* lock;
    HJCluster cluster;
    HJIMFParams imf;
    HJTidalParams tidal;
    HJTidalTable table;
    HJEncounterConfig enc;
    HJEvolutionConfig evo;
    HJArchConfig arch;
    HJSimConfig cfg;
} HJFullWorkerArgs;

static inline double hj_draw_perturber_mass(
    uint64_t* rng_s,
    const HJIMFParams* imf,
    const HJEvolutionConfig* evo,
    double lagrange,
    double t_myr
) {
    if (evo->segregated_perturber_imf) {
        double u_comp = hj_rand_u01(rng_s);
        double u_mass = hj_rand_u01(rng_s);
        return hj_sample_segregated_m3(
            u_comp,
            u_mass,
            lagrange,
            t_myr,
            imf,
            evo->cluster_m_avg,
            evo->mass_segregation_strength,
            evo->ns_retention_fraction,
            evo->bh_retention_fraction,
            NULL
        );
    }
    if (!evo->evolving_perturber_imf) {
        return hj_sample_m3(hj_rand_u01(rng_s), imf);
    }
    double m_last = imf->m_min;
    for (int attempt = 0; attempt < 16; attempt++) {
        double m_zams = hj_sample_m3(hj_rand_u01(rng_s), imf);
        int kind = 0;
        double m_now = hj_evolve_perturber_mass(m_zams, t_myr, &kind);
        m_last = m_now;
        if (kind == 2 && hj_rand_u01(rng_s) > evo->ns_retention_fraction) {
            continue;
        }
        if (kind == 3 && hj_rand_u01(rng_s) > evo->bh_retention_fraction) {
            continue;
        }
        return m_now;
    }
    return m_last;
}

static void* hj_full_worker_fn(void* arg) {
    HJFullWorkerArgs* w = (HJFullWorkerArgs*)arg;
    struct reb_simulation* sim = NULL;
    HJHeartbeatCtx hb = {
        0.0,
        w->cfg.early_exit,
        0,
        w->cfg.encounter_gr,
        w->cfg.encounter_tides,
        w->tidal.k_p,
        w->tidal.tau_p * 1.0e6,
        w->tidal.r_p0,
    };

    if (w->cfg.hybrid_switch) {
        sim = reb_simulation_create();
        sim->G = HJ_G;
        sim->integrator = REB_INTEGRATOR_IAS15;
        sim->ri_ias15.epsilon = w->cfg.epsilon;
        sim->ri_ias15.min_dt = 0.0;
        sim->ri_ias15.adaptive_mode = 2;
        sim->extras = &hb;
        if (w->cfg.early_exit) {
            sim->heartbeat = hj_td_heartbeat;
        }
    }

    double b_scale_sq = (w->cfg.b_max / HJ_REFERENCE_B_MAX)
                      * (w->cfg.b_max / HJ_REFERENCE_B_MAX);
    double inv_cbrt_xi = 1.0 / cbrt(w->cfg.xi);

    while (1) {
        int pos;
        pthread_mutex_lock(w->lock);
        pos = *(w->next_pos);
        *(w->next_pos) = pos + 1;
        pthread_mutex_unlock(w->lock);
        if (pos >= w->n) {
            break;
        }

        int64_t i = w->order_idx[pos];
        if (w->stop_code_arr[i] != HJ_STOP_UNSET) {
            continue;
        }

        double t = w->t_arr[i];
        double e = w->e_arr[i];
        double a = w->a_arr[i];
        double r_p = w->r_p_arr[i];
        HJTidalParams local_tidal = w->tidal;
        local_tidal.r_p0 = w->r_p0_arr[i];
        double m1 = w->m1_arr[i];
        double m1_zams = m1;
        int host_is_remnant = 0;
        double m2 = w->m2_arr[i];
        double m2_init = m2;
        double lag = w->lagrange_arr[i];
        double R_td = local_tidal.tidal_inflation
            ? hj_r_td_from_rp(r_p, m1, m2, local_tidal.eta)
            : w->R_td_arr[i];
        double R_hj = w->R_hj_arr[i];
        double R_wj = w->R_wj_arr[i];
        double init_psi = w->obliquity_arr[i];
        double sx = sin(init_psi), sy = 0.0, sz = cos(init_psi);
        double omega_star = w->omega_star_arr[i];
        int32_t n_exchanges = w->n_exchanges_arr[i];
        double comp_a = w->comp_a_arr[i];
        double comp_e = w->comp_e_arr[i];
        double comp_inc = w->comp_inc_arr[i];
        double comp_m = w->comp_m_arr[i];
        int comp_active = (int)w->comp_active_arr[i];
        int32_t n_scatterings = w->n_scatterings_arr[i];
        int escaped = (int)w->escaped_arr[i];
        double escape_time = w->escape_time_arr[i];
        uint64_t rng_s = w->rng_state_arr[i];
        uint64_t phase_s = w->phase_rng_state_arr[i];
        int code = HJ_STOP_UNSET;
        int has_stellar_tides = local_tidal.stellar_tides || local_tidal.coupled_stellar_spin;
        double cos_inc_cl = w->evo.cluster_tide_secular
            ? (2.0 * hj_rand_u01(&rng_s) - 1.0)
            : 1.0;

        double t_evap_escape = 1.0e300;
        if (w->evo.cluster_escape && !escaped) {
            if (w->evo.evaporation_time_myr > 0.0) {
                t_evap_escape = t - w->evo.evaporation_time_myr * log(hj_rand_u01(&rng_s));
            }
            if (w->evo.cluster_dissolution_myr > 0.0
                && w->evo.cluster_dissolution_myr < t_evap_escape) {
                t_evap_escape = w->evo.cluster_dissolution_myr;
            }
        }

        for (int step = 0; step < w->cfg.max_steps; step++) {
            double t_prev = t;
            double new_t;
            double n_tot_cur = 0.0;
            double sigma_rel = 0.0;
            double r_p_max = 0.0;
            double theta_foc = 0.0;
            int will_escape_evap = 0;

            if (escaped) {
                /* System has escaped to the Galactic field: no flybys, only internal physics */
                new_t = w->cfg.time_total;
                if (w->evo.host_stellar_evolution && !host_is_remnant) {
                    double t_rem = hj_ms_lifetime_myr(m1_zams) * 1.12;
                    if (t_rem > t && t_rem < new_t) {
                        new_t = t_rem;
                    }
                }
            } else {
                double n_tot, sigma_v;
                hj_cluster_env(&w->cluster, lag, t, &n_tot, &sigma_v);
                n_tot_cur = n_tot;
                sigma_rel = sigma_v * HJ_SQRT_2;

                double rate;
                if (w->enc.flux_weighted_sampling) {
                    r_p_max = w->enc.r_p_max_over_a * a;
                    if (r_p_max < w->enc.r_p_max_floor_au) r_p_max = w->enc.r_p_max_floor_au;
                    else if (r_p_max > w->enc.r_p_max_cap_au) r_p_max = w->enc.r_p_max_cap_au;
                    double m_tot_mean = m1 + m2 + w->enc.m3_mean;
                    theta_foc = (sigma_rel > 0.0)
                        ? (HJ_G * m_tot_mean / (r_p_max * sigma_rel * sigma_rel))
                        : 0.0;
                    rate = HJ_RATE_COEFF_PER_AU2 * (r_p_max * r_p_max)
                         * n_tot * sigma_rel * (1.0 + theta_foc);
                } else {
                    rate = HJ_ADJUSTED_GAMMA * n_tot * b_scale_sq * sigma_rel;
                }

                double wt = (rate > 0.0)
                    ? (-log(hj_rand_u01(&rng_s)) / rate)
                    : (w->cfg.time_total - t);
                new_t = t + wt;
                if (w->evo.cluster_escape && t_evap_escape <= new_t
                    && t_evap_escape <= w->cfg.time_total) {
                    new_t = t_evap_escape;
                    will_escape_evap = 1;
                }
                if (new_t > w->cfg.time_total) {
                    new_t = w->cfg.time_total;
                }
            }

            if (w->arch.gas_disk_damping && t < w->arch.disk_lifetime_myr && new_t > t) {
                hj_apply_gas_disk(
                    &e,
                    &a,
                    t,
                    new_t,
                    w->arch.disk_lifetime_myr,
                    w->arch.disk_tau_e_myr,
                    w->arch.disk_tau_a_myr,
                    w->arch.disk_inner_edge_au
                );
            }
            if (comp_active && w->arch.enable_zlk && new_t > t) {
                hj_apply_zlk_secular(
                    &e, a, m1, comp_a, comp_e, comp_m, comp_inc, new_t - t
                );
            }
            if (!escaped && w->evo.cluster_tide_secular && new_t > t) {
                hj_apply_cluster_tide_secular(
                    &e, a, m1, n_tot_cur, w->evo.cluster_m_avg,
                    cos_inc_cl, w->evo.cluster_tide_gamma, new_t - t
                );
            }

            int tidal_td = 0;
            double psi_cur = 0.0;
            if (local_tidal.coupled_stellar_spin) {
                double sz_c = sz < -1.0 ? -1.0 : (sz > 1.0 ? 1.0 : sz);
                psi_cur = acos(sz_c);
            }
            double dt_used = hj_apply_tidal(
                &e, &a, &r_p, &omega_star, &psi_cur,
                m1, m2, new_t - t, &local_tidal, &w->table, &tidal_td
            );
            if (local_tidal.coupled_stellar_spin) {
                double sin_old = sqrt(sx * sx + sy * sy);
                double sin_new = sin(psi_cur);
                double cos_new = cos(psi_cur);
                if (sin_old > 1.0e-15) {
                    double scale = sin_new / sin_old;
                    sx *= scale;
                    sy *= scale;
                    sz = cos_new;
                } else {
                    sx = sin_new;
                    sy = 0.0;
                    sz = cos_new;
                }
            }
            t = tidal_td ? (t + dt_used) : new_t;
            if (w->arch.planetary_mass_loss && !tidal_td && t > t_prev) {
                hj_apply_planetary_mass_loss(
                    &m2,
                    &r_p,
                    local_tidal.r_p0,
                    m2_init,
                    m1,
                    a,
                    e,
                    local_tidal.eta,
                    t_prev,
                    t,
                    w->arch.xuv_efficiency,
                    w->arch.xuv_sat_time_myr,
                    w->arch.rlof_factor,
                    w->arch.rlof_timescale_myr,
                    w->arch.core_mass_msun
                );
                R_td = hj_r_td_from_rp(r_p, m1, m2, local_tidal.eta);
            } else if (w->tidal.tidal_inflation) {
                R_td = hj_r_td_from_rp(r_p, m1, m2, w->tidal.eta);
            }

            if (!escaped && w->evo.radial_diffusion && t > t_prev) {
                double n_diff, unused_diff;
                hj_rand_normal_pair(&rng_s, &n_diff, &unused_diff);
                int diff_escaped = 0;
                lag = hj_diffuse_lagrange(
                    lag,
                    t - t_prev,
                    m1,
                    w->evo.cluster_m_avg,
                    w->evo.relaxation_time_myr,
                    w->evo.mass_segregation_strength,
                    w->evo.lag_max,
                    n_diff,
                    w->evo.cluster_escape,
                    w->evo.escape_lagrange,
                    &diff_escaped
                );
                if (diff_escaped) {
                    escaped = 1;
                    escape_time = t;
                }
            }
            if (will_escape_evap && !escaped && !tidal_td) {
                escaped = 1;
                escape_time = t;
            }

            if (w->evo.host_stellar_evolution && !tidal_td) {
                double m1_now, r_star_now, r_rgb_peak;
                int is_rem_now = 0;
                hj_host_star_state(
                    m1_zams, t, w->tidal.stellar_radius_exp,
                    w->evo.rgb_max_radius_au,
                    &m1_now, &r_star_now, &r_rgb_peak, &is_rem_now
                );
                if (!host_is_remnant && is_rem_now) {
                    /* Check peak RGB engulfment before adiabatic envelope loss */
                    if (a * (1.0 - e) < r_rgb_peak) {
                        code = HJ_STOP_TD;
                        break;
                    }
                    a *= (m1 / m1_now);
                    m1 = m1_now;
                    host_is_remnant = 1;
                    R_td = hj_r_td_from_rp(r_p, m1, m2, w->tidal.eta);
                    double m12_rem = m1 + m2;
                    R_hj = cbrt(w->enc.max_hj_period_yr * w->enc.max_hj_period_yr * m12_rem);
                    R_wj = cbrt(w->enc.max_wj_period_yr * w->enc.max_wj_period_yr * m12_rem);
                } else if (a * (1.0 - e) < r_star_now) {
                    code = HJ_STOP_TD;
                    break;
                }
            }

            if (tidal_td) {
                code = HJ_STOP_TD;
                break;
            }
            int keep_after_cir = has_stellar_tides
                || w->arch.planetary_mass_loss
                || (w->arch.gas_disk_damping && t < w->arch.disk_lifetime_myr);
            code = hj_classify_stop(
                e, a, t, R_td, R_hj, R_wj, w->cfg.time_total,
                w->tidal.e_floor, keep_after_cir
            );
            if (code != HJ_STOP_UNSET) {
                break;
            }
            if (escaped) {
                continue;
            }

            double v_inf, b, lan, aop, inc, m3;
            int is_binary = 0;
            double m3a = 0.0, m3b = 0.0, a_bin = 0.0, e_bin = 0.0;
            double lan_b = 0.0, aop_b = 0.0, inc_b = 0.0, M_b = 0.0;

            if (w->enc.flux_weighted_sampling) {
                double u_mix = hj_rand_u01(&rng_s);
                double s_v;
                if (u_mix < theta_foc / (1.0 + theta_foc)) {
                    s_v = -log(hj_rand_u01(&rng_s));
                } else {
                    s_v = -log(hj_rand_u01(&rng_s) * hj_rand_u01(&rng_s));
                }
                v_inf = sigma_rel * sqrt(2.0 * s_v);
                lan = hj_rand_u01(&rng_s) * HJ_TWO_PI;
                aop = hj_rand_u01(&rng_s) * HJ_TWO_PI;
                inc = acos(1.0 - 2.0 * hj_rand_u01(&rng_s));
                m3 = hj_draw_perturber_mass(&rng_s, &w->imf, &w->evo, lag, t);
                if (w->enc.binary_fraction > 0.0 && hj_rand_u01(&rng_s) < w->enc.binary_fraction) {
                    is_binary = 1;
                    m3a = m3;
                    double q_bin = w->enc.binary_q_min
                                 + (1.0 - w->enc.binary_q_min) * hj_rand_u01(&rng_s);
                    m3b = m3a * q_bin;
                    m3 = m3a + m3b;
                    a_bin = w->enc.binary_a_min_au
                          * pow(w->enc.binary_a_max_au / w->enc.binary_a_min_au, hj_rand_u01(&rng_s));
                    e_bin = 0.95 * sqrt(hj_rand_u01(&rng_s));
                    lan_b = hj_rand_u01(&rng_s) * HJ_TWO_PI;
                    aop_b = hj_rand_u01(&rng_s) * HJ_TWO_PI;
                    inc_b = acos(1.0 - 2.0 * hj_rand_u01(&rng_s));
                    M_b = (2.0 * hj_rand_u01(&rng_s) - 1.0) * M_PI;
                }
                double m_tot_cur = m1 + m2 + m3;
                double b_max_eff = r_p_max * sqrt(
                    1.0 + 2.0 * HJ_G * m_tot_cur / (r_p_max * v_inf * v_inf)
                );
                b = b_max_eff * sqrt(hj_rand_u01(&rng_s));
            } else {
                double nx, ny, nz, unused;
                hj_rand_normal_pair(&rng_s, &nx, &ny);
                hj_rand_normal_pair(&rng_s, &nz, &unused);
                v_inf = sqrt(nx * nx + ny * ny + nz * nz) * sigma_rel;
                b = w->cfg.b_max * sqrt(hj_rand_u01(&rng_s));
                lan = hj_rand_u01(&rng_s) * HJ_TWO_PI;
                aop = hj_rand_u01(&rng_s) * HJ_TWO_PI;
                inc = acos(1.0 - 2.0 * hj_rand_u01(&rng_s));
                m3 = hj_draw_perturber_mass(&rng_s, &w->imf, &w->evo, lag, t);
                if (w->enc.binary_fraction > 0.0 && hj_rand_u01(&rng_s) < w->enc.binary_fraction) {
                    is_binary = 1;
                    m3a = m3;
                    double q_bin = w->enc.binary_q_min
                                 + (1.0 - w->enc.binary_q_min) * hj_rand_u01(&rng_s);
                    m3b = m3a * q_bin;
                    m3 = m3a + m3b;
                    a_bin = w->enc.binary_a_min_au
                          * pow(w->enc.binary_a_max_au / w->enc.binary_a_min_au, hj_rand_u01(&rng_s));
                    e_bin = 0.95 * sqrt(hj_rand_u01(&rng_s));
                    lan_b = hj_rand_u01(&rng_s) * HJ_TWO_PI;
                    aop_b = hj_rand_u01(&rng_s) * HJ_TWO_PI;
                    inc_b = acos(1.0 - 2.0 * hj_rand_u01(&rng_s));
                    M_b = (2.0 * hj_rand_u01(&rng_s) - 1.0) * M_PI;
                }
            }

            HJEncounterKinematics k = hj_encounter_kinematics(
                v_inf, b, a, m1, m2, m3, inv_cbrt_xi,
                w->cfg.tidal_threshold, w->cfg.slow_threshold
            );
            int analytic_ok = k.valid && (!is_binary || (k.r_p / a_bin > w->cfg.tidal_threshold));

            if (analytic_ok || !w->cfg.hybrid_switch) {
                if (w->enc.track_obliquity) {
                    hj_analytic_quadrupole_tilt(
                        e, a, m1, m2, m3, k.m_tot, k.e_pert, k.r_p,
                        lan, inc, aop, &sx, &sy, &sz
                    );
                }
                e += hj_analytic_encounter_de(
                    e, a, m1, m2, m3, k.m_tot, k.e_pert, k.r_p, lan, inc, aop
                );
            } else {
                double mean_anom = (2.0 * hj_rand_u01(&phase_s) - 1.0) * M_PI;
                double de, da;
                int exchanged = 0;
                double new_m1 = m1;
                hb.r_p = r_p;
                if (is_binary && (k.r_p / a_bin <= w->cfg.tidal_threshold)) {
                    hj_run_rebound_binary_encounter(
                        sim,
                        &hb,
                        k.a_pert,
                        k.e_pert,
                        k.theta_crit,
                        k.half_t,
                        lan,
                        inc,
                        aop,
                        e,
                        a,
                        m1,
                        m2,
                        m3a,
                        m3b,
                        a_bin,
                        e_bin,
                        lan_b,
                        inc_b,
                        aop_b,
                        M_b,
                        mean_anom,
                        R_td,
                        w->cfg.epsilon,
                        w->cfg.phase_at_pericentre,
                        w->cfg.early_exit,
                        w->enc.allow_exchange,
                        w->enc.track_obliquity,
                        &sx,
                        &sy,
                        &sz,
                        &de,
                        &da,
                        &exchanged,
                        &new_m1
                    );
                } else if (comp_active) {
                    double comp_lan = hj_rand_u01(&phase_s) * HJ_TWO_PI;
                    double comp_aop = hj_rand_u01(&phase_s) * HJ_TWO_PI;
                    double comp_M = (2.0 * hj_rand_u01(&phase_s) - 1.0) * M_PI;
                    hj_run_rebound_two_planet_encounter(
                        sim,
                        &hb,
                        k.a_pert,
                        k.e_pert,
                        k.theta_crit,
                        k.half_t,
                        lan,
                        inc,
                        aop,
                        e,
                        a,
                        m1,
                        m2,
                        m3,
                        &comp_a,
                        &comp_e,
                        &comp_inc,
                        comp_m,
                        comp_lan,
                        comp_aop,
                        comp_M,
                        &comp_active,
                        mean_anom,
                        R_td,
                        w->cfg.epsilon,
                        w->cfg.phase_at_pericentre,
                        w->cfg.early_exit,
                        w->enc.allow_exchange,
                        w->enc.track_obliquity,
                        &sx,
                        &sy,
                        &sz,
                        &de,
                        &da,
                        &exchanged,
                        &new_m1
                    );
                } else {
                    hj_run_rebound_encounter(
                        sim,
                        &hb,
                        k.a_pert,
                        k.e_pert,
                        k.theta_crit,
                        k.half_t,
                        lan,
                        inc,
                        aop,
                        e,
                        a,
                        m1,
                        m2,
                        m3,
                        mean_anom,
                        R_td,
                        w->cfg.epsilon,
                        w->cfg.phase_at_pericentre,
                        w->cfg.early_exit,
                        w->enc.allow_exchange,
                        w->enc.track_obliquity,
                        &sx,
                        &sy,
                        &sz,
                        &de,
                        &da,
                        &exchanged,
                        &new_m1
                    );
                }
                e += de;
                a += da;
                if (exchanged) {
                    m1 = new_m1;
                    m1_zams = new_m1;
                    host_is_remnant = 0;
                    comp_active = 0;
                    n_exchanges++;
                    R_td = hj_r_td_from_rp(r_p, m1, m2, local_tidal.eta);
                    double m12_new = m1 + m2;
                    R_hj = cbrt(w->enc.max_hj_period_yr * w->enc.max_hj_period_yr * m12_new);
                    R_wj = cbrt(w->enc.max_wj_period_yr * w->enc.max_wj_period_yr * m12_new);
                    if (w->enc.track_obliquity) {
                        sz = 1.0 - 2.0 * hj_rand_u01(&rng_s);
                        double sin_t = sqrt(fmax(0.0, 1.0 - sz * sz));
                        double phi_s = hj_rand_u01(&rng_s) * HJ_TWO_PI;
                        sx = sin_t * cos(phi_s);
                        sy = sin_t * sin(phi_s);
                    }
                }
            }

            /* Flyby-triggered Hill instability -> 3-body planet-planet scattering */
            if (comp_active && w->cfg.hybrid_switch && e < 1.0 && a > 0.0
                && hj_hill_unstable(a, e, m2, comp_a, comp_e, comp_m, m1)) {
                double s_lan = hj_rand_u01(&phase_s) * HJ_TWO_PI;
                double s_aop = hj_rand_u01(&phase_s) * HJ_TWO_PI;
                double s_Mc = (2.0 * hj_rand_u01(&phase_s) - 1.0) * M_PI;
                double s_Min = (2.0 * hj_rand_u01(&phase_s) - 1.0) * M_PI;
                hb.r_p = r_p;
                hj_run_planet_scattering(
                    sim, &hb, &e, &a, m1, m2,
                    &comp_a, &comp_e, &comp_inc, comp_m,
                    s_lan, s_aop, s_Mc, s_Min, &comp_active,
                    R_td, w->cfg.epsilon, w->cfg.early_exit,
                    w->arch.scattering_orbits, w->enc.track_obliquity,
                    &sx, &sy, &sz
                );
                n_scatterings++;
            }

            int keep_after_cir_post = has_stellar_tides
                || w->arch.planetary_mass_loss
                || (w->arch.gas_disk_damping && t < w->arch.disk_lifetime_myr);
            code = hj_classify_stop(
                e, a, t, R_td, R_hj, R_wj, w->cfg.time_total,
                local_tidal.e_floor, keep_after_cir_post
            );
            if (code != HJ_STOP_UNSET) {
                break;
            }
        }

        w->t_arr[i] = t;
        w->e_arr[i] = e;
        w->a_arr[i] = a;
        w->r_p_arr[i] = r_p;
        w->m1_final_arr[i] = m1;
        w->m2_final_arr[i] = m2;
        w->lagrange_final_arr[i] = lag;
        if (w->enc.track_obliquity || local_tidal.coupled_stellar_spin) {
            double sz_c = sz < -1.0 ? -1.0 : (sz > 1.0 ? 1.0 : sz);
            w->obliquity_arr[i] = acos(sz_c);
        }
        w->omega_star_arr[i] = omega_star;
        w->n_exchanges_arr[i] = n_exchanges;
        w->comp_a_arr[i] = comp_a;
        w->comp_e_arr[i] = comp_e;
        w->comp_inc_arr[i] = comp_inc;
        w->comp_active_arr[i] = (int8_t)comp_active;
        w->n_scatterings_arr[i] = n_scatterings;
        w->escaped_arr[i] = (int8_t)escaped;
        w->escape_time_arr[i] = escape_time;
        w->stop_code_arr[i] = (int8_t)code;
        w->stop_time_arr[i] = t;
        w->rng_state_arr[i] = rng_s;
        w->phase_rng_state_arr[i] = phase_s;
    }

    if (sim) {
        reb_simulation_free(sim);
    }
    return NULL;
}

static inline HJTidalParams hj_unpack_tidal_vec(const double* v) {
    HJTidalParams tp = {
        .k_p = v[0],
        .tau_p = v[1],
        .r_p0 = v[2],
        .e_floor = v[3],
        .eta = v[4],
        .chaotic_tides = (int)v[5],
        .fmode_omega_tilde = v[6],
        .fmode_overlap_q = v[7],
        .chaotic_threshold = v[8],
        .tidal_inflation = (int)v[9],
        .inflation_efficiency = v[10],
        .cooling_time_myr = v[11],
        .binding_kappa = v[12],
        .max_radius_factor = v[13],
        .stellar_tides = (int)v[14],
        .stellar_q_prime = v[15],
        .stellar_radius_exp = v[16],
        .coupled_stellar_spin = (int)v[17],
        .magnetic_braking_alpha = v[18],
        .kraft_mass_msun = v[19],
        .hot_star_q_prime = v[20],
        .stellar_gyration = v[21],
    };
    return tp;
}

static inline HJEncounterConfig hj_unpack_enc_vec(const double* v) {
    HJEncounterConfig ec = {
        .flux_weighted_sampling = (int)v[0],
        .r_p_max_over_a = v[1],
        .r_p_max_floor_au = v[2],
        .r_p_max_cap_au = v[3],
        .m3_mean = v[4],
        .allow_exchange = (int)v[5],
        .track_obliquity = (int)v[6],
        .binary_fraction = v[7],
        .binary_a_min_au = v[8],
        .binary_a_max_au = v[9],
        .binary_q_min = v[10],
        .max_hj_period_yr = v[11],
        .max_wj_period_yr = v[12],
    };
    return ec;
}

static inline HJEvolutionConfig hj_unpack_evo_vec(const double* v) {
    HJEvolutionConfig ev = {
        .evolving_perturber_imf = (int)v[0],
        .ns_retention_fraction = v[1],
        .bh_retention_fraction = v[2],
        .radial_diffusion = (int)v[3],
        .relaxation_time_myr = v[4],
        .mass_segregation_strength = v[5],
        .cluster_m_avg = v[6],
        .lag_max = v[7],
        .host_stellar_evolution = (int)v[8],
        .rgb_max_radius_au = v[9],
        .cluster_escape = (int)v[10],
        .evaporation_time_myr = v[11],
        .cluster_dissolution_myr = v[12],
        .escape_lagrange = v[13],
        .segregated_perturber_imf = (int)v[14],
        .cluster_tide_secular = (int)v[15],
        .cluster_tide_gamma = v[16],
    };
    return ev;
}

static inline HJArchConfig hj_unpack_arch_vec(const double* v) {
    HJArchConfig ar = {
        .scattering_orbits = (int)v[0],
        .enable_zlk = (int)v[1],
        .gas_disk_damping = (int)v[2],
        .disk_lifetime_myr = v[3],
        .disk_tau_e_myr = v[4],
        .disk_tau_a_myr = v[5],
        .disk_inner_edge_au = v[6],
        .planetary_mass_loss = (int)v[7],
        .xuv_efficiency = v[8],
        .xuv_sat_time_myr = v[9],
        .rlof_factor = v[10],
        .rlof_timescale_myr = v[11],
        .core_mass_msun = v[12],
    };
    return ar;
}

void hj_run_full_simulation(
    double* e_arr,
    double* a_arr,
    double* r_p_arr,
    const double* r_p0_arr,
    const double* m1_arr,
    double* m1_final_arr,
    const double* m2_arr,
    double* m2_final_arr,
    const double* lagrange_arr,
    double* lagrange_final_arr,
    double* t_arr,
    double* obliquity_arr,
    double* omega_star_arr,
    int32_t* n_exchanges_arr,
    double* comp_a_arr,
    double* comp_e_arr,
    double* comp_inc_arr,
    const double* comp_m_arr,
    int8_t* comp_active_arr,
    int32_t* n_scatterings_arr,
    int8_t* escaped_arr,
    double* escape_time_arr,
    int8_t* stop_code_arr,
    double* stop_time_arr,
    uint64_t* rng_state_arr,
    uint64_t* phase_rng_state_arr,
    const double* R_td_arr,
    const double* R_hj_arr,
    const double* R_wj_arr,
    const int64_t* order_idx,
    int n,
    int cluster_kind,
    const double* cluster_vec,
    int tab_n_lag,
    int tab_n_t,
    double tab_lag_min,
    double tab_inv_dlag,
    double tab_t_min,
    double tab_inv_dt,
    const double* tab_n_tot_grid,
    const double* tab_sigma_v_grid,
    const double* imf_vec,
    const double* tidal_vec,
    const double* enc_vec,
    const double* evo_vec,
    const double* arch_vec,
    double u_min,
    double u_max,
    double du,
    double z_max,
    const double* F_vals,
    const double* Fp_vals,
    const double* u_inv_guess,
    int n_pts,
    double b_max,
    double tidal_thresh,
    double slow_thresh,
    double xi,
    double epsilon,
    int phase_at_pericentre,
    int early_exit,
    int hybrid_switch,
    int encounter_gr,
    int encounter_tides,
    double time_total,
    int max_steps,
    int n_threads
) {
    if (n <= 0) return;
    if (n_threads < 1) n_threads = 1;
    if (n_threads > n) n_threads = n;

    int next_pos = 0;
    pthread_mutex_t lock;
    pthread_mutex_init(&lock, NULL);

    int is_plummer = (cluster_kind == HJ_CLUSTER_PLUMMER && cluster_vec != NULL);
    int is_dehnen = (cluster_kind == HJ_CLUSTER_DEHNEN && cluster_vec != NULL);

    HJFullWorkerArgs args = {
        .e_arr = e_arr,
        .a_arr = a_arr,
        .r_p_arr = r_p_arr,
        .r_p0_arr = r_p0_arr,
        .m1_arr = m1_arr,
        .m1_final_arr = m1_final_arr,
        .m2_arr = m2_arr,
        .m2_final_arr = m2_final_arr,
        .lagrange_arr = lagrange_arr,
        .lagrange_final_arr = lagrange_final_arr,
        .t_arr = t_arr,
        .obliquity_arr = obliquity_arr,
        .omega_star_arr = omega_star_arr,
        .n_exchanges_arr = n_exchanges_arr,
        .comp_a_arr = comp_a_arr,
        .comp_e_arr = comp_e_arr,
        .comp_inc_arr = comp_inc_arr,
        .comp_m_arr = comp_m_arr,
        .comp_active_arr = comp_active_arr,
        .n_scatterings_arr = n_scatterings_arr,
        .escaped_arr = escaped_arr,
        .escape_time_arr = escape_time_arr,
        .stop_code_arr = stop_code_arr,
        .stop_time_arr = stop_time_arr,
        .rng_state_arr = rng_state_arr,
        .phase_rng_state_arr = phase_rng_state_arr,
        .R_td_arr = R_td_arr,
        .R_hj_arr = R_hj_arr,
        .R_wj_arr = R_wj_arr,
        .order_idx = order_idx,
        .n = n,
        .next_pos = &next_pos,
        .lock = &lock,
        .cluster = {
            .kind = (HJClusterKind)cluster_kind,
            .plummer = {
                is_plummer ? cluster_vec[0] : 0.0,
                is_plummer ? cluster_vec[1] : 0.0,
                is_plummer ? cluster_vec[2] : 0.0,
                is_plummer ? cluster_vec[3] : 0.0,
                is_plummer ? cluster_vec[4] : 0.0,
                is_plummer ? cluster_vec[5] : 0.0,
                is_plummer ? cluster_vec[6] : 0.0,
            },
            .dehnen = {
                is_dehnen ? cluster_vec[0] : 0.0,
                is_dehnen ? cluster_vec[1] : 0.0,
                is_dehnen ? cluster_vec[2] : 0.0,
                is_dehnen ? cluster_vec[3] : 0.0,
                is_dehnen ? cluster_vec[4] : 0.0,
                is_dehnen ? cluster_vec[5] : 0.0,
                is_dehnen ? cluster_vec[6] : 0.0,
                is_dehnen ? cluster_vec[7] : 0.0,
            },
            .tab = {
                tab_n_lag, tab_n_t, tab_lag_min, tab_inv_dlag,
                tab_t_min, tab_inv_dt, tab_n_tot_grid, tab_sigma_v_grid,
            },
        },
        .imf = {
            imf_vec[0], imf_vec[1], imf_vec[2], imf_vec[3], imf_vec[4],
            imf_vec[5], imf_vec[6], imf_vec[7], imf_vec[8], imf_vec[9],
        },
        .tidal = hj_unpack_tidal_vec(tidal_vec),
        .table = {
            u_min, u_max, du, 1.0 / du, z_max, F_vals, Fp_vals, u_inv_guess, n_pts,
        },
        .enc = hj_unpack_enc_vec(enc_vec),
        .evo = hj_unpack_evo_vec(evo_vec),
        .arch = hj_unpack_arch_vec(arch_vec),
        .cfg = {
            b_max, tidal_thresh, slow_thresh, xi, epsilon,
            phase_at_pericentre, early_exit, hybrid_switch,
            encounter_gr, encounter_tides, time_total, max_steps,
        },
    };

    if (n_threads == 1) {
        hj_full_worker_fn(&args);
    } else {
        pthread_t* threads = (pthread_t*)malloc(sizeof(pthread_t) * (size_t)n_threads);
        if (!threads) {
            hj_full_worker_fn(&args);
        } else {
            for (int t = 0; t < n_threads; t++) {
                pthread_create(&threads[t], NULL, hj_full_worker_fn, &args);
            }
            for (int t = 0; t < n_threads; t++) {
                pthread_join(threads[t], NULL);
            }
            free(threads);
        }
    }

    pthread_mutex_destroy(&lock);
}

/* -------------------------------------------------------------------------
 * Direct single-call entry points exposing production C physics to Python
 * (used by hj.validation and unit tests so they exercise the actual C code)
 * ------------------------------------------------------------------------- */

double hj_solve_kepler_c(double mean_anom, double e) {
    return hj_solve_kepler(mean_anom, e);
}

double hj_sample_m3_c(double u, const double* imf_vec) {
    HJIMFParams imf = {
        imf_vec[0], imf_vec[1], imf_vec[2], imf_vec[3], imf_vec[4],
        imf_vec[5], imf_vec[6], imf_vec[7], imf_vec[8], imf_vec[9],
    };
    return hj_sample_m3(u, &imf);
}

double hj_evolve_perturber_mass_c(double m_zams, double t_myr, int* out_kind) {
    return hj_evolve_perturber_mass(m_zams, t_myr, out_kind);
}

double hj_sample_segregated_m3_c(
    double u_comp,
    double u_mass,
    double lagrange,
    double t_myr,
    const double* imf_vec,
    double m_avg,
    double beta_seg,
    double ns_ret,
    double bh_ret,
    int* out_kind
) {
    HJIMFParams imf = {
        imf_vec[0], imf_vec[1], imf_vec[2], imf_vec[3], imf_vec[4],
        imf_vec[5], imf_vec[6], imf_vec[7], imf_vec[8], imf_vec[9],
    };
    return hj_sample_segregated_m3(
        u_comp, u_mass, lagrange, t_myr, &imf, m_avg, beta_seg, ns_ret, bh_ret, out_kind
    );
}

double hj_apply_cluster_tide_c(
    double e,
    double a,
    double m1,
    double n_tot,
    double m_avg,
    double cos_inc_cl,
    double gamma_tide,
    double dt_myr
) {
    hj_apply_cluster_tide_secular(
        &e, a, m1, n_tot, m_avg, cos_inc_cl, gamma_tide, dt_myr
    );
    return e;
}

void hj_apply_gas_disk_c(
    double e,
    double a,
    double t0,
    double t1,
    double t_disk,
    double tau_e_myr,
    double tau_a_myr,
    double a_inner_au,
    double* out_e,
    double* out_a
) {
    hj_apply_gas_disk(&e, &a, t0, t1, t_disk, tau_e_myr, tau_a_myr, a_inner_au);
    *out_e = e;
    *out_a = a;
}

void hj_apply_planetary_mass_loss_c(
    double m2,
    double r_p,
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
    double m_core,
    double* out_m2,
    double* out_rp
) {
    hj_apply_planetary_mass_loss(
        &m2, &r_p, r_p0, m2_init, m1, a, e, eta, t0, t1,
        xuv_eff, t_sat_myr, rlof_factor, tau_rlof_myr, m_core
    );
    *out_m2 = m2;
    *out_rp = r_p;
}

double hj_apply_zlk_c(
    double e,
    double a,
    double m1,
    double a_c,
    double e_c,
    double m_c,
    double inc_mut,
    double dt_myr
) {
    hj_apply_zlk_secular(&e, a, m1, a_c, e_c, m_c, inc_mut, dt_myr);
    return e;
}

void hj_apply_tidal_c(
    double e,
    double a,
    double m1,
    double m2,
    double dt_total,
    double k_p,
    double tau_p,
    double r_p,
    double e_floor,
    double u_min,
    double u_max,
    double du,
    double z_max,
    const double* F_vals,
    const double* Fp_vals,
    const double* u_inv_guess,
    int n_pts,
    double* out_e,
    double* out_a
) {
    HJTidalParams tp = {0};
    tp.k_p = k_p;
    tp.tau_p = tau_p;
    tp.r_p0 = r_p;
    tp.e_floor = e_floor;
    tp.eta = 2.7;
    HJTidalTable tbl = {
        u_min, u_max, du, 1.0 / du, z_max, F_vals, Fp_vals, u_inv_guess, n_pts,
    };
    hj_apply_tidal_exact_eq(&e, &a, m1, m2, dt_total, &tp, &tbl);
    *out_e = e;
    *out_a = a;
}

void hj_apply_tidal_extended_c(
    double e,
    double a,
    double r_p,
    double omega_star,
    double psi,
    double m1,
    double m2,
    double dt_total,
    const double* tidal_vec,
    double u_min,
    double u_max,
    double du,
    double z_max,
    const double* F_vals,
    const double* Fp_vals,
    const double* u_inv_guess,
    int n_pts,
    double* out_e,
    double* out_a,
    double* out_rp,
    double* out_omega,
    double* out_psi,
    double* out_dt_used,
    int* out_hit_td
) {
    HJTidalParams tp = hj_unpack_tidal_vec(tidal_vec);
    HJTidalTable tbl = {
        u_min, u_max, du, 1.0 / du, z_max, F_vals, Fp_vals, u_inv_guess, n_pts,
    };
    int hit_td = 0;
    double dt_used = hj_apply_tidal(
        &e, &a, &r_p, &omega_star, &psi, m1, m2, dt_total, &tp, &tbl, &hit_td
    );
    *out_e = e;
    *out_a = a;
    *out_rp = r_p;
    *out_omega = omega_star;
    *out_psi = psi;
    *out_dt_used = dt_used;
    *out_hit_td = hit_td;
}

static void hj_copy_state(const struct reb_simulation* sim, double* out18) {
    for (int i = 0; i < 3; i++) {
        out18[3 * i + 0] = sim->particles[i].x;
        out18[3 * i + 1] = sim->particles[i].y;
        out18[3 * i + 2] = sim->particles[i].z;
        out18[9 + 3 * i + 0] = sim->particles[i].vx;
        out18[9 + 3 * i + 1] = sim->particles[i].vy;
        out18[9 + 3 * i + 2] = sim->particles[i].vz;
    }
}

void hj_eval_encounter_c(
    double v_inf,
    double b,
    double lan,
    double inc,
    double aop,
    double e,
    double a,
    double m1,
    double m2,
    double m3,
    double mean_anom,
    double xi,
    double default_xi,
    double epsilon,
    double tidal_threshold,
    double slow_threshold,
    int phase_at_pericentre,
    int do_integrate,
    int encounter_gr,
    int encounter_tides,
    double k_p,
    double tau_p,
    double r_p,
    double* out_init18,
    double* out_final18,
    double* out_scalars
) {
    /* out_scalars[12]:
     * [0]=duration, [1]=base_duration, [2]=r_p, [3]=analytic_valid,
     * [4]=analytic_de, [5]=init_M, [6]=init_n, [7]=final_e, [8]=final_a,
     * [9]=perturber_bound, [10]=analytic_obliquity, [11]=nbody_obliquity
     */
    HJEncounterKinematics k = hj_encounter_kinematics(
        v_inf, b, a, m1, m2, m3, 1.0 / cbrt(xi), tidal_threshold, slow_threshold
    );
    HJEncounterKinematics k_def = hj_encounter_kinematics(
        v_inf, b, a, m1, m2, m3, 1.0 / cbrt(default_xi), tidal_threshold, slow_threshold
    );
    double analytic_de = hj_analytic_encounter_de(
        e, a, m1, m2, m3, k_def.m_tot, k_def.e_pert, k_def.r_p, lan, inc, aop
    );
    double asx = 0.0, asy = 0.0, asz = 1.0;
    hj_analytic_quadrupole_tilt(
        e, a, m1, m2, m3, k_def.m_tot, k_def.e_pert, k_def.r_p,
        lan, inc, aop, &asx, &asy, &asz
    );
    double asz_c = asz < -1.0 ? -1.0 : (asz > 1.0 ? 1.0 : asz);

    out_scalars[0] = 2.0 * k.half_t;
    out_scalars[1] = 2.0 * k_def.half_t;
    out_scalars[2] = k.r_p;
    out_scalars[3] = (double)k_def.valid;
    out_scalars[4] = analytic_de;
    out_scalars[5] = 0.0;
    out_scalars[6] = 0.0;
    out_scalars[7] = e;
    out_scalars[8] = a;
    out_scalars[9] = 0.0;
    out_scalars[10] = acos(asz_c);
    out_scalars[11] = 0.0;

    if (!out_init18 && !do_integrate) {
        return;
    }

    struct reb_simulation* sim = reb_simulation_create();
    sim->G = HJ_G;
    sim->integrator = REB_INTEGRATOR_IAS15;
    HJHeartbeatCtx hb = {
        0.0, 0, 0, encounter_gr, encounter_tides, k_p, tau_p * 1.0e6, r_p
    };
    sim->extras = &hb;
    hj_setup_rebound_encounter(
        sim, &hb, k.a_pert, k.e_pert, k.theta_crit, k.half_t,
        lan, inc, aop, e, a, m1, m2, m3, mean_anom,
        0.0, epsilon, phase_at_pericentre, 0
    );
    struct reb_orbit orb0 = reb_orbit_from_particle(
        HJ_G, sim->particles[1], sim->particles[0]
    );
    out_scalars[5] = orb0.M;
    out_scalars[6] = orb0.n;
    if (out_init18) {
        hj_copy_state(sim, out_init18);
    }
    if (do_integrate) {
        reb_simulation_integrate(sim, 2.0 * k.half_t);
        if (out_final18) {
            hj_copy_state(sim, out_final18);
        }
        struct reb_orbit orb1 = reb_orbit_from_particle(
            HJ_G, sim->particles[1], sim->particles[0]
        );
        struct reb_orbit other = reb_orbit_from_particle(
            HJ_G, sim->particles[1], sim->particles[2]
        );
        double nsx = 0.0, nsy = 0.0, nsz = 1.0;
        hj_project_spin_to_rebound_orbit(
            &sim->particles[0], &sim->particles[1], &nsx, &nsy, &nsz
        );
        double nsz_c = nsz < -1.0 ? -1.0 : (nsz > 1.0 ? 1.0 : nsz);
        out_scalars[7] = orb1.e;
        out_scalars[8] = orb1.a;
        out_scalars[9] = (other.a > 0.0 && other.e < 1.0) ? 1.0 : 0.0;
        out_scalars[11] = acos(nsz_c);
    }
    reb_simulation_free(sim);
}

void hj_eval_binary_encounter_c(
    double v_inf,
    double b,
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
    double xi,
    double epsilon,
    double tidal_threshold,
    double slow_threshold,
    int phase_at_pericentre,
    int allow_exchange,
    double* out_scalars
) {
    /* out_scalars[6]: [0]=duration, [1]=r_p, [2]=final_e, [3]=final_a, [4]=exchanged, [5]=new_m1 */
    double m3 = m3a + m3b;
    HJEncounterKinematics k = hj_encounter_kinematics(
        v_inf, b, a, m1, m2, m3, 1.0 / cbrt(xi), tidal_threshold, slow_threshold
    );
    struct reb_simulation* sim = reb_simulation_create();
    sim->G = HJ_G;
    sim->integrator = REB_INTEGRATOR_IAS15;
    HJHeartbeatCtx hb = {0};
    sim->extras = &hb;
    double de = 0.0, da = 0.0, new_m1 = m1;
    int exchanged = 0;
    hj_run_rebound_binary_encounter(
        sim, &hb, k.a_pert, k.e_pert, k.theta_crit, k.half_t,
        lan, inc, aop, e, a, m1, m2, m3a, m3b,
        a_bin, e_bin, lan_b, inc_b, aop_b, mean_anom_b,
        mean_anom, 0.0, epsilon, phase_at_pericentre, 0,
        allow_exchange, 0, NULL, NULL, NULL,
        &de, &da, &exchanged, &new_m1
    );
    reb_simulation_free(sim);
    out_scalars[0] = 2.0 * k.half_t;
    out_scalars[1] = k.r_p;
    out_scalars[2] = e + de;
    out_scalars[3] = a + da;
    out_scalars[4] = (double)exchanged;
    out_scalars[5] = new_m1;
}
