from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from hj import (
    ExperimentConfig,
    NumericalSettings,
    PlanetConfig,
    StoppingConfig,
    TidalConfig,
    engine,
    evolve,
    simulate_experiment,
)
from hj.sampling import sample_initial_conditions
from hj.types import STOP_UNSET, G, StopCode
from tests.conftest import make_test_cluster, make_test_model_config

_R_SUN_AU = 0.004650467260962157
_C_AU_YR = 63241.07708426628


def _reference_extended_rhs(
    _t: float,
    y: np.ndarray,
    m1: float,
    m2: float,
    pl: PlanetConfig,
    td: TidalConfig,
) -> list[float]:
    e, a, r_p = float(y[0]), float(y[1]), float(y[2])
    if e <= 1e-6 or e >= 1.0 or a <= 0.0:
        return [0.0, 0.0, 0.0]
    r_p_eff = (
        np.clip(r_p, pl.radius, pl.radius * td.max_radius_factor)
        if td.tidal_inflation
        else pl.radius
    )
    m12 = m1 + m2
    n_yr = math.sqrt(G * m12 / a**3)
    n_myr = 1.0e6 * n_yr
    e2 = e * e
    ome2 = 1.0 - e2

    da_p = 0.0
    de_p = 0.0
    if pl.k_p > 0.0 and pl.tau_p > 0.0:
        e4, e6, e8, e10 = e2**2, e2**3, e2**4, e2**5
        f_e = (
            1.0
            + (45.0 / 14.0) * e2
            + 8.0 * e4
            + (685.0 / 224.0) * e6
            + (255.0 / 448.0) * e8
            + (25.0 / 1792.0) * e10
        ) / (1.0 + 3.0 * e2 + (3.0 / 8.0) * e4)
        common = (
            -21.0
            * pl.k_p
            * pl.tau_p
            * (n_myr**2)
            / (m2 / m1)
            * (r_p_eff / a) ** 5
            * f_e
        )
        de_p += 0.5 * common * e / (ome2**6.5)
        da_p += common * a * e2 / (ome2**7.5)

    if td.chaotic_tides:
        q = a * (1.0 - e)
        eta_pt = (q / r_p_eff) ** 1.5 * math.sqrt(m2 / m12)
        y_val = math.sqrt(2.0) * td.fmode_omega_tilde * eta_pt
        if y_val < 100.0:
            T2 = (
                (8.0 * math.pi**2 / 15.0)
                * (td.fmode_overlap_q**2)
                * (eta_pt**2)
                * (y_val**3)
                * math.exp(-4.0 * y_val / 3.0)
            )
            dE0 = (G * m1**2 / r_p_eff) * (r_p_eff / q) ** 6 * T2
            E_orb_abs = 0.5 * G * m1 * m2 / a
            frac_E = dE0 / E_orb_abs
            omega0_Porb = (
                2.0
                * math.pi
                * td.fmode_omega_tilde
                * math.sqrt(m2 / m12)
                * (a / r_p_eff) ** 1.5
            )
            if 1.5 * omega0_Porb * frac_E >= td.chaotic_threshold:
                inv_P_myr = n_myr / (2.0 * math.pi)
                da_ch = -a * frac_E * inv_P_myr
                da_p += da_ch
                de_p += (ome2 / (2.0 * a * e)) * da_ch

    da_star = 0.0
    de_star = 0.0
    if td.stellar_tides:
        r_star = _R_SUN_AU * (m1**td.stellar_radius_exp)
        pref = -4.5 * (1.0 / td.stellar_q_prime) * (m2 / m1) * (r_star / a) ** 5 * n_myr
        e4, e6, e8 = e2**2, e2**3, e2**4
        f1 = 1.0 + 15.5 * e2 + 31.875 * e4 + 11.5625 * e6 + 0.390625 * e8
        f3 = 1.0 + 3.75 * e2 + 1.875 * e4 + 0.078125 * e6
        da_star = pref * a * f1 / (ome2**7.5)
        de_star = 4.5 * pref * e * f3 / (ome2**6.5)

    drp = 0.0
    if td.tidal_inflation:
        heat = (
            -0.5
            * td.inflation_efficiency
            * (m1 / (td.binding_kappa * m2))
            * (r_p_eff**2 / a**2)
            * da_p
        )
        cool = (r_p_eff - pl.radius) / td.cooling_time_myr
        drp = heat - cool
        if r_p_eff >= pl.radius * td.max_radius_factor and drp > 0.0:
            drp = 0.0

    return [de_p + de_star, da_p + da_star, drp]


def test_47_tuc_toml_remains_runnable_with_default_tides(tmp_path):
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "47_tuc.toml"
    cfg = ExperimentConfig.from_toml(cfg_path)
    assert cfg.model.tides == TidalConfig()
    assert not cfg.model.tides.has_extended_tides
    assert not cfg.model.tides.has_encounter_forces

    rt_path = tmp_path / "47_tuc_rt.toml"
    rt_path.write_text(cfg.to_toml())
    assert ExperimentConfig.from_toml(rt_path) == cfg

    small_cfg = replace(cfg, num_systems=8, time_myr=10.0, base_dir=tmp_path, n_jobs=1)
    result = simulate_experiment(small_cfg)
    assert len(result.df) == 8
    assert np.allclose(result.df["r_p"], cfg.model.planet.radius)


def test_tidal_config_validation_and_toml_roundtrip(tmp_path):
    with pytest.raises(ValueError):
        TidalConfig(inflation_efficiency=1.5)
    with pytest.raises(ValueError):
        TidalConfig(max_radius_factor=0.5)
    with pytest.raises(ValueError):
        TidalConfig(stellar_q_prime=0.0)
    with pytest.raises(ValueError):
        TidalConfig(fmode_omega_tilde=-1.0)
    with pytest.raises(ValueError, match="Unknown key"):
        TidalConfig.from_dict({"nonexistent": True})

    toml_path = tmp_path / "extended_tides.toml"
    toml_path.write_text(
        """
[experiment]
name = "ext_tides"
time_myr = 25.0
num_systems = 4

[cluster]
N0 = 5.0e5
R0 = 1.5
A = 0.0
M_avg = 0.5
M0 = 2.5e5
M1 = 2.5e5
T_AGE = 1000.0

[imf]
m_min = 0.1
m_br = 0.5
m_max = 10.0
alpha1 = -1.3
alpha2 = -2.3

[tides]
chaotic_tides = true
tidal_inflation = true
stellar_tides = true
encounter_gr = true
encounter_tides = true
stellar_q_prime = 5.0e5
inflation_efficiency = 0.25
"""
    )
    cfg = ExperimentConfig.from_toml(toml_path)
    assert cfg.model.tides.chaotic_tides is True
    assert cfg.model.tides.tidal_inflation is True
    assert cfg.model.tides.stellar_tides is True
    assert cfg.model.tides.encounter_gr is True
    assert cfg.model.tides.encounter_tides is True
    assert cfg.model.tides.stellar_q_prime == 5.0e5
    assert cfg.model.tides.inflation_efficiency == 0.25

    rt = tmp_path / "rt.toml"
    rt.write_text(cfg.to_toml())
    assert ExperimentConfig.from_toml(rt) == cfg


def test_chaotic_tides_accelerate_high_e_migration_and_match_dop853():
    pl = PlanetConfig()
    st = StoppingConfig()
    m1, m2 = 1.0, 1.0e-3
    r_tide = pl.radius * (m1 / m2) ** (1.0 / 3.0)
    a0 = 5.0
    q0 = (
        3.2 * r_tide
    )  # well inside chaotic regime (~4.2 r_tide), outside R_td = 2.7 r_tide
    e0 = 1.0 - q0 / a0
    dt = 0.05  # Myr

    eq_res = engine.apply_tidal_extended(
        e0, a0, m1, m2, dt, planet=pl, stopping=st, tides=TidalConfig()
    )
    td_ch = TidalConfig(chaotic_tides=True)
    ch_res = engine.apply_tidal_extended(
        e0, a0, m1, m2, dt, planet=pl, stopping=st, tides=td_ch
    )

    # Chaotic f-mode dissipation shrinks a dramatically faster than equilibrium tides
    assert ch_res["a"] < 0.5 * eq_res["a"]
    assert not ch_res["hit_td"]

    # Angular momentum invariant alpha = a(1 - e^2) is conserved
    alpha0 = a0 * (1.0 - e0 * e0)
    alpha1 = ch_res["a"] * (1.0 - ch_res["e"] ** 2)
    assert abs(alpha1 - alpha0) / alpha0 < 1e-6

    # Matches independent SciPy DOP853 reference integration
    sol = solve_ivp(
        _reference_extended_rhs,
        (0.0, dt),
        [e0, a0, pl.radius],
        args=(m1, m2, pl, td_ch),
        method="DOP853",
        rtol=1e-11,
        atol=1e-14,
    )
    assert sol.success
    assert abs(ch_res["a"] - sol.y[1, -1]) / sol.y[1, -1] < 1e-4
    assert abs(ch_res["e"] - sol.y[0, -1]) < 1e-4


def test_chaotic_tides_inactive_outside_chaos_threshold():
    pl = PlanetConfig()
    st = StoppingConfig()
    m1, m2 = 1.0, 1.0e-3
    r_tide = pl.radius * (m1 / m2) ** (1.0 / 3.0)
    a0 = 2.0
    q0 = 8.0 * r_tide  # far outside chaos boundary
    e0 = 1.0 - q0 / a0
    dt = 50.0

    eq_res = engine.apply_tidal_extended(
        e0, a0, m1, m2, dt, planet=pl, stopping=st, tides=TidalConfig()
    )
    ch_res = engine.apply_tidal_extended(
        e0,
        a0,
        m1,
        m2,
        dt,
        planet=pl,
        stopping=st,
        tides=TidalConfig(chaotic_tides=True),
    )
    assert abs(ch_res["e"] - eq_res["e"]) < 1e-8
    assert abs(ch_res["a"] - eq_res["a"]) / eq_res["a"] < 1e-8


def test_tidal_inflation_heats_cools_and_can_trigger_disruption():
    pl = PlanetConfig()
    st = StoppingConfig()
    m1, m2 = 0.8, 1.0e-3
    r_tide = pl.radius * (m1 / m2) ** (1.0 / 3.0)

    # 1) Pure Kelvin-Helmholtz cooling on a circularized inflated planet
    td_inf = TidalConfig(tidal_inflation=True, cooling_time_myr=200.0)
    rp_start = 2.0 * pl.radius
    dt_cool = 100.0
    cool_res = engine.apply_tidal_extended(
        st.circularisation_threshold,
        0.05,
        m1,
        m2,
        dt_cool,
        r_p=rp_start,
        planet=pl,
        stopping=st,
        tides=td_inf,
    )
    expected_rp = pl.radius + (rp_start - pl.radius) * math.exp(-dt_cool / 200.0)
    assert cool_res["r_p"] == pytest.approx(expected_rp, rel=1e-12)

    # 2) Strong tidal heating inflates planet and triggers inflation-induced TD
    a0 = 2.0
    q0 = 3.1 * r_tide  # initially safe (> 2.7 r_tide)
    e0 = 1.0 - q0 / a0
    td_strong = TidalConfig(
        tidal_inflation=True,
        inflation_efficiency=0.5,
        cooling_time_myr=500.0,
        max_radius_factor=3.0,
    )
    inf_res = engine.apply_tidal_extended(
        e0, a0, m1, m2, 50.0, planet=pl, stopping=st, tides=td_strong
    )
    assert inf_res["r_p"] > pl.radius
    assert inf_res["hit_td"] is True
    assert inf_res["dt_used"] < 50.0


def test_stellar_tides_exact_circular_inspiral_and_eccentric_dop853():
    pl = PlanetConfig()
    st = StoppingConfig()
    td_star = TidalConfig(
        stellar_tides=True, stellar_q_prime=1.0e6, stellar_radius_exp=0.8
    )
    m1, m2 = 1.0, 1.0e-3
    r_star = _R_SUN_AU * (m1**0.8)
    r_td = pl.eta * pl.radius * (m1 / m2) ** (1.0 / 3.0)
    C_star = (
        4.5
        * (1.0 / td_star.stellar_q_prime)
        * (m2 / m1)
        * (r_star**5)
        * math.sqrt(G * (m1 + m2))
        * 1.0e6
    )

    # 1) Exact circular inspiral without disruption
    a0 = 0.03  # au (~1.9 day period)
    dt = 100.0  # Myr
    res = engine.apply_tidal_extended(
        st.circularisation_threshold,
        a0,
        m1,
        m2,
        dt,
        planet=pl,
        stopping=st,
        tides=td_star,
    )
    a_expected = (a0**6.5 - 6.5 * C_star * dt) ** (2.0 / 13.0)
    assert not res["hit_td"]
    assert res["a"] == pytest.approx(a_expected, rel=1e-12)

    # 2) Exact disruption time on very close circular orbit
    a_close = 0.018
    t_td_exact = (a_close**6.5 - r_td**6.5) / (6.5 * C_star)
    res_td = engine.apply_tidal_extended(
        st.circularisation_threshold,
        a_close,
        m1,
        m2,
        t_td_exact * 5.0,
        planet=pl,
        stopping=st,
        tides=td_star,
    )
    assert res_td["hit_td"] is True
    assert res_td["dt_used"] == pytest.approx(t_td_exact, rel=1e-9)

    # 3) Eccentric stellar + planetary tides match DOP853
    a_ecc, e_ecc, dt_ecc = 0.06, 0.3, 50.0
    res_ecc = engine.apply_tidal_extended(
        e_ecc, a_ecc, m1, m2, dt_ecc, planet=pl, stopping=st, tides=td_star
    )
    sol = solve_ivp(
        _reference_extended_rhs,
        (0.0, dt_ecc),
        [e_ecc, a_ecc, pl.radius],
        args=(m1, m2, pl, td_star),
        method="DOP853",
        rtol=1e-11,
        atol=1e-14,
    )
    assert sol.success
    assert abs(res_ecc["e"] - sol.y[0, -1]) < 1e-6
    assert abs(res_ecc["a"] - sol.y[1, -1]) / sol.y[1, -1] < 1e-6


def test_stellar_tides_cause_usp_hj_inspiral_in_full_simulation():
    cluster = make_test_cluster()
    base_cfg = make_test_model_config()
    cfg_star = replace(
        base_cfg,
        tides=TidalConfig(stellar_tides=True, stellar_q_prime=1.0e6),
    )

    state = sample_initial_conditions(2, cluster, np.random.default_rng(1), cfg_star)
    state.m1[:] = 1.0
    state.m2[:] = 1.0e-3
    state.e[:] = cfg_star.stopping.circularisation_threshold
    state.a[0] = 0.018  # USP HJ (~0.9 d) -> inspirals to TD in < 20 Myr
    state.a[1] = 0.070  # Wider HJ (~6.8 d) -> survives 100 Myr as HJ
    state.lagrange[:] = 0.99  # outer halo -> negligible flybys

    evolve(
        state,
        cluster,
        time_total=100.0,
        rng=np.random.default_rng(2),
        config=cfg_star,
        hybrid_switch=False,
        n_jobs=1,
    )
    assert state.stop_code[0] == StopCode.TD
    assert state.stop_time[0] < 100.0
    assert state.stop_code[1] == StopCode.HJ
    assert state.stop_time[1] == pytest.approx(100.0)


def test_encounter_gr_apsidal_precession_and_in_encounter_tides():
    # Use a zero-mass perturber (m3 = 0) so only host-planet dynamics act
    m1, m2, m3 = 1.0, 1.0e-3, 0.0
    a, e = 0.05, 0.5

    def _run(gr: bool, tides: bool) -> dict:
        return engine.eval_encounter(
            v_infty=2.0,
            b=10.0,
            lan=0.0,
            inc=0.5,
            aop=0.0,
            e=e,
            a=a,
            m1=m1,
            m2=m2,
            m3=m3,
            mean_anom=0.0,
            xi=1e-2,
            epsilon=1e-9,
            integrate=True,
            need_state=True,
            encounter_gr=gr,
            encounter_tides=tides,
        )

    def _ecc_vec_angle(state18: np.ndarray) -> float:
        pos = state18[:9].reshape(3, 3)
        vel = state18[9:].reshape(3, 3)
        r_vec = pos[1] - pos[0]
        v_vec = vel[1] - vel[0]
        mu = G * (m1 + m2)
        h_vec = np.cross(r_vec, v_vec)
        e_vec = np.cross(v_vec, h_vec) / mu - r_vec / np.linalg.norm(r_vec)
        return math.atan2(e_vec[1], e_vec[0])

    # 1) 1PN GR apsidal precession rate matches analytic 6 pi G (m1+m2) / (c^2 a (1-e^2))
    res_gr = _run(gr=True, tides=False)
    dvarpi_meas = _ecc_vec_angle(res_gr["final_state"]) - _ecc_vec_angle(
        res_gr["init_state"]
    )
    p_orb = math.sqrt(a**3 / (m1 + m2))
    n_orbits = res_gr["duration"] / p_orb
    dvarpi_analytic = (
        n_orbits * (6.0 * math.pi * G * (m1 + m2)) / (_C_AU_YR**2 * a * (1.0 - e * e))
    )
    assert dvarpi_meas > 0.0
    assert dvarpi_meas == pytest.approx(dvarpi_analytic, rel=2e-2)

    # 2) In-encounter tidal dissipation shrinks a and e
    res_plain = _run(gr=False, tides=False)
    res_tides = _run(gr=False, tides=True)
    assert abs(res_plain["final_a"] - a) < 1e-11
    assert res_tides["final_a"] < a
    assert res_tides["final_e"] < e


def test_full_extended_tides_simulation_is_deterministic_and_thread_invariant():
    cluster = make_test_cluster()
    cfg = replace(
        make_test_model_config(),
        numerics=NumericalSettings(),
        tides=TidalConfig(
            chaotic_tides=True,
            tidal_inflation=True,
            stellar_tides=True,
            encounter_gr=True,
            encounter_tides=True,
        ),
    )

    s1 = sample_initial_conditions(24, cluster, np.random.default_rng(101), cfg)
    evolve(
        s1,
        cluster,
        time_total=100.0,
        rng=np.random.default_rng(202),
        config=cfg,
        hybrid_switch=True,
        n_jobs=1,
        phase_rng=np.random.default_rng(303),
    )

    s2 = sample_initial_conditions(24, cluster, np.random.default_rng(101), cfg)
    evolve(
        s2,
        cluster,
        time_total=100.0,
        rng=np.random.default_rng(202),
        config=cfg,
        hybrid_switch=True,
        n_jobs=4,
        phase_rng=np.random.default_rng(303),
    )

    assert (s1.stop_code != STOP_UNSET).all()
    for col in ("e", "a", "r_p", "stop_code", "stop_time", "t"):
        np.testing.assert_array_equal(getattr(s1, col), getattr(s2, col))
