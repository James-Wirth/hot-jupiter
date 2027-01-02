from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.integrate import trapezoid

from hj import (
    EFF,
    Dehnen,
    ExperimentConfig,
    King,
    Plummer,
    cluster_from_dict,
    simulate,
    simulate_experiment,
)
from hj.types import A_OVER_RH, AU_PER_PC, STOP_UNSET, G


def test_king_concentrations_mass_normalization_and_roundtrip():
    # Binney & Tremaine (2008) Fig. 4.9 / Table 4.1 benchmark concentrations
    expected_c = {3.0: 0.67, 7.0: 1.53, 9.0: 2.12, 12.0: 2.74}
    for w0, c_ref in expected_c.items():
        king = King(W0=w0, r_c=0.5, M0=1.0e6, M_avg=0.5)
        assert abs(king.concentration() - c_ref) < 0.08

    king = King(W0=7.0, r_c=0.5, M0=1.0e6, M_avg=0.5)
    r_t = king.tidal_radius()
    assert king.r_max == pytest.approx(r_t, rel=1e-6)

    # Integrated 3D mass equals M0
    r_grid = np.linspace(0.0, r_t, 10000)
    env_grid = king.local_environment(r_grid, 0.0)
    rho_grid = np.asarray(env_grid.n_tot, dtype=np.float64) * king.M_avg * 1.0e6
    m_int = float(trapezoid(4.0 * math.pi * r_grid * r_grid * rho_grid, r_grid))
    assert m_int == pytest.approx(king.M0, rel=5e-3)

    # Lagrangian radius <-> enclosed mass fraction round-trip
    for lag in (0.01, 0.1, 0.5, 0.9, 0.99):
        r_val = float(king.radius(lag, 0.0))
        assert king.enclosed_mass_fraction(r_val, 0.0) == pytest.approx(lag, abs=1e-3)

    # Beyond tidal radius, density and velocity dispersion vanish
    env_out = king.local_environment(r_t * 1.05, 0.0)
    assert env_out.n_tot == 0.0
    assert env_out.sigma_v == 0.0


def test_king_time_evolving_core_collapse_and_bounce():
    king = King(
        W0=5.0,
        r_c=0.8,
        M0=5.0e5,
        M_avg=0.5,
        t_cc=4000.0,
        W0_cc=11.0,
        W0_final=8.0,
        r_c_final=0.05,
        M1=4.0e5,
        T_AGE=10000.0,
    )
    assert king.concentration(0.0) < king.concentration(4000.0)
    assert king.concentration(10000.0) < king.concentration(4000.0)
    # Core collapse shrinks the half-mass/core scale and drives central concentration up
    assert king.concentration(4000.0) > 2.2
    assert float(king.local_environment(0.01, 10000.0).n_tot) > float(
        king.local_environment(0.01, 0.0).n_tot
    )


def test_eff_reduces_exactly_to_plummer_at_gamma_4_and_supports_expansion():
    a0 = 1.5
    M0 = 1.0e6
    M_avg = 0.5
    eff = EFF(M0=M0, a0=a0, gamma=4.0, M_avg=M_avg, r_max=100.0)
    plummer = Plummer(
        N0=M0 / M_avg,
        R0=a0 / A_OVER_RH,
        A=0.0,
        M_avg=M_avg,
        M0=M0,
        M1=M0,
        T_AGE=1000.0,
        r_max=100.0,
    )

    for lag in (0.01, 0.1, 0.5, 0.9):
        r_eff = float(eff.radius(lag, 0.0))
        r_pl = float(plummer.radius(lag, 0.0))
        assert r_eff == pytest.approx(r_pl, rel=1e-6)
        assert eff.enclosed_mass_fraction(r_eff, 0.0) == pytest.approx(lag, abs=1e-6)

        e_eff = eff.local_environment(r_eff, 0.0)
        e_pl = plummer.local_environment(r_pl, 0.0)
        assert e_eff.n_tot == pytest.approx(e_pl.n_tot, rel=1e-6)
        assert e_eff.sigma_v == pytest.approx(e_pl.sigma_v, rel=1e-4)

    # Shallow YMC halo (gamma=2.5) with exponential gas-expulsion expansion
    ymc = EFF(M0=1.0e5, a0=0.5, a1=2.0, gamma=2.5, M_avg=0.5, t_exp=5.0, T_AGE=50.0)
    assert float(ymc.radius(0.5, 20.0)) > float(ymc.radius(0.5, 0.0))
    assert float(ymc.local_environment(0.2, 20.0).n_tot) < float(
        ymc.local_environment(0.2, 0.0).n_tot
    )


def test_dehnen_matches_analytic_hernquist_jaffe_and_gamma0_limits():
    M0, a0, M_avg = 5.0e5, 1.0, 0.5

    # Hernquist (1990) exact closed-form velocity dispersion for gamma = 1
    hern = Dehnen(M0=M0, a0=a0, gamma=1.0, M_avg=M_avg)
    for r in (0.05, 0.3, 1.0, 3.0, 15.0):
        x = r / a0
        sig2_exact = (G * M0 / (12.0 * a0 * AU_PER_PC)) * (
            12.0 * x * ((1.0 + x) ** 3) * math.log((1.0 + x) / x)
            - (x / (1.0 + x)) * (25.0 + 52.0 * x + 42.0 * x * x + 12.0 * x * x * x)
        )
        env = hern.local_environment(r, 0.0)
        assert env.sigma_v == pytest.approx(math.sqrt(sig2_exact), rel=1e-7)
        lag = hern.enclosed_mass_fraction(r, 0.0)
        assert float(hern.radius(lag, 0.0)) == pytest.approx(r, rel=1e-10)

    # Jaffe (gamma = 2): sigma_v^2(r -> 0) -> G M / (2 a)
    jaffe = Dehnen(M0=M0, a0=a0, gamma=2.0, M_avg=M_avg)
    sig_jaffe = float(jaffe.local_environment(1.0e-5, 0.0).sigma_v)
    assert sig_jaffe == pytest.approx(
        math.sqrt(G * M0 / (2.0 * a0 * AU_PER_PC)), rel=1e-3
    )

    # gamma = 0 core: sigma_v^2(0) = G M / (30 a)
    d0 = Dehnen(M0=M0, a0=a0, gamma=0.0, M_avg=M_avg)
    sig_d0 = float(d0.local_environment(1.0e-5, 0.0).sigma_v)
    assert sig_d0 == pytest.approx(
        math.sqrt(G * M0 / (30.0 * a0 * AU_PER_PC)), rel=1e-3
    )


@pytest.mark.parametrize(
    "cluster_block,expected_cls",
    [
        (
            """
type = "king"
W0 = 8.0
r_c = 0.5
M0 = 1.0e6
M_avg = 0.5
W0_final = 9.0
T_AGE = 1000.0
""",
            King,
        ),
        (
            """
type = "eff"
M0 = 5.0e4
a0 = 0.5
a1 = 1.5
gamma = 2.6
M_avg = 0.5
t_exp = 5.0
T_AGE = 100.0
""",
            EFF,
        ),
        (
            """
type = "dehnen"
M0 = 1.0e5
a0 = 0.8
gamma = 1.0
M_avg = 0.5
T_AGE = 100.0
""",
            Dehnen,
        ),
    ],
)
def test_new_cluster_models_toml_roundtrip_and_thread_invariant_simulation(
    tmp_path, cluster_block, expected_cls
):
    toml_path = tmp_path / "cluster_test.toml"
    toml_path.write_text(
        f"""
[experiment]
name = "cluster_model_test"
time_myr = 20.0
num_systems = 16
hybrid_switch = false
seed = 123
n_jobs = 1

[cluster]
{cluster_block}

[imf]
m_min = 0.1
m_br = 0.5
m_max = 10.0
alpha1 = -1.3
alpha2 = -2.3
"""
    )
    cfg = ExperimentConfig.from_toml(toml_path)
    assert isinstance(cfg.cluster, expected_cls)

    rt_path = tmp_path / "roundtrip.toml"
    rt_path.write_text(cfg.to_toml())
    assert ExperimentConfig.from_toml(rt_path) == cfg

    r1 = simulate_experiment(cfg)
    r4 = simulate(
        cfg.cluster,
        cfg.model,
        num_systems=cfg.num_systems,
        time_myr=cfg.time_myr,
        hybrid_switch=False,
        seed=cfg.seed,
        n_jobs=4,
    )
    assert len(r1.df) == 16
    assert (r1.df["stop_code"] != STOP_UNSET).all()
    for col in ("e", "a", "stop_code", "stop_time"):
        np.testing.assert_array_equal(r1.df[col].to_numpy(), r4.df[col].to_numpy())


def test_cluster_model_validation_errors():
    with pytest.raises(ValueError, match="Unsupported cluster type"):
        cluster_from_dict({"type": "nfw"})
    with pytest.raises(ValueError):
        King(W0=0.1, r_c=0.5, M0=1e5, M_avg=0.5)
    with pytest.raises(ValueError):
        King(W0=7.0, r_c=0.5, M0=1e5, M_avg=0.5, t_cc=100.0)
    with pytest.raises(ValueError):
        EFF(M0=1e5, a0=0.5, gamma=2.0, M_avg=0.5)
    with pytest.raises(ValueError):
        Dehnen(M0=1e5, a0=0.5, gamma=3.0, M_avg=0.5)
    with pytest.raises(ValueError):
        Dehnen(M0=1e5, a0=0.5, gamma=-0.1, M_avg=0.5)
