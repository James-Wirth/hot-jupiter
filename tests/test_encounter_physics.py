from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from hj import (
    EncounterConfig,
    ExperimentConfig,
    NumericalSettings,
    StopCode,
    engine,
    evolve,
    simulate_experiment,
)
from hj.sampling import sample_initial_conditions
from hj.stats import outcome_diagnostics
from hj.types import STOP_UNSET
from tests.conftest import make_test_cluster, make_test_model_config


def test_47_tuc_toml_remains_runnable_with_default_encounters(tmp_path):
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "47_tuc.toml"
    cfg = ExperimentConfig.from_toml(cfg_path)
    assert cfg.model.encounters == EncounterConfig()
    assert not cfg.model.encounters.has_extended_encounters

    rt_path = tmp_path / "47_tuc_rt.toml"
    rt_path.write_text(cfg.to_toml())
    assert ExperimentConfig.from_toml(rt_path) == cfg

    small_cfg = replace(cfg, num_systems=8, time_myr=10.0, n_jobs=1)
    res = simulate_experiment(small_cfg)
    assert len(res.df) == 8
    np.testing.assert_array_equal(res.df["m1_final"], res.df["m1"])
    np.testing.assert_array_equal(res.df["obliquity"], 0.0)
    np.testing.assert_array_equal(res.df["n_exchanges"], 0)


def test_encounter_config_validation_and_toml_roundtrip(tmp_path):
    with pytest.raises(ValueError):
        EncounterConfig(r_p_max_floor_au=100.0, r_p_max_cap_au=50.0)
    with pytest.raises(ValueError):
        EncounterConfig(binary_fraction=1.2)
    with pytest.raises(ValueError):
        EncounterConfig(binary_a_min_au=5.0, binary_a_max_au=1.0)
    with pytest.raises(ValueError):
        EncounterConfig(binary_q_min=1.5)
    with pytest.raises(ValueError, match="Unknown key"):
        EncounterConfig.from_dict({"unknown_flag": True})

    toml_path = tmp_path / "encounters.toml"
    toml_path.write_text(
        """
[experiment]
name = "ext_enc"
time_myr = 20.0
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

[encounters]
flux_weighted_sampling = true
r_p_max_over_a = 30.0
allow_exchange = true
track_obliquity = true
binary_fraction = 0.15
binary_a_min_au = 0.1
binary_a_max_au = 10.0
binary_q_min = 0.2
"""
    )
    cfg = ExperimentConfig.from_toml(toml_path)
    ec = cfg.model.encounters
    assert ec.flux_weighted_sampling is True
    assert ec.r_p_max_over_a == 30.0
    assert ec.allow_exchange is True
    assert ec.track_obliquity is True
    assert ec.binary_fraction == 0.15
    assert ec.has_extended_encounters

    rt = tmp_path / "rt.toml"
    rt.write_text(cfg.to_toml())
    assert ExperimentConfig.from_toml(rt) == cfg


def test_analytic_quadrupole_obliquity_matches_rebound_in_weak_slow_regime():
    # Weak, slow tidal encounter (r_p / a >> 15) with inclined perturber
    res = engine.eval_encounter(
        v_infty=1.5,
        b=50.0,
        lan=0.7,
        inc=1.1,
        aop=0.4,
        e=0.4,
        a=1.0,
        m1=1.0,
        m2=1.0e-3,
        m3=1.0,
        mean_anom=0.0,
        xi=1e-4,
        epsilon=1e-9,
        integrate=True,
        need_state=False,
    )
    assert res["analytic_valid"] is True
    assert res["analytic_obliquity"] > 1e-4
    assert res["nbody_obliquity"] == pytest.approx(res["analytic_obliquity"], rel=0.05)

    # Coplanar encounter (inc = 0) produces zero obliquity tilt
    res_coplanar = engine.eval_encounter(
        v_infty=2.0,
        b=30.0,
        lan=0.5,
        inc=0.0,
        aop=0.8,
        e=0.4,
        a=1.0,
        m1=1.0,
        m2=1.0e-3,
        m3=1.0,
        mean_anom=0.0,
        integrate=True,
        need_state=False,
    )
    assert res_coplanar["analytic_obliquity"] == pytest.approx(0.0, abs=1e-12)
    assert res_coplanar["nbody_obliquity"] == pytest.approx(0.0, abs=1e-11)


def test_binary_perturber_matches_single_star_in_tight_limit_and_diverges_when_wide():
    common = dict(
        v_infty=3.0,
        b=18.0,
        lan=0.6,
        inc=0.9,
        aop=1.2,
        e=0.3,
        a=2.0,
        m1=1.0,
        m2=1.0e-3,
        mean_anom=0.5,
        xi=1e-3,
        epsilon=1e-8,
        phase_at_pericentre=True,
    )
    single = engine.eval_encounter(**common, m3=1.0, integrate=True, need_state=False)
    tight_bin = engine.eval_binary_encounter(
        **common,
        m3a=0.5,
        m3b=0.5,
        a_bin=0.05,
        e_bin=0.2,
        lan_b=0.3,
        inc_b=0.7,
        aop_b=1.1,
        mean_anom_b=0.4,
    )
    assert tight_bin["final_e"] == pytest.approx(single["final_e"], abs=1e-4)
    assert tight_bin["final_a"] == pytest.approx(single["final_a"], rel=1e-4)
    assert tight_bin["exchanged"] is False

    wide_bin = engine.eval_binary_encounter(
        **common,
        m3a=0.5,
        m3b=0.5,
        a_bin=4.0,
        e_bin=0.5,
        lan_b=0.3,
        inc_b=0.7,
        aop_b=1.1,
        mean_anom_b=0.4,
    )
    assert math.isfinite(wide_bin["final_e"])
    assert abs(wide_bin["final_e"] - single["final_e"]) > 1e-4


def test_flux_weighted_exchange_and_obliquity_full_simulation():
    cluster = make_test_cluster(N0=1.0e6, R0=1.5)
    cfg = replace(
        make_test_model_config(),
        numerics=NumericalSettings(),
        encounters=EncounterConfig(
            flux_weighted_sampling=True,
            r_p_max_cap_au=150.0,
            allow_exchange=True,
            track_obliquity=True,
            binary_fraction=0.2,
        ),
    )

    s1 = sample_initial_conditions(24, cluster, np.random.default_rng(11), cfg)
    s1.lagrange[:] = np.linspace(0.02, 0.3, 24)
    evolve(
        s1,
        cluster,
        time_total=50.0,
        rng=np.random.default_rng(22),
        config=cfg,
        hybrid_switch=True,
        n_jobs=1,
        phase_rng=np.random.default_rng(33),
    )

    s2 = sample_initial_conditions(24, cluster, np.random.default_rng(11), cfg)
    s2.lagrange[:] = np.linspace(0.02, 0.3, 24)
    evolve(
        s2,
        cluster,
        time_total=50.0,
        rng=np.random.default_rng(22),
        config=cfg,
        hybrid_switch=True,
        n_jobs=4,
        phase_rng=np.random.default_rng(33),
    )

    assert (s1.stop_code != STOP_UNSET).all()
    assert set(s1.stop_code.tolist()).issubset({sc.value for sc in StopCode})
    assert np.all((s1.obliquity >= 0.0) & (s1.obliquity <= math.pi + 1e-12))
    assert np.any(s1.obliquity > 1e-3)
    assert np.all(s1.n_exchanges >= 0)

    # Whenever an exchange occurred, m1_final reflects the new host while m1 stays initial
    exchanged = s1.n_exchanges > 0
    if np.any(exchanged):
        assert np.all(s1.m1_final[exchanged] > 0.0)
        assert np.any(s1.m1_final[exchanged] != s1.m1[exchanged])
    np.testing.assert_array_equal(s1.m1_final[~exchanged], s1.m1[~exchanged])

    # Bit-for-bit thread invariance across all state arrays
    for col in (
        "e",
        "a",
        "r_p",
        "m1_final",
        "obliquity",
        "n_exchanges",
        "stop_code",
        "stop_time",
        "t",
    ):
        np.testing.assert_array_equal(getattr(s1, col), getattr(s2, col))

    # Outcome diagnostics remain clean
    import pandas as pd

    df = pd.DataFrame({"e": s1.e, "a": s1.a, "stop_code": s1.stop_code})
    diag = outcome_diagnostics(df)
    assert diag.loc["ALL", "flagged_system"] == 0
