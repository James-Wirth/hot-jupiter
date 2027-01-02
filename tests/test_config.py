from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from hj import (
    Cluster,
    ExperimentConfig,
    IMFConfig,
    LocalEnvironment,
    ModelConfig,
    NumericalSettings,
    PlanetConfig,
    Plummer,
    PopulationConfig,
    StopCode,
    StoppingConfig,
    cli,
    engine,
    evolve,
    load_runs,
    run_and_save,
    sampling,
)
from tests.conftest import make_test_cluster, make_test_imf, make_test_model_config


def test_stopcode_lookup_by_name_and_id():
    assert StopCode["HJ"] is StopCode.HJ
    assert StopCode(StopCode.HJ.value) is StopCode.HJ


def test_plummer_and_imf_require_explicit_parameters():
    with pytest.raises(TypeError):
        Plummer()
    with pytest.raises(TypeError):
        IMFConfig()
    with pytest.raises(TypeError):
        ModelConfig()


def test_example_toml_loads_and_round_trips(tmp_path):
    example_path = Path(__file__).resolve().parents[1] / "configs" / "example.toml"
    cfg = ExperimentConfig.from_toml(example_path)
    assert cfg.name == "example_cluster_hybrid"
    assert cfg.cluster.N0 == 1.0e6
    assert cfg.model.imf.alpha1 == -1.3
    assert cfg.model.imf.alpha2 == -2.3
    assert cfg.model.planet == PlanetConfig()
    assert cfg.model.stopping == StoppingConfig()
    assert cfg.model.population == PopulationConfig()
    assert cfg.model.numerics == NumericalSettings()

    dumped = tmp_path / "roundtrip.toml"
    dumped.write_text(cfg.to_toml())
    reloaded = ExperimentConfig.from_toml(dumped)
    assert reloaded == cfg


def test_minimal_toml_fills_generic_defaults(tmp_path):
    minimal = tmp_path / "minimal.toml"
    minimal.write_text(
        """
[experiment]
name = "minimal_cluster"
time_myr = 100.0
num_systems = 16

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
alpha1 = -1.0
alpha2 = -2.35
"""
    )
    cfg = ExperimentConfig.from_toml(minimal)
    assert cfg.model.population == PopulationConfig()
    assert cfg.model.planet == PlanetConfig()
    assert cfg.model.stopping == StoppingConfig()
    assert cfg.model.numerics == NumericalSettings()
    assert cfg.seed is None
    assert cfg.hybrid_switch is True


def test_toml_rejects_unknown_and_missing_keys(tmp_path):
    bad_key = tmp_path / "bad_key.toml"
    bad_key.write_text(
        """
[experiment]
name = "bad"
time_myr = 10.0
num_systems = 4

[cluster]
N0 = 1.0e5
R0 = 1.0
A = 0.0
M_avg = 0.5
M0 = 1.0e5
M1 = 1.0e5
T_AGE = 1000.0
typo_field = 123

[imf]
m_min = 0.1
m_br = 0.5
m_max = 10.0
alpha1 = -1.3
alpha2 = -2.3
"""
    )
    with pytest.raises(ValueError, match="Unknown key"):
        ExperimentConfig.from_toml(bad_key)

    missing_imf = tmp_path / "missing_imf.toml"
    missing_imf.write_text(
        """
[experiment]
name = "missing"
time_myr = 10.0
num_systems = 4

[cluster]
N0 = 1.0e5
R0 = 1.0
A = 0.0
M_avg = 0.5
M0 = 1.0e5
M1 = 1.0e5
T_AGE = 1000.0
"""
    )
    with pytest.raises(ValueError, match="Missing required key"):
        ExperimentConfig.from_toml(missing_imf)


@pytest.mark.parametrize(
    "factory",
    [
        lambda: make_test_cluster(N0=0.0),
        lambda: make_test_cluster(A=-1.0),
        lambda: make_test_imf(m_min=1.0, m_br=0.5),
        lambda: make_test_imf(m_br=10.0, m_max=5.0),
        lambda: make_test_imf(host_m_max=0.05),
        lambda: PopulationConfig(e_init_min=0.7, e_init_max=0.6),
        lambda: PopulationConfig(a_min=5.0, a_br=5.0, a_max=5.0),
        lambda: PlanetConfig(mass=-1.0),
        lambda: PlanetConfig(k_p=-0.1),
        lambda: StoppingConfig(max_hj_period_days=100.0, max_wj_period_days=10.0),
        lambda: StoppingConfig(circularisation_threshold=1.0),
    ],
)
def test_invalid_configs_are_rejected(factory):
    with pytest.raises(ValueError):
        factory()


@pytest.mark.parametrize(
    "imf",
    [
        IMFConfig(m_min=0.1, m_br=0.5, m_max=20.0, alpha1=-1.0, alpha2=-2.3),
        IMFConfig(m_min=0.1, m_br=0.5, m_max=20.0, alpha1=-0.4, alpha2=-1.0),
        IMFConfig(m_min=0.1, m_br=5.0, m_max=5.0, alpha1=-1.3, alpha2=-2.3),
        IMFConfig(
            m_min=0.1, m_br=0.5, m_max=20.0, alpha1=-1.3, alpha2=-2.3, host_m_max=2.0
        ),
    ],
)
def test_imf_sampling_respects_bounds_for_general_slopes(imf):
    rng = np.random.default_rng(7)
    m1 = sampling.sample_m1(2000, rng, imf)
    assert np.all(np.isfinite(m1))
    assert m1.min() >= imf.m_min
    assert m1.max() <= imf.effective_host_m_max

    params = engine.imf_kernel_params(imf)
    u = np.linspace(0.0, 1.0 - 1e-12, 2000)
    m3 = np.array([engine.sample_m3(float(val), params) for val in u])
    assert np.all(np.isfinite(m3))
    assert m3.min() >= imf.m_min - 1e-12
    assert m3.max() <= imf.m_max + 1e-12
    assert np.all(np.diff(m3) >= -1e-12)


def test_custom_planet_and_stopping_configs_change_outcomes():
    cluster = make_test_cluster()
    cfg = ModelConfig(
        imf=make_test_imf(),
        planet=PlanetConfig(mass=2.0e-3, k_p=0.0, tau_p=0.0),
        stopping=StoppingConfig(
            max_hj_period_days=500.0,
            max_wj_period_days=1000.0,
            circularisation_threshold=0.95,
        ),
    )
    state = sampling.sample_initial_conditions(
        8, cluster, np.random.default_rng(1), cfg
    )
    np.testing.assert_allclose(state.m2, 2.0e-3)
    state.a[:] = 0.5
    state.e[:] = 0.5
    evolve(
        state,
        cluster,
        time_total=100.0,
        rng=np.random.default_rng(2),
        config=cfg,
        hybrid_switch=False,
        n_jobs=1,
    )
    assert (state.stop_code == StopCode.HJ).all()


class _UniformSphereCluster(Cluster):
    def __init__(
        self, r_max: float = 10.0, n_tot: float = 1.0e-3, sigma_v: float = 2.0
    ):
        super().__init__(r_max=r_max)
        self.n_tot = n_tot
        self.sigma_v = sigma_v

    def radius(self, lagrange, t):
        return self.r_max * np.cbrt(lagrange)

    def local_environment(self, r, t):
        r_arr = np.asarray(r)
        return LocalEnvironment(
            n_tot=np.full_like(r_arr, self.n_tot, dtype=np.float64),
            sigma_v=np.full_like(r_arr, self.sigma_v, dtype=np.float64),
        )

    def enclosed_mass_fraction(self, r: float, t: float) -> float:
        return min(1.0, (r / self.r_max) ** 3)


def test_custom_non_plummer_cluster_runs_through_pipeline(tmp_path):
    cluster = _UniformSphereCluster()
    cfg = make_test_model_config()
    r1, d1 = run_and_save(
        tmp_path / "custom_cluster_1",
        cluster,
        cfg,
        num_systems=12,
        time_myr=50.0,
        hybrid_switch=False,
        seed=99,
        n_jobs=1,
    )
    r4, _ = run_and_save(
        tmp_path / "custom_cluster_4",
        cluster,
        cfg,
        num_systems=12,
        time_myr=50.0,
        hybrid_switch=False,
        seed=99,
        n_jobs=4,
    )
    assert len(r1.df) == 12
    assert set(r1.df["stop_code"]).issubset({sc.value for sc in StopCode})
    meta = json.loads((d1 / "metadata.json").read_text())
    assert meta["engine"] == "c"
    assert meta["nbody_backend"] == "rebound_c"
    for col in ("e", "a", "stop_code", "stop_time"):
        np.testing.assert_array_equal(r1.df[col].to_numpy(), r4.df[col].to_numpy())


def test_cli_show_run_and_paired(tmp_path, capsys):
    cfg = ExperimentConfig(
        name="cli_test",
        base_dir=tmp_path / "runs",
        time_myr=0.0,
        num_systems=8,
        cluster=make_test_cluster(),
        model=make_test_model_config(),
        hybrid_switch=False,
        seed=42,
        n_jobs=1,
    )
    cfg_path = tmp_path / "cli_test.toml"
    cfg_path.write_text(cfg.to_toml())

    assert cli.main(["show-config", str(cfg_path), "--format", "json"]) == 0
    out = capsys.readouterr().out
    assert '"cli_test"' in out

    assert cli.main(["run", str(cfg_path), "--num-systems", "6", "--seed", "7"]) == 0
    df = load_runs(tmp_path / "runs" / "cli_test")
    assert len(df) == 6

    paired_out = tmp_path / "paired_study"
    assert (
        cli.main(
            [
                "paired",
                str(cfg_path),
                "--output",
                str(paired_out),
                "--replicates",
                "2",
                "--systems",
                "4",
                "--jobs",
                "1",
            ]
        )
        == 0
    )
    assert (paired_out / "paired_comparison.csv").exists()

    modified_cfg = replace(
        cfg, model=replace(cfg.model, imf=make_test_imf(alpha1=-1.0))
    )
    mod_path = tmp_path / "cli_test_mod.toml"
    mod_path.write_text(modified_cfg.to_toml())
    with pytest.raises(ValueError, match="different configuration"):
        cli.main(
            [
                "paired",
                str(mod_path),
                "--output",
                str(paired_out),
                "--replicates",
                "2",
                "--systems",
                "4",
                "--jobs",
                "1",
                "--resume",
            ]
        )


def test_numerical_settings_dict_round_trip():
    num = NumericalSettings(encounter_xi=1e-5, b_max=50.0, phase_at_pericentre=True)
    assert NumericalSettings.from_dict(num.to_dict()) == num
    with pytest.raises(ValueError, match="Unknown key"):
        NumericalSettings.from_dict({"bad_key": 1.0})


def test_plummer_dict_round_trip_and_repr():
    cluster = make_test_cluster()
    assert Plummer.from_dict(cluster.to_dict()) == cluster
    assert "Plummer(" in repr(cluster)
