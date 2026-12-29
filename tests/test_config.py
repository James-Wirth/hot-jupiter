from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from hj import (
    Cluster,
    ExperimentConfig,
    HJModel,
    IMFConfig,
    LocalEnvironment,
    ModelConfig,
    NumericalSettings,
    PlanetConfig,
    Plummer,
    PlummerConfig,
    PopulationConfig,
    StopCode,
    StoppingConfig,
    cli,
    core,
    evolution,
    sampling,
)
from tests.conftest import make_test_imf, make_test_plummer_config


def test_stopcode_lookup_by_name_and_id():
    assert StopCode["HJ"] is StopCode.HJ
    assert StopCode(StopCode.HJ.value) is StopCode.HJ


def test_plummer_and_imf_require_explicit_parameters():
    with pytest.raises(TypeError):
        Plummer()
    with pytest.raises(TypeError):
        PlummerConfig()
    with pytest.raises(TypeError):
        IMFConfig()
    with pytest.raises(TypeError):
        ModelConfig()


def test_example_toml_loads_and_round_trips(tmp_path):
    example_path = Path(__file__).resolve().parents[1] / "configs" / "example.toml"
    cfg = ExperimentConfig.from_toml(example_path)
    assert cfg.name == "example_cluster_hybrid"
    assert cfg.cluster.N0 == 1.0e6
    assert cfg.imf.alpha1 == -1.3
    assert cfg.imf.alpha2 == -2.3
    assert cfg.planet == PlanetConfig()
    assert cfg.stopping == StoppingConfig()
    assert cfg.population == PopulationConfig()
    assert cfg.numerics == NumericalSettings()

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
    assert cfg.population == PopulationConfig()
    assert cfg.planet == PlanetConfig()
    assert cfg.stopping == StoppingConfig()
    assert cfg.numerics == NumericalSettings()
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
        lambda: make_test_plummer_config(N0=0.0),
        lambda: make_test_plummer_config(A=-1.0),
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

    params = core.imf_kernel_params(imf)
    u = np.linspace(0.0, 1.0 - 1e-12, 2000)
    m3 = np.array([core._sample_m3(float(val), params) for val in u])
    assert np.all(np.isfinite(m3))
    assert m3.min() >= imf.m_min - 1e-12
    assert m3.max() <= imf.m_max + 1e-12
    assert np.all(np.diff(m3) >= -1e-12)


def test_custom_planet_and_stopping_configs_change_outcomes():
    cluster = Plummer.from_config(make_test_plummer_config())
    cfg = ModelConfig(
        imf=make_test_imf(),
        planet=PlanetConfig(mass=2.0e-3, k_p=0.0, tau_p=0.0),
        stopping=StoppingConfig(
            max_hj_period_days=500.0,
            max_wj_period_days=1000.0,
            circularisation_threshold=0.95,
        ),
    )
    state = evolution.sample_initial_conditions(
        8, cluster, np.random.default_rng(1), cfg
    )
    np.testing.assert_allclose(state.m2, 2.0e-3)
    state.a[:] = 0.5
    state.e[:] = 0.5
    evolution.run_simulation(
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


def test_custom_non_plummer_cluster_runs_through_hjmodel(tmp_path):
    cluster = _UniformSphereCluster()
    cfg = ModelConfig(imf=make_test_imf())
    model = HJModel("custom_cluster", tmp_path)
    model.run(50.0, 12, cluster, cfg, hybrid_switch=False, seed=99, n_jobs=1)
    assert len(model.df) == 12
    assert set(model.df["stop_code"]).issubset({sc.value for sc in StopCode})


def test_cli_show_run_and_paired(tmp_path, capsys):
    cfg = ExperimentConfig(
        name="cli_test",
        base_dir=tmp_path / "runs",
        time_myr=0.0,
        num_systems=8,
        cluster=make_test_plummer_config(),
        imf=make_test_imf(),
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
    model = HJModel("cli_test", tmp_path / "runs")
    assert len(model.df) == 6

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

    modified_cfg = replace(cfg, imf=make_test_imf(alpha1=-1.0))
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


def test_plummer_kernel_params_returns_named_tuple():
    cluster = Plummer.from_config(make_test_plummer_config())
    params = core.plummer_kernel_params(cluster)
    assert isinstance(params, core.PlummerKernelParams)
    assert params.r0 == cluster.R0
    assert params.m_fixed == cluster.M_fixed
    assert "Plummer(" in repr(cluster)
