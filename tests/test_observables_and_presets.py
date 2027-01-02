from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from hj import ExperimentConfig, StopCode, simulate_experiment
from hj.plotting import (
    plot_field_vs_cluster_outcomes,
    plot_mass_period,
    plot_obliquity_kraft_break,
)
from hj.stats import (
    field_vs_cluster_summary,
    mass_loss_summary,
    obliquity_summary,
    orbital_period_days,
)


def _make_synthetic_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "a": [0.04, 0.05, 0.03, 0.20, 5.0, -1.0],
            "e": [0.0, 0.0, 0.0, 0.1, 0.3, 1.4],
            "m1": [0.9, 1.0, 1.5, 1.6, 0.8, 1.0],
            "m1_final": [0.9, 1.0, 1.5, 1.6, 0.8, 1.0],
            "m2": [1.0e-3, 1.0e-3, 1.0e-3, 5.0e-4, 1.0e-3, 1.0e-3],
            "m2_final": [1.0e-3, 5.0e-5, 9.5e-4, 4.0e-4, 1.0e-3, 1.0e-3],
            "obliquity": [
                math.radians(5.0),
                math.radians(15.0),
                math.radians(110.0),
                math.radians(60.0),
                math.radians(20.0),
                0.0,
            ],
            "escaped": [0, 1, 0, 1, 0, 1],
            "escape_time": [np.nan, 100.0, np.nan, 300.0, np.nan, 50.0],
            "stop_code": [
                StopCode.HJ.value,
                StopCode.HJ.value,
                StopCode.HJ.value,
                StopCode.WJ.value,
                StopCode.NM.value,
                StopCode.ION.value,
            ],
        }
    )


def test_observational_summaries_for_obliquity_escape_and_mass_loss():
    df = _make_synthetic_df()

    periods = orbital_period_days(df)
    assert np.isfinite(periods.iloc[:5]).all()
    assert np.isnan(periods.iloc[5])
    # 1 M_sun, 0.05 au -> P ~ 365 * 0.05^1.5 ~ 4.08 days
    assert periods.iloc[1] == pytest.approx(
        365.0 * (0.05**1.5) / math.sqrt(1.00005), rel=1e-4
    )

    obl = obliquity_summary(df, include=("HJ", "WJ"), kraft_mass_msun=1.3)
    assert obl.loc["cool", "count"] == 2
    assert obl.loc["hot", "count"] == 2
    assert obl.loc["cool", "mean_deg"] == pytest.approx(10.0)
    assert obl.loc["hot", "mean_deg"] == pytest.approx(85.0)
    assert obl.loc["cool", "misaligned_fraction"] == pytest.approx(0.0)
    assert obl.loc["hot", "misaligned_fraction"] == pytest.approx(1.0)
    assert obl.loc["hot", "retrograde_fraction"] == pytest.approx(0.5)

    fvc = field_vs_cluster_summary(df)
    assert fvc.loc["retained", "count"] == 3
    assert fvc.loc["escaped", "count"] == 3
    assert fvc.loc["escaped", "fraction"] == pytest.approx(0.5)
    assert fvc.loc["escaped", "median_escape_time_myr"] == pytest.approx(100.0)
    assert fvc.loc["retained", "HJ"] == pytest.approx(2.0 / 3.0)
    assert fvc.loc["escaped", "ION"] == pytest.approx(1.0 / 3.0)

    ml = mass_loss_summary(df, include=("HJ", "WJ"))
    assert ml.loc["selected", "count"] == 4
    # 2 of 4 (rows 1 and 3) lost > 10% mass; 1 of 4 (row 1) <= 1e-4 M_sun (Hot Neptune)
    assert ml.loc["selected", "stripped_fraction"] == pytest.approx(0.5)
    assert ml.loc["selected", "hot_neptune_fraction"] == pytest.approx(0.25)


def test_new_observational_plots_render_cleanly():
    df = _make_synthetic_df()
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    plot_obliquity_kraft_break(df, axes[0])
    plot_mass_period(df, axes[1])
    plot_field_vs_cluster_outcomes(df, axes[2])
    assert axes[0].get_xlabel()
    assert axes[1].get_xscale() == "log"
    assert len(axes[2].patches) > 0
    plt.close(fig)


@pytest.mark.parametrize("preset_name", ["ngc6397.toml", "m67.toml", "ymc.toml"])
def test_preset_cluster_configs_roundtrip_and_simulate(tmp_path, preset_name):
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / preset_name
    cfg = ExperimentConfig.from_toml(cfg_path)

    rt_path = tmp_path / f"rt_{preset_name}"
    rt_path.write_text(cfg.to_toml())
    assert ExperimentConfig.from_toml(rt_path) == cfg

    smoke = replace(cfg, num_systems=8, time_myr=10.0, n_jobs=1)
    res = simulate_experiment(smoke)
    assert len(res.df) == 8

    # All new summary helpers work seamlessly on real simulation outputs
    assert len(orbital_period_days(res.df)) == 8
    assert set(obliquity_summary(res.df, include=()).index) == {"cool", "hot", "all"}
    assert set(field_vs_cluster_summary(res.df).index) == {"retained", "escaped", "all"}
    assert mass_loss_summary(res.df, include=()).loc["selected", "count"] == 8
