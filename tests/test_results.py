import numpy as np
import pandas as pd
import pytest

from hj.plotting import STOPCODE_COLORS
from hj.stats import filter_outcomes, outcome_probabilities, project_radius
from hj.types import StopCode


def test_stopcode_colors_complete():
    for sc in StopCode:
        assert sc in STOPCODE_COLORS
        assert isinstance(STOPCODE_COLORS[sc], str)
    assert STOPCODE_COLORS[StopCode.HJ] != STOPCODE_COLORS[StopCode.WJ]


def test_outcome_probabilities_normalization():
    hj_rows = [{"r": 10.0, "stop_code": StopCode.HJ.value}] * 5
    td_rows = [{"r": 10.0, "stop_code": StopCode.TD.value}] * 3
    nm_rows = [{"r": 10.0, "stop_code": StopCode.NM.value}] * 2
    df = pd.DataFrame(hj_rows + td_rows + nm_rows)
    probs = outcome_probabilities(df)
    assert pytest.approx(probs["HJ"], rel=1e-3) == 0.5
    assert pytest.approx(probs["TD"], rel=1e-3) == 0.3
    assert pytest.approx(probs["NM"], rel=1e-3) == 0.2
    for label in ["ION", "WJ"]:
        assert pytest.approx(probs[label], abs=1e-6) == 0.0


def test_filter_and_sample_frac_consistency():
    hj_rows = [{"r": 1.0, "stop_code": StopCode.HJ.value}] * 10
    nm_rows = [{"r": 1.0, "stop_code": StopCode.NM.value}] * 90
    df = pd.DataFrame(hj_rows + nm_rows)
    filtered = filter_outcomes(df, include=["HJ"], sample_frac={"NM": 0.5})
    assert all(filtered["stop_code"].isin([StopCode.HJ.value, StopCode.NM.value]))


def test_filter_outcomes_sample_frac_on_empty_dataframe():
    empty = pd.DataFrame(columns=["r", "stop_code"])
    filtered = filter_outcomes(empty, sample_frac={"NM": 0.5})
    assert filtered.empty


def test_project_radius_is_non_mutating_and_bounded():
    r = np.array([1.0, 2.5, 10.0])
    r_proj = project_radius(r, rng=42)
    assert r_proj.shape == r.shape
    assert np.all((r_proj >= 0.0) & (r_proj <= r))
    np.testing.assert_array_equal(r_proj, project_radius(r, rng=42))
