import numpy as np
import pytest
from scipy.optimize import brentq

from hj import engine


def test_unperturbed_high_eccentricity_binary_preserves_orbit():
    res = engine.eval_encounter(
        10.0, 10.0, 1.0, 1.0, 1.0, 0.99, 1.0, 0.5, 0.001, 0.0, 1e-6, need_state=False
    )
    assert abs(res["final_e"] - 0.99) < 1e-11
    assert abs(res["final_a"] - 1.0) < 1e-10


@pytest.mark.parametrize("eccentricity", [0.0, 0.3, 0.98, 0.9999, 0.999999])
@pytest.mark.parametrize("mean_anomaly", [0.0, 1e-10, 1e-6, 0.001, 0.5, np.pi])
def test_kepler_solution_matches_bracketed_reference(eccentricity, mean_anomaly):
    expected = brentq(
        lambda anomaly: anomaly - eccentricity * np.sin(anomaly) - mean_anomaly,
        0.0,
        np.pi,
        xtol=1e-15,
    )
    actual = engine.solve_kepler(mean_anomaly, eccentricity)
    assert actual == pytest.approx(expected, abs=2e-11)
    assert engine.solve_kepler(-mean_anomaly, eccentricity) == pytest.approx(
        -actual, abs=2e-11
    )


def test_critical_radii_returns_named_bundle():
    m1 = np.array([1.0, 1.2], dtype=np.float64)
    m2 = np.array([0.001, 0.002], dtype=np.float64)

    critical_radii = engine.critical_radii(m1, m2)

    assert isinstance(critical_radii, engine.CriticalRadii)
    td, hj, wj = critical_radii
    np.testing.assert_array_equal(td, critical_radii.td)
    np.testing.assert_array_equal(hj, critical_radii.hj)
    np.testing.assert_array_equal(wj, critical_radii.wj)
