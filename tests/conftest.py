from __future__ import annotations

import pytest

from hj import IMFConfig, ModelConfig, Plummer, PlummerConfig


def make_test_plummer_config(**overrides) -> PlummerConfig:
    defaults = {
        "N0": 1.0e6,
        "R0": 2.0,
        "A": 5.0e-4,
        "M_avg": 0.6,
        "M0": 8.0e5,
        "M1": 5.0e5,
        "T_AGE": 10000.0,
        "r_max": 100.0,
    }
    defaults.update(overrides)
    return PlummerConfig(**defaults)


def make_test_cluster(**overrides) -> Plummer:
    return Plummer.from_config(make_test_plummer_config(**overrides))


def make_test_imf(**overrides) -> IMFConfig:
    defaults = {
        "m_min": 0.08,
        "m_br": 0.5,
        "m_max": 50.0,
        "alpha1": -1.3,
        "alpha2": -2.3,
    }
    defaults.update(overrides)
    return IMFConfig(**defaults)


def make_test_model_config(**overrides) -> ModelConfig:
    imf = overrides.pop("imf", make_test_imf())
    return ModelConfig(imf=imf, **overrides)


@pytest.fixture
def test_cluster() -> Plummer:
    return make_test_cluster()


@pytest.fixture
def test_model_config() -> ModelConfig:
    return make_test_model_config()
