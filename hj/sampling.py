from __future__ import annotations

import math

import numpy as np

from hj.cluster import Cluster
from hj.config import IMFConfig, ModelConfig, PlanetConfig, PopulationConfig
from hj.types import State

__all__ = [
    "sample_e_init",
    "sample_a_init",
    "sample_m1",
    "sample_m2",
    "sample_initial_conditions",
]


def _sample_power_law(
    u: np.ndarray, x_min: float, x_max: float, slope: float
) -> np.ndarray:
    p = slope + 1.0
    if p == 0.0:
        return x_min * (x_max / x_min) ** u
    x_min_p = x_min**p
    return (x_min_p + u * (x_max**p - x_min_p)) ** (1.0 / p)


def _sample_broken_power_law(
    n: int,
    rng: np.random.Generator,
    x_min: float,
    x_br: float,
    x_max: float,
    slope1: float,
    slope2: float,
) -> np.ndarray:
    if x_br <= x_min:
        return _sample_power_law(rng.random(n), x_min, x_max, slope2)
    if x_br >= x_max:
        return _sample_power_law(rng.random(n), x_min, x_max, slope1)
    p1, p2 = slope1 + 1.0, slope2 + 1.0
    i1 = math.log(x_br / x_min) if p1 == 0.0 else (x_br**p1 - x_min**p1) / p1
    scale = x_br ** (slope1 - slope2)
    i2 = (
        scale * math.log(x_max / x_br)
        if p2 == 0.0
        else scale * (x_max**p2 - x_br**p2) / p2
    )
    u, v = rng.random(n), rng.random(n)
    return np.where(
        u < i1 / (i1 + i2),
        _sample_power_law(v, x_min, x_br, slope1),
        _sample_power_law(v, x_br, x_max, slope2),
    )


def sample_e_init(
    n: int,
    rng: np.random.Generator,
    population: PopulationConfig | None = None,
) -> np.ndarray:
    pop = PopulationConfig() if population is None else population
    two_sigma_sq = 2.0 * pop.e_init_rms**2
    f_max = 1.0 - math.exp(-(pop.e_init_max**2) / two_sigma_sq)
    out = np.empty(n, dtype=np.float64)
    filled = 0
    while filled < n:
        need = n - filled
        u = rng.random(int(need * 1.1) + 8)
        cand = np.sqrt(two_sigma_sq * np.log(1.0 / (1.0 - u * f_max)))
        accepted = cand[cand >= pop.e_init_min]
        take = min(accepted.size, need)
        out[filled : filled + take] = accepted[:take]
        filled += take
    return out


def sample_a_init(
    n: int,
    rng: np.random.Generator,
    population: PopulationConfig | None = None,
) -> np.ndarray:
    pop = PopulationConfig() if population is None else population
    return _sample_broken_power_law(
        n, rng, pop.a_min, pop.a_br, pop.a_max, pop.s1, pop.s2
    )


def sample_m1(n: int, rng: np.random.Generator, imf: IMFConfig) -> np.ndarray:
    m_upper = imf.effective_host_m_max
    if m_upper <= imf.m_br:
        return _sample_power_law(rng.random(n), imf.m_min, m_upper, imf.alpha1)
    return _sample_broken_power_law(
        n, rng, imf.m_min, imf.m_br, m_upper, imf.alpha1, imf.alpha2
    )


def sample_m2(
    n: int,
    rng: np.random.Generator,
    planet: PlanetConfig | None = None,
) -> np.ndarray:
    pl = PlanetConfig() if planet is None else planet
    return np.full(n, pl.mass, dtype=np.float64)


def sample_initial_conditions(
    n: int, cluster: Cluster, rng: np.random.Generator, config: ModelConfig
) -> State:
    state = State.empty(n, r_p=config.planet.radius)
    state.lagrange[:] = cluster.sample_lagrange(n_samples=n, t=0.0, rng=rng)
    state.lagrange_final[:] = state.lagrange
    state.e_init[:] = sample_e_init(n, rng, config.population)
    state.a_init[:] = sample_a_init(n, rng, config.population)
    state.m1[:] = sample_m1(n, rng, config.imf)
    state.m1_final[:] = state.m1
    state.m2[:] = sample_m2(n, rng, config.planet)
    state.e[:] = state.e_init
    state.a[:] = state.a_init
    return state
