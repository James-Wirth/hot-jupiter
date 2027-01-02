from __future__ import annotations

import math

import numpy as np

from hj.cluster import Cluster
from hj.config import (
    ArchitectureConfig,
    IMFConfig,
    ModelConfig,
    PlanetConfig,
    PopulationConfig,
)
from hj.types import DAYS_PER_YEAR, State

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
    architecture: ArchitectureConfig | None = None,
) -> np.ndarray:
    pl = PlanetConfig() if planet is None else planet
    arch = ArchitectureConfig() if architecture is None else architecture
    if not arch.sample_planet_mass:
        return np.full(n, pl.mass, dtype=np.float64)
    return _sample_power_law(
        rng.random(n), arch.mass_min_msun, arch.mass_max_msun, arch.mass_slope
    )


def sample_planet_radius(
    m2: np.ndarray,
    planet: PlanetConfig | None = None,
    architecture: ArchitectureConfig | None = None,
) -> np.ndarray:
    pl = PlanetConfig() if planet is None else planet
    arch = ArchitectureConfig() if architecture is None else architecture
    if not arch.mass_radius_relation:
        return np.full(m2.shape, pl.radius, dtype=np.float64)
    return pl.radius * (m2 / pl.mass) ** arch.radius_mass_exp


def _sample_photoevaporated_a_init(
    r_init: np.ndarray,
    rng: np.random.Generator,
    population: PopulationConfig,
    arch: ArchitectureConfig,
) -> np.ndarray:
    a_cap = np.clip(
        arch.evap_a_trunc_ref_au
        * (np.maximum(r_init, 1.0e-6) / arch.evap_r_ref_pc) ** arch.evap_trunc_power,
        population.a_min,
        population.a_max,
    )
    out = np.empty(r_init.shape, dtype=np.float64)
    for i, a_hi in enumerate(a_cap):
        if a_hi <= population.a_min * (1.0 + 1.0e-12):
            out[i] = population.a_min
        else:
            a_br_eff = min(population.a_br, float(a_hi))
            out[i] = _sample_broken_power_law(
                1,
                rng,
                population.a_min,
                a_br_eff,
                float(a_hi),
                population.s1,
                population.s2,
            )[0]
    return out


def sample_initial_conditions(
    n: int, cluster: Cluster, rng: np.random.Generator, config: ModelConfig
) -> State:
    arch = config.architecture
    state = State.empty(n, r_p=config.planet.radius)
    state.lagrange[:] = cluster.sample_lagrange(n_samples=n, t=0.0, rng=rng)
    state.lagrange_final[:] = state.lagrange
    state.e_init[:] = sample_e_init(n, rng, config.population)
    if arch.photoevaporation:
        r0 = np.asarray(cluster.radius(state.lagrange, 0.0), dtype=np.float64)
        state.a_init[:] = _sample_photoevaporated_a_init(
            r0, rng, config.population, arch
        )
    else:
        state.a_init[:] = sample_a_init(n, rng, config.population)
    state.m1[:] = sample_m1(n, rng, config.imf)
    state.m1_final[:] = state.m1
    state.m2[:] = sample_m2(n, rng, config.planet, arch)
    state.m2_final[:] = state.m2
    state.r_p[:] = sample_planet_radius(state.m2, config.planet, arch)
    state.e[:] = state.e_init
    state.a[:] = state.a_init
    if config.tides.coupled_stellar_spin:
        omega0 = 2.0 * math.pi * DAYS_PER_YEAR / config.tides.initial_spin_period_days
        state.omega_star[:] = omega0
    if arch.companion_fraction > 0.0:
        has_comp = rng.random(n) < arch.companion_fraction
        state.comp_active[:] = has_comp.astype(np.int8)
        n_comp = int(np.count_nonzero(has_comp))
        if n_comp > 0:
            ratios = arch.companion_a_ratio_min * (
                arch.companion_a_ratio_max / arch.companion_a_ratio_min
            ) ** rng.random(n_comp)
            state.comp_a[has_comp] = state.a_init[has_comp] * ratios
            state.comp_e[has_comp] = rng.uniform(0.01, 0.1, size=n_comp)
            state.comp_inc[has_comp] = rng.uniform(0.0, 0.05, size=n_comp)
            state.comp_m[has_comp] = sample_m2(n_comp, rng, config.planet, arch)
    return state
