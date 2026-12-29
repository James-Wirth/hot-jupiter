from __future__ import annotations

import math
from contextlib import nullcontext
from typing import Final

import numpy as np
from joblib import Parallel, delayed

from hj import core, sampling
from hj.clusters import Cluster, Plummer
from hj.config import ModelConfig, NumericalSettings
from hj.state import STOP_UNSET, State

__all__ = ["run_simulation", "sample_initial_conditions"]

_NBODY_SERIAL_CUTOFF: Final[int] = 8
_MAX_STEPS: int = 1_000_000
_DEFAULT_NUMERICS = NumericalSettings()


def sample_initial_conditions(
    n: int,
    cluster: Cluster,
    rng: np.random.Generator,
    config: ModelConfig,
) -> State:
    state = State.empty(n)
    state.lagrange[:] = cluster.sample_lagrange(n_samples=n, t=0.0, rng=rng)
    state.e_init[:] = sampling.sample_e_init(n, rng, config.population)
    state.a_init[:] = sampling.sample_a_init(n, rng, config.population)
    state.m1[:] = sampling.sample_m1(n, rng, config.imf)
    state.m2[:] = sampling.sample_m2(n, rng, config.planet)
    state.e[:] = state.e_init
    state.a[:] = state.a_init
    return state


def _empty_encounter_params(n: int) -> core.EncounterParams:
    return core.EncounterParams(
        needs_nbody=np.zeros(n, dtype=np.bool_),
        v=np.empty(n, dtype=np.float64),
        b=np.empty(n, dtype=np.float64),
        lan=np.empty(n, dtype=np.float64),
        inc=np.empty(n, dtype=np.float64),
        aop=np.empty(n, dtype=np.float64),
        m3=np.empty(n, dtype=np.float64),
    )


def _sample_encounter_variates(
    n: int, rng: np.random.Generator
) -> core.EncounterVariates:
    u_wt = rng.random(n)
    u_b = rng.random(n)
    u_lan = rng.random(n)
    u_aop = rng.random(n)
    u_inc = rng.random(n)
    u_m3 = rng.random(n)
    n_xyz = rng.standard_normal((3, n))
    return core.EncounterVariates(
        u_wt=u_wt,
        u_b=u_b,
        u_lan=u_lan,
        u_aop=u_aop,
        u_inc=u_inc,
        u_m3=u_m3,
        n_x=n_xyz[0],
        n_y=n_xyz[1],
        n_z=n_xyz[2],
    )


def _nbody_one(
    args: tuple[float, ...], numerics: NumericalSettings
) -> tuple[float, float]:
    return core.nbody_encounter_de(
        *args,
        xi=numerics.encounter_xi,
        epsilon=numerics.ias15_epsilon,
        phase_at_pericentre=numerics.phase_at_pericentre,
    )


def _batch_nbody(
    parallel: Parallel | None,
    idx: np.ndarray,
    state: State,
    encounter_params: core.EncounterParams,
    mean_anoms: np.ndarray,
    numerics: NumericalSettings = _DEFAULT_NUMERICS,
) -> tuple[np.ndarray, np.ndarray]:
    m = idx.size
    args_list = [
        (
            float(encounter_params.v[i]),
            float(encounter_params.b[i]),
            float(encounter_params.lan[i]),
            float(encounter_params.inc[i]),
            float(encounter_params.aop[i]),
            float(state.e[i]),
            float(state.a[i]),
            float(state.m1[i]),
            float(state.m2[i]),
            float(encounter_params.m3[i]),
            float(mean_anoms[i]),
        )
        for i in idx
    ]

    if parallel is None or m < _NBODY_SERIAL_CUTOFF:
        results = [_nbody_one(args, numerics) for args in args_list]
    else:
        results = parallel(delayed(_nbody_one)(args, numerics) for args in args_list)

    de = np.fromiter((r[0] for r in results), dtype=np.float64, count=m)
    da = np.fromiter((r[1] for r in results), dtype=np.float64, count=m)
    return de, da


def _evaluate_cluster_env(
    cluster: Cluster,
    lagrange: np.ndarray,
    t: np.ndarray,
    active_idx: np.ndarray,
    n_tot_out: np.ndarray,
    sigma_v_out: np.ndarray,
) -> None:
    active_l = lagrange[active_idx]
    active_t = t[active_idx]
    try:
        r = cluster.radius(active_l, active_t)
        env = cluster.local_environment(r, active_t)
        n_tot_out[active_idx] = env.n_tot
        sigma_v_out[active_idx] = env.sigma_v
    except (TypeError, ValueError):
        for i in active_idx:
            idx_i = int(i)
            ri = cluster.radius(float(lagrange[idx_i]), float(t[idx_i]))
            env = cluster.local_environment(ri, float(t[idx_i]))
            n_tot_out[idx_i] = float(env.n_tot)
            sigma_v_out[idx_i] = float(env.sigma_v)


def run_simulation(
    state: State,
    cluster: Cluster,
    time_total: float,
    rng: np.random.Generator,
    config: ModelConfig,
    hybrid_switch: bool = True,
    n_jobs: int = -1,
    *,
    phase_rng: np.random.Generator | None = None,
) -> None:
    n = len(state)
    numerics = config.numerics
    critical_radii = core.critical_radii(
        state.m1, state.m2, config.planet, config.stopping
    )
    imf_params = core.imf_kernel_params(config.imf)
    tidal_params = core.tidal_kernel_params(config.planet, config.stopping)
    step_params = core.step_kernel_params(numerics)
    circ_threshold = tidal_params.e_floor

    is_plummer = isinstance(cluster, Plummer)
    plummer_static = core.plummer_kernel_params(cluster) if is_plummer else None
    n_tot_arr = None if is_plummer else np.empty(n, dtype=np.float64)
    sigma_v_arr = None if is_plummer else np.empty(n, dtype=np.float64)

    encounter_params = _empty_encounter_params(n)
    if phase_rng is None:
        phase_rng = np.random.default_rng(rng.integers(0, 2**63))

    active_idx = np.flatnonzero(state.stop_code == STOP_UNSET).astype(
        np.int64, copy=False
    )
    n_active = int(active_idx.shape[0])
    nbody_idx = np.empty(n, dtype=np.int64) if hybrid_switch else None

    parallel_ctx = (
        Parallel(n_jobs=n_jobs, backend="loky", batch_size=1)
        if hybrid_switch and n_jobs != 1
        else nullcontext(None)
    )

    with parallel_ctx as parallel:
        for _ in range(_MAX_STEPS):
            if n_active == 0:
                break

            encounter_variates = _sample_encounter_variates(n, rng)
            mean_anoms = (
                phase_rng.uniform(-math.pi, math.pi, size=n) if hybrid_switch else None
            )

            if is_plummer:
                core.step(
                    e_arr=state.e,
                    a_arr=state.a,
                    m1_arr=state.m1,
                    m2_arr=state.m2,
                    lagrange_arr=state.lagrange,
                    t_arr=state.t,
                    stop_code_arr=state.stop_code,
                    stop_time_arr=state.stop_time,
                    plummer_static=plummer_static,
                    critical_radii=critical_radii,
                    time_total=time_total,
                    hybrid_switch=hybrid_switch,
                    encounter_variates=encounter_variates,
                    encounter_params=encounter_params,
                    imf_params=imf_params,
                    tidal_params=tidal_params,
                    step_params=step_params,
                    active_idx=active_idx,
                    n_active=n_active,
                )
            else:
                _evaluate_cluster_env(
                    cluster,
                    state.lagrange,
                    state.t,
                    active_idx[:n_active],
                    n_tot_arr,
                    sigma_v_arr,
                )
                core.step_with_env(
                    e_arr=state.e,
                    a_arr=state.a,
                    m1_arr=state.m1,
                    m2_arr=state.m2,
                    n_tot_arr=n_tot_arr,
                    sigma_v_arr=sigma_v_arr,
                    t_arr=state.t,
                    stop_code_arr=state.stop_code,
                    stop_time_arr=state.stop_time,
                    critical_radii=critical_radii,
                    time_total=time_total,
                    hybrid_switch=hybrid_switch,
                    encounter_variates=encounter_variates,
                    encounter_params=encounter_params,
                    imf_params=imf_params,
                    tidal_params=tidal_params,
                    step_params=step_params,
                    active_idx=active_idx,
                    n_active=n_active,
                )

            if hybrid_switch:
                n_nbody = core.collect_nbody_indices(
                    active_idx, n_active, encounter_params.needs_nbody, nbody_idx
                )
                if n_nbody:
                    idx = nbody_idx[:n_nbody]
                    de, da = _batch_nbody(
                        parallel=parallel,
                        idx=idx,
                        state=state,
                        encounter_params=encounter_params,
                        mean_anoms=mean_anoms,
                        numerics=numerics,
                    )
                    state.e[idx] += de
                    state.a[idx] += da
                    core.recheck_stop(
                        idx=idx,
                        e_arr=state.e,
                        a_arr=state.a,
                        t_arr=state.t,
                        stop_code_arr=state.stop_code,
                        stop_time_arr=state.stop_time,
                        critical_radii=critical_radii,
                        time_total=time_total,
                        circ_threshold=circ_threshold,
                    )

            n_active = core.compact_active(active_idx, n_active, state.stop_code)
        else:
            if n_active > 0:
                raise RuntimeError(
                    f"Reached {_MAX_STEPS} steps with {n_active} active systems"
                )
