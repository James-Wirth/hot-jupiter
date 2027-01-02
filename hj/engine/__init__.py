from __future__ import annotations

import ctypes
import logging
import math
import os
import shutil
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, NamedTuple

import numpy as np
import rebound

from hj.config import (
    ArchitectureConfig,
    EncounterConfig,
    EvolutionConfig,
    IMFConfig,
    ModelConfig,
    NumericalSettings,
    PlanetConfig,
    StoppingConfig,
    TidalConfig,
)

if TYPE_CHECKING:
    from hj.cluster import Cluster
    from hj.types import State

__all__ = [
    "CriticalRadii",
    "IMFKernelParams",
    "TidalTable",
    "imf_kernel_params",
    "critical_radii",
    "default_tidal_table",
    "is_available",
    "run_full_simulation",
    "solve_kepler",
    "sample_m3",
    "sample_segregated_m3",
    "evolve_perturber_mass",
    "apply_zlk_secular",
    "apply_cluster_tide_secular",
    "apply_gas_disk",
    "apply_planetary_mass_loss",
    "apply_tidal_exact",
    "apply_tidal_extended",
    "eval_encounter",
    "eval_binary_encounter",
]

logger = logging.getLogger(__name__)

_ENGINE_DIR = Path(__file__).resolve().parent
_EXT_PATH = _ENGINE_DIR / f"_engine_c{'.dylib' if sys.platform == 'darwin' else '.so'}"
_LIB: ctypes.CDLL | None = None
_TRIED_LOAD = False

_DP = ctypes.POINTER(ctypes.c_double)
_I8P = ctypes.POINTER(ctypes.c_int8)
_I32P = ctypes.POINTER(ctypes.c_int32)
_U64P = ctypes.POINTER(ctypes.c_uint64)
_I64P = ctypes.POINTER(ctypes.c_int64)
_D = ctypes.c_double
_I = ctypes.c_int

_U_MIN: Final[float] = -12.0  # e ~ 6.1e-6
_U_MAX: Final[float] = 8.0  # 1 - e ~ 5.6e-8
_N_PTS: Final[int] = 4096
_TAB_N_LAG = 256
_TAB_N_T = 64

_DEFAULT_PLANET = PlanetConfig()
_DEFAULT_STOPPING = StoppingConfig()
_DEFAULT_NUMERICS = NumericalSettings()
_DEFAULT_TIDES = TidalConfig()

_FULL_SIM_ARGTYPES = [
    *([_DP] * 13),
    _I32P,
    *([_DP] * 4),
    _I8P,
    _I32P,
    _I8P,
    _DP,
    _I8P,
    _DP,
    _U64P,
    _U64P,
    *([_DP] * 3),
    _I64P,
    _I,
    _I,
    _DP,
    _I,
    _I,
    *([_D] * 4),
    _DP,
    _DP,
    _DP,
    _DP,
    _DP,
    _DP,
    _DP,
    *([_D] * 4),
    *([_DP] * 3),
    _I,
    *([_D] * 5),
    *([_I] * 5),
    _D,
    _I,
    _I,
]


# ---------------------------------------------------------------------------
# Precomputed parameter tables for the C99 kernels
# ---------------------------------------------------------------------------


class CriticalRadii(NamedTuple):
    td: np.ndarray
    hj: np.ndarray
    wj: np.ndarray


class IMFKernelParams(NamedTuple):
    m_min: float
    m_br: float
    m_max: float
    p1: float
    p2: float
    y_crit: float
    m_min_p1: float
    m_br_p1_diff: float
    m_br_p2: float
    m_max_p2_diff: float


class TidalTable(NamedTuple):
    u_min: float
    u_max: float
    du: float
    inv_du: float
    F_vals: np.ndarray
    Fp_vals: np.ndarray
    z_max: float
    u_inv_guess: np.ndarray


def imf_kernel_params(imf: IMFConfig) -> IMFKernelParams:
    p1, p2 = imf.alpha1 + 1.0, imf.alpha2 + 1.0
    if p1 == 0.0:
        m_min_p1, m_br_p1_diff = 0.0, math.log(imf.m_br / imf.m_min)
        i1 = m_br_p1_diff
    else:
        m_min_p1 = imf.m_min**p1
        m_br_p1_diff = imf.m_br**p1 - m_min_p1
        i1 = m_br_p1_diff / p1

    scale = imf.m_br ** (imf.alpha1 - imf.alpha2)
    if imf.m_br == imf.m_max:
        m_br_p2 = m_max_p2_diff = i2 = 0.0
    elif p2 == 0.0:
        m_br_p2, m_max_p2_diff = 0.0, math.log(imf.m_max / imf.m_br)
        i2 = scale * m_max_p2_diff
    else:
        m_br_p2 = imf.m_br**p2
        m_max_p2_diff = imf.m_max**p2 - m_br_p2
        i2 = scale * m_max_p2_diff / p2

    return IMFKernelParams(
        float(imf.m_min),
        float(imf.m_br),
        float(imf.m_max),
        float(p1),
        float(p2),
        float(i1 / (i1 + i2)),
        float(m_min_p1),
        float(m_br_p1_diff),
        float(m_br_p2),
        float(m_max_p2_diff),
    )


def critical_radii(
    m1: np.ndarray,
    m2: np.ndarray,
    planet: PlanetConfig | None = None,
    stopping: StoppingConfig | None = None,
) -> CriticalRadii:
    pl = _DEFAULT_PLANET if planet is None else planet
    st = _DEFAULT_STOPPING if stopping is None else stopping
    m1_arr = np.asarray(m1, dtype=np.float64)
    m2_arr = np.asarray(m2, dtype=np.float64)
    m12 = m1_arr + m2_arr
    return CriticalRadii(
        td=pl.eta * pl.radius * np.cbrt(m1_arr / m2_arr),
        hj=np.cbrt((st.max_hj_period_yr**2) * m12),
        wj=np.cbrt((st.max_wj_period_yr**2) * m12),
    )


def _integrand_u_vec(u: np.ndarray) -> np.ndarray:
    """dF/du = 1 / (sqrt(1 - e^2) * f(e)) with u = ln(e / sqrt(1 - e^2))."""
    e2 = 1.0 / (1.0 + np.exp(-2.0 * u))
    e4 = e2 * e2
    e6 = e4 * e2
    e8 = e4 * e4
    e10 = e8 * e2
    f_e = (
        1.0
        + (45.0 / 14.0) * e2
        + 8.0 * e4
        + (685.0 / 224.0) * e6
        + (255.0 / 448.0) * e8
        + (25.0 / 1792.0) * e10
    ) / (1.0 + 3.0 * e2 + (3.0 / 8.0) * e4)
    one_minus_e2 = 1.0 / (1.0 + np.exp(2.0 * u))
    return 1.0 / (np.sqrt(one_minus_e2) * f_e)


@lru_cache(maxsize=1)
def default_tidal_table() -> TidalTable:
    us = np.linspace(_U_MIN, _U_MAX, _N_PTS, dtype=np.float64)
    du = float(us[1] - us[0])
    Fp_vals = _integrand_u_vec(us)

    # 16-point Gauss-Legendre quadrature per subinterval -> machine precision in ~2 ms
    nodes, weights = np.polynomial.legendre.leggauss(16)
    half = 0.5 * du
    u_quad = 0.5 * (us[:-1] + us[1:])[:, None] + half * nodes[None, :]
    sub_integrals = half * np.sum(_integrand_u_vec(u_quad) * weights[None, :], axis=1)

    F_vals = np.empty(_N_PTS, dtype=np.float64)
    F_vals[0] = 0.0
    np.cumsum(sub_integrals, out=F_vals[1:])

    z_max = float(math.log1p(F_vals[-1]))
    ys = np.expm1(np.linspace(0.0, z_max, _N_PTS, dtype=np.float64))
    u_inv_guess = np.interp(ys, F_vals, us).astype(np.float64, copy=False)
    return TidalTable(_U_MIN, _U_MAX, du, 1.0 / du, F_vals, Fp_vals, z_max, u_inv_guess)


# ---------------------------------------------------------------------------
# C99 shared-library compilation & ctypes bindings
# ---------------------------------------------------------------------------


def _compile_extension(target: Path) -> bool:
    src = _ENGINE_DIR / "sim.c"
    cc = shutil.which("cc") or shutil.which("clang") or shutil.which("gcc")
    if not src.exists() or cc is None:
        return False
    rebound_dir = Path(rebound.__file__).resolve().parent
    librebound = Path(rebound.clibrebound._name).resolve()
    if not (rebound_dir / "rebound.h").exists() or not librebound.exists():
        return False

    tmp_target = target.with_suffix(target.suffix + ".tmp")
    cmd = [
        cc,
        "-O3",
        "-shared",
        "-fPIC",
        f"-I{_ENGINE_DIR}",
        f"-I{rebound_dir}",
        str(src),
        str(librebound),
        f"-Wl,-rpath,{librebound.parent}",
        "-lpthread",
        "-lm",
        "-o",
        str(tmp_target),
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        tmp_target.replace(target)
        return True
    except (OSError, subprocess.CalledProcessError) as exc:
        logger.warning("Failed to compile C engine: %s", exc)
        tmp_target.unlink(missing_ok=True)
        return False


def _load_library() -> ctypes.CDLL | None:
    global _LIB, _TRIED_LOAD
    if _TRIED_LOAD:
        return _LIB
    _TRIED_LOAD = True

    sources = [*_ENGINE_DIR.glob("*.c"), *_ENGINE_DIR.glob("*.h")]
    newest_src = max((p.stat().st_mtime for p in sources), default=0.0)
    if (
        not _EXT_PATH.exists() or newest_src > _EXT_PATH.stat().st_mtime
    ) and not _compile_extension(_EXT_PATH):
        return None
    try:
        lib = ctypes.CDLL(str(_EXT_PATH))
        lib.hj_run_full_simulation.argtypes = _FULL_SIM_ARGTYPES
        lib.hj_run_full_simulation.restype = None

        lib.hj_solve_kepler_c.argtypes = [_D, _D]
        lib.hj_solve_kepler_c.restype = _D

        lib.hj_sample_m3_c.argtypes = [_D, _DP]
        lib.hj_sample_m3_c.restype = _D

        lib.hj_evolve_perturber_mass_c.argtypes = [_D, _D, ctypes.POINTER(_I)]
        lib.hj_evolve_perturber_mass_c.restype = _D

        lib.hj_sample_segregated_m3_c.argtypes = [
            *([_D] * 4),
            _DP,
            *([_D] * 4),
            ctypes.POINTER(_I),
        ]
        lib.hj_sample_segregated_m3_c.restype = _D

        lib.hj_apply_cluster_tide_c.argtypes = [*([_D] * 8)]
        lib.hj_apply_cluster_tide_c.restype = _D

        lib.hj_apply_gas_disk_c.argtypes = [*([_D] * 8), _DP, _DP]
        lib.hj_apply_gas_disk_c.restype = None

        lib.hj_apply_planetary_mass_loss_c.argtypes = [*([_D] * 15), _DP, _DP]
        lib.hj_apply_planetary_mass_loss_c.restype = None

        lib.hj_apply_zlk_c.argtypes = [*([_D] * 8)]
        lib.hj_apply_zlk_c.restype = _D

        lib.hj_apply_tidal_c.argtypes = [
            *([_D] * 13),
            *([_DP] * 3),
            _I,
            _DP,
            _DP,
        ]
        lib.hj_apply_tidal_c.restype = None

        lib.hj_apply_tidal_extended_c.argtypes = [
            *([_D] * 8),
            _DP,
            *([_D] * 4),
            *([_DP] * 3),
            _I,
            *([_DP] * 6),
            ctypes.POINTER(_I),
        ]
        lib.hj_apply_tidal_extended_c.restype = None

        lib.hj_eval_encounter_c.argtypes = [
            *([_D] * 16),
            *([_I] * 4),
            *([_D] * 3),
            _DP,
            _DP,
            _DP,
        ]
        lib.hj_eval_encounter_c.restype = None

        lib.hj_eval_binary_encounter_c.argtypes = [
            *([_D] * 22),
            _I,
            _I,
            _DP,
        ]
        lib.hj_eval_binary_encounter_c.restype = None
        _LIB = lib
    except OSError as exc:
        logger.warning("Failed to load C engine: %s", exc)
        _LIB = None
    return _LIB


def _require_lib() -> ctypes.CDLL:
    lib = _load_library()
    if lib is None:
        raise RuntimeError(
            "Compiled C engine is unavailable (ensure a C compiler such as cc/clang/gcc is installed)"
        )
    return lib


def is_available() -> bool:
    return _load_library() is not None


def _resolve_n_threads(n_jobs: int) -> int:
    cpus = os.cpu_count() or 1
    if n_jobs == -1:
        return cpus
    return max(1, cpus + 1 + n_jobs if n_jobs < -1 else n_jobs)


def _tabulate_cluster(
    cluster: Cluster, lagrange: np.ndarray, time_total: float
) -> tuple[int, int, float, float, float, float, np.ndarray, np.ndarray]:
    lag_min, lag_max = float(lagrange.min()), float(lagrange.max())
    if lag_max > lag_min:
        n_lag = _TAB_N_LAG
        lag_grid = np.linspace(lag_min, lag_max, n_lag, dtype=np.float64)
        inv_dlag = (n_lag - 1) / (lag_max - lag_min)
    else:
        n_lag = 1
        lag_grid = np.array([lag_min], dtype=np.float64)
        inv_dlag = 0.0

    if time_total > 0.0:
        n_t = _TAB_N_T
        t_grid = np.linspace(0.0, time_total, n_t, dtype=np.float64)
        inv_dt = (n_t - 1) / time_total
    else:
        n_t = 1
        t_grid = np.array([0.0], dtype=np.float64)
        inv_dt = 0.0

    lag_mesh, t_mesh = np.meshgrid(lag_grid, t_grid, indexing="ij")
    r_mesh = np.asarray(cluster.radius(lag_mesh, t_mesh), dtype=np.float64)
    env = cluster.local_environment(r_mesh, t_mesh)
    n_tot_grid = np.ascontiguousarray(
        np.broadcast_to(np.asarray(env.n_tot, dtype=np.float64), lag_mesh.shape)
    )
    sigma_v_grid = np.ascontiguousarray(
        np.broadcast_to(np.asarray(env.sigma_v, dtype=np.float64), lag_mesh.shape)
    )
    return n_lag, n_t, lag_min, inv_dlag, 0.0, inv_dt, n_tot_grid, sigma_v_grid


def _pack_tidal_vec(
    planet: PlanetConfig,
    stopping: StoppingConfig,
    tides: TidalConfig,
) -> np.ndarray:
    return np.array(
        [
            planet.k_p,
            planet.tau_p,
            planet.radius,
            stopping.circularisation_threshold,
            planet.eta,
            float(int(tides.chaotic_tides)),
            tides.fmode_omega_tilde,
            tides.fmode_overlap_q,
            tides.chaotic_threshold,
            float(int(tides.tidal_inflation)),
            tides.inflation_efficiency,
            tides.cooling_time_myr,
            tides.binding_kappa,
            tides.max_radius_factor,
            float(int(tides.stellar_tides)),
            tides.stellar_q_prime,
            tides.stellar_radius_exp,
            float(int(tides.coupled_stellar_spin)),
            tides.magnetic_braking_alpha,
            tides.kraft_mass_msun,
            tides.hot_star_q_prime,
            tides.stellar_gyration,
        ],
        dtype=np.float64,
    )


def _imf_mean_mass(imf: IMFConfig) -> float:
    def _pl_int(x0: float, x1: float, slope: float) -> float:
        p = slope + 1.0
        return math.log(x1 / x0) if p == 0.0 else (x1**p - x0**p) / p

    z1 = _pl_int(imf.m_min, imf.m_br, imf.alpha1)
    m1 = _pl_int(imf.m_min, imf.m_br, imf.alpha1 + 1.0)
    if imf.m_br == imf.m_max:
        return m1 / z1
    scale = imf.m_br ** (imf.alpha1 - imf.alpha2)
    z2 = scale * _pl_int(imf.m_br, imf.m_max, imf.alpha2)
    m2 = scale * _pl_int(imf.m_br, imf.m_max, imf.alpha2 + 1.0)
    return (m1 + m2) / (z1 + z2)


def _pack_enc_vec(
    imf: IMFConfig,
    stopping: StoppingConfig,
    enc: EncounterConfig,
) -> np.ndarray:
    m3_mean = _imf_mean_mass(imf) * (
        1.0 + enc.binary_fraction * 0.5 * (1.0 + enc.binary_q_min)
    )
    return np.array(
        [
            float(int(enc.flux_weighted_sampling)),
            enc.r_p_max_over_a,
            enc.r_p_max_floor_au,
            enc.r_p_max_cap_au,
            m3_mean,
            float(int(enc.allow_exchange)),
            float(int(enc.track_obliquity)),
            enc.binary_fraction,
            enc.binary_a_min_au,
            enc.binary_a_max_au,
            enc.binary_q_min,
            stopping.max_hj_period_yr,
            stopping.max_wj_period_yr,
        ],
        dtype=np.float64,
    )


def _pack_evo_vec(
    cluster: Cluster,
    evo: EvolutionConfig,
) -> np.ndarray:
    m_avg = float(getattr(cluster, "M_avg", 0.5))
    lag_max = min(
        1.0 - 1.0e-5, float(cluster.enclosed_mass_fraction(cluster.r_max, 0.0))
    )
    if not (0.0 < lag_max < 1.0):
        lag_max = 1.0 - 1.0e-5
    return np.array(
        [
            float(int(evo.evolving_perturber_imf)),
            evo.ns_retention_fraction,
            evo.bh_retention_fraction,
            float(int(evo.radial_diffusion)),
            evo.relaxation_time_myr,
            evo.mass_segregation_strength,
            m_avg,
            lag_max,
            float(int(evo.host_stellar_evolution)),
            evo.rgb_max_radius_au,
            float(int(evo.cluster_escape)),
            evo.evaporation_time_myr,
            evo.cluster_dissolution_myr,
            evo.escape_lagrange,
            float(int(evo.segregated_perturber_imf)),
            float(int(evo.cluster_tide_secular)),
            evo.cluster_tide_gamma,
        ],
        dtype=np.float64,
    )


def _pack_arch_vec(arch: ArchitectureConfig) -> np.ndarray:
    return np.array(
        [
            float(arch.scattering_orbits),
            float(int(arch.enable_zlk)),
            float(int(arch.gas_disk_damping)),
            arch.disk_lifetime_myr,
            arch.disk_tau_e_myr,
            arch.disk_tau_a_myr,
            arch.disk_inner_edge_au,
            float(int(arch.planetary_mass_loss)),
            arch.xuv_efficiency,
            arch.xuv_sat_time_myr,
            arch.rlof_factor,
            arch.rlof_timescale_myr,
            arch.core_mass_msun,
        ],
        dtype=np.float64,
    )


def run_full_simulation(
    state: State,
    cluster: Cluster,
    time_total: float,
    rng_state: np.ndarray,
    phase_rng_state: np.ndarray,
    config: ModelConfig,
    *,
    plummer_params: tuple[float, ...] | None = None,
    dehnen_params: tuple[float, ...] | None = None,
    hybrid_switch: bool,
    n_jobs: int = -1,
    max_steps: int = 1_000_000,
) -> None:
    lib = _require_lib()
    n = len(state)
    if n == 0:
        return

    dp = lambda a: a.ctypes.data_as(_DP)  # noqa: E731
    if plummer_params is not None:
        cluster_kind = 0
        cluster_vec = np.asarray(plummer_params, dtype=np.float64)
        cluster_ptr = dp(cluster_vec)
        n_lag = n_t = 0
        lag_min = inv_dlag = t_min = inv_dt = 0.0
        n_tot_ptr = sigma_v_ptr = _DP()
    elif dehnen_params is not None:
        cluster_kind = 2
        cluster_vec = np.asarray(dehnen_params, dtype=np.float64)
        cluster_ptr = dp(cluster_vec)
        n_lag = n_t = 0
        lag_min = inv_dlag = t_min = inv_dt = 0.0
        n_tot_ptr = sigma_v_ptr = _DP()
    else:
        cluster_kind = 1
        cluster_ptr = _DP()
        (
            n_lag,
            n_t,
            lag_min,
            inv_dlag,
            t_min,
            inv_dt,
            n_tot_grid,
            sigma_v_grid,
        ) = _tabulate_cluster(cluster, state.lagrange, float(time_total))
        n_tot_ptr, sigma_v_ptr = dp(n_tot_grid), dp(sigma_v_grid)

    num, pl, st, td, ec, ev, ar = (
        config.numerics,
        config.planet,
        config.stopping,
        config.tides,
        config.encounters,
        config.evolution,
        config.architecture,
    )
    imf_vec = np.asarray(imf_kernel_params(config.imf), dtype=np.float64)
    tidal_vec = _pack_tidal_vec(pl, st, td)
    enc_vec = _pack_enc_vec(config.imf, st, ec)
    evo_vec = _pack_evo_vec(cluster, ev)
    arch_vec = _pack_arch_vec(ar)
    r_p0 = np.ascontiguousarray(state.r_p, dtype=np.float64).copy()
    r_td, r_hj, r_wj = (
        np.ascontiguousarray(arr, dtype=np.float64)
        for arr in critical_radii(state.m1, state.m2, pl, st)
    )
    if ar.mass_radius_relation:
        r_td = np.ascontiguousarray(
            pl.eta * r_p0 * np.cbrt(state.m1 / state.m2), dtype=np.float64
        )
    tbl = default_tidal_table()
    # Longest-Processing-Time-first ordering: densest core systems first
    order_idx = np.argsort(state.lagrange).astype(np.int64, copy=False)

    lib.hj_run_full_simulation(
        dp(state.e),
        dp(state.a),
        dp(state.r_p),
        dp(r_p0),
        dp(state.m1),
        dp(state.m1_final),
        dp(state.m2),
        dp(state.m2_final),
        dp(state.lagrange),
        dp(state.lagrange_final),
        dp(state.t),
        dp(state.obliquity),
        dp(state.omega_star),
        state.n_exchanges.ctypes.data_as(_I32P),
        dp(state.comp_a),
        dp(state.comp_e),
        dp(state.comp_inc),
        dp(state.comp_m),
        state.comp_active.ctypes.data_as(_I8P),
        state.n_scatterings.ctypes.data_as(_I32P),
        state.escaped.ctypes.data_as(_I8P),
        dp(state.escape_time),
        state.stop_code.ctypes.data_as(_I8P),
        dp(state.stop_time),
        rng_state.ctypes.data_as(_U64P),
        phase_rng_state.ctypes.data_as(_U64P),
        dp(r_td),
        dp(r_hj),
        dp(r_wj),
        order_idx.ctypes.data_as(_I64P),
        n,
        cluster_kind,
        cluster_ptr,
        n_lag,
        n_t,
        lag_min,
        inv_dlag,
        t_min,
        inv_dt,
        n_tot_ptr,
        sigma_v_ptr,
        dp(imf_vec),
        dp(tidal_vec),
        dp(enc_vec),
        dp(evo_vec),
        dp(arch_vec),
        tbl.u_min,
        tbl.u_max,
        tbl.du,
        tbl.z_max,
        dp(tbl.F_vals),
        dp(tbl.Fp_vals),
        dp(tbl.u_inv_guess),
        len(tbl.F_vals),
        float(num.b_max),
        float(num.tidal_threshold),
        float(num.slow_threshold),
        float(num.encounter_xi),
        float(num.ias15_epsilon),
        int(num.phase_at_pericentre),
        int(num.nbody_early_exit),
        int(hybrid_switch),
        int(td.encounter_gr),
        int(td.encounter_tides),
        float(time_total),
        int(max_steps),
        _resolve_n_threads(n_jobs),
    )


def solve_kepler(mean_anom: float, e: float) -> float:
    return float(_require_lib().hj_solve_kepler_c(float(mean_anom), float(e)))


def sample_m3(u: float, imf: IMFKernelParams) -> float:
    imf_vec = np.asarray(imf, dtype=np.float64)
    return float(_require_lib().hj_sample_m3_c(float(u), imf_vec.ctypes.data_as(_DP)))


def evolve_perturber_mass(m_zams: float, t_myr: float) -> tuple[float, int]:
    """Return (mass_now, kind) where kind: 0=MS, 1=WD, 2=NS, 3=BH."""
    kind = _I()
    mass = float(
        _require_lib().hj_evolve_perturber_mass_c(
            float(m_zams), float(t_myr), ctypes.byref(kind)
        )
    )
    return mass, int(kind.value)


def sample_segregated_m3(
    u_comp: float,
    u_mass: float,
    lagrange: float,
    t_myr: float,
    imf: IMFKernelParams,
    *,
    m_avg: float = 0.5,
    beta_seg: float = 0.5,
    ns_ret: float = 0.1,
    bh_ret: float = 0.25,
) -> tuple[float, int]:
    """Return (mass_now, kind) from the 5-component mass-segregated perturber IMF."""
    imf_vec = np.asarray(imf, dtype=np.float64)
    kind = _I()
    mass = float(
        _require_lib().hj_sample_segregated_m3_c(
            float(u_comp),
            float(u_mass),
            float(lagrange),
            float(t_myr),
            imf_vec.ctypes.data_as(_DP),
            float(m_avg),
            float(beta_seg),
            float(ns_ret),
            float(bh_ret),
            ctypes.byref(kind),
        )
    )
    return mass, int(kind.value)


def apply_cluster_tide_secular(
    e: float,
    a: float,
    m1: float,
    n_tot: float,
    m_avg: float,
    cos_inc_cl: float,
    gamma_tide: float,
    dt_myr: float,
) -> float:
    return float(
        _require_lib().hj_apply_cluster_tide_c(
            float(e),
            float(a),
            float(m1),
            float(n_tot),
            float(m_avg),
            float(cos_inc_cl),
            float(gamma_tide),
            float(dt_myr),
        )
    )


def apply_gas_disk(
    e: float,
    a: float,
    t0: float,
    t1: float,
    *,
    t_disk: float = 5.0,
    tau_e_myr: float = 0.1,
    tau_a_myr: float = 3.0,
    a_inner_au: float = 0.05,
) -> tuple[float, float]:
    out_e, out_a = _D(), _D()
    _require_lib().hj_apply_gas_disk_c(
        float(e),
        float(a),
        float(t0),
        float(t1),
        float(t_disk),
        float(tau_e_myr),
        float(tau_a_myr),
        float(a_inner_au),
        ctypes.byref(out_e),
        ctypes.byref(out_a),
    )
    return float(out_e.value), float(out_a.value)


def apply_planetary_mass_loss(
    m2: float,
    r_p: float,
    m1: float,
    a: float,
    e: float,
    t0: float,
    t1: float,
    *,
    r_p0: float | None = None,
    m2_init: float | None = None,
    eta: float = 2.7,
    xuv_efficiency: float = 0.1,
    xuv_sat_time_myr: float = 100.0,
    rlof_factor: float = 2.0,
    rlof_timescale_myr: float = 10.0,
    core_mass_msun: float = 3.0e-5,
) -> tuple[float, float]:
    out_m2, out_rp = _D(), _D()
    _require_lib().hj_apply_planetary_mass_loss_c(
        float(m2),
        float(r_p),
        float(r_p if r_p0 is None else r_p0),
        float(m2 if m2_init is None else m2_init),
        float(m1),
        float(a),
        float(e),
        float(eta),
        float(t0),
        float(t1),
        float(xuv_efficiency),
        float(xuv_sat_time_myr),
        float(rlof_factor),
        float(rlof_timescale_myr),
        float(core_mass_msun),
        ctypes.byref(out_m2),
        ctypes.byref(out_rp),
    )
    return float(out_m2.value), float(out_rp.value)


def apply_zlk_secular(
    e: float,
    a: float,
    m1: float,
    a_c: float,
    e_c: float,
    m_c: float,
    inc_mut: float,
    dt_myr: float,
) -> float:
    return float(
        _require_lib().hj_apply_zlk_c(
            float(e),
            float(a),
            float(m1),
            float(a_c),
            float(e_c),
            float(m_c),
            float(inc_mut),
            float(dt_myr),
        )
    )


def apply_tidal_exact(
    e: float,
    a: float,
    m1: float,
    m2: float,
    dt_total: float,
    k_p: float,
    tau_p: float,
    r_p: float,
    e_floor: float,
    table: TidalTable | None = None,
) -> tuple[float, float]:
    tbl = default_tidal_table() if table is None else table
    out_e, out_a = _D(), _D()
    _require_lib().hj_apply_tidal_c(
        float(e),
        float(a),
        float(m1),
        float(m2),
        float(dt_total),
        float(k_p),
        float(tau_p),
        float(r_p),
        float(e_floor),
        tbl.u_min,
        tbl.u_max,
        tbl.du,
        tbl.z_max,
        tbl.F_vals.ctypes.data_as(_DP),
        tbl.Fp_vals.ctypes.data_as(_DP),
        tbl.u_inv_guess.ctypes.data_as(_DP),
        len(tbl.F_vals),
        ctypes.byref(out_e),
        ctypes.byref(out_a),
    )
    return float(out_e.value), float(out_a.value)


def apply_tidal_extended(
    e: float,
    a: float,
    m1: float,
    m2: float,
    dt_total: float,
    *,
    r_p: float | None = None,
    omega_star: float = 0.0,
    obliquity: float = 0.0,
    planet: PlanetConfig | None = None,
    stopping: StoppingConfig | None = None,
    tides: TidalConfig | None = None,
    table: TidalTable | None = None,
) -> dict[str, Any]:
    pl = _DEFAULT_PLANET if planet is None else planet
    st = _DEFAULT_STOPPING if stopping is None else stopping
    td = _DEFAULT_TIDES if tides is None else tides
    tbl = default_tidal_table() if table is None else table
    tidal_vec = _pack_tidal_vec(pl, st, td)
    r_p_in = pl.radius if r_p is None else float(r_p)
    out_e, out_a, out_rp, out_om, out_psi, out_dt = _D(), _D(), _D(), _D(), _D(), _D()
    out_td = _I()
    _require_lib().hj_apply_tidal_extended_c(
        float(e),
        float(a),
        r_p_in,
        float(omega_star),
        float(obliquity),
        float(m1),
        float(m2),
        float(dt_total),
        tidal_vec.ctypes.data_as(_DP),
        tbl.u_min,
        tbl.u_max,
        tbl.du,
        tbl.z_max,
        tbl.F_vals.ctypes.data_as(_DP),
        tbl.Fp_vals.ctypes.data_as(_DP),
        tbl.u_inv_guess.ctypes.data_as(_DP),
        len(tbl.F_vals),
        ctypes.byref(out_e),
        ctypes.byref(out_a),
        ctypes.byref(out_rp),
        ctypes.byref(out_om),
        ctypes.byref(out_psi),
        ctypes.byref(out_dt),
        ctypes.byref(out_td),
    )
    return {
        "e": float(out_e.value),
        "a": float(out_a.value),
        "r_p": float(out_rp.value),
        "omega_star": float(out_om.value),
        "obliquity": float(out_psi.value),
        "dt_used": float(out_dt.value),
        "hit_td": bool(out_td.value),
    }


def eval_encounter(
    v_infty: float,
    b: float,
    lan: float,
    inc: float,
    aop: float,
    e: float,
    a: float,
    m1: float,
    m2: float,
    m3: float,
    mean_anom: float = 0.0,
    *,
    xi: float = _DEFAULT_NUMERICS.encounter_xi,
    epsilon: float = _DEFAULT_NUMERICS.ias15_epsilon,
    tidal_threshold: float = _DEFAULT_NUMERICS.tidal_threshold,
    slow_threshold: float = _DEFAULT_NUMERICS.slow_threshold,
    phase_at_pericentre: bool = False,
    integrate: bool = True,
    need_state: bool = True,
    encounter_gr: bool = False,
    encounter_tides: bool = False,
    planet: PlanetConfig | None = None,
    r_p: float | None = None,
) -> dict[str, Any]:
    if not 0.0 < xi < 1.0 or not np.isfinite(epsilon) or epsilon <= 0.0:
        raise ValueError("Require 0 < xi < 1 and finite epsilon > 0")
    pl = _DEFAULT_PLANET if planet is None else planet
    r_p_eff = pl.radius if r_p is None else float(r_p)
    init18 = np.empty(18, dtype=np.float64) if need_state else None
    final18 = np.empty(18, dtype=np.float64) if (need_state and integrate) else None
    scalars = np.empty(12, dtype=np.float64)
    _require_lib().hj_eval_encounter_c(
        float(v_infty),
        float(b),
        float(lan),
        float(inc),
        float(aop),
        float(e),
        float(a),
        float(m1),
        float(m2),
        float(m3),
        float(mean_anom),
        float(xi),
        float(_DEFAULT_NUMERICS.encounter_xi),
        float(epsilon),
        float(tidal_threshold),
        float(slow_threshold),
        int(phase_at_pericentre),
        int(integrate),
        int(encounter_gr),
        int(encounter_tides),
        float(pl.k_p),
        float(pl.tau_p),
        r_p_eff,
        init18.ctypes.data_as(_DP) if init18 is not None else _DP(),
        final18.ctypes.data_as(_DP) if final18 is not None else _DP(),
        scalars.ctypes.data_as(_DP),
    )
    return {
        "duration": float(scalars[0]),
        "base_duration": float(scalars[1]),
        "r_p": float(scalars[2]),
        "analytic_valid": bool(scalars[3]),
        "analytic_delta_e": float(scalars[4]),
        "init_M": float(scalars[5]),
        "init_n": float(scalars[6]),
        "final_e": float(scalars[7]),
        "final_a": float(scalars[8]),
        "perturber_bound": bool(scalars[9]),
        "analytic_obliquity": float(scalars[10]),
        "nbody_obliquity": float(scalars[11]),
        "init_state": init18,
        "final_state": final18,
    }


def eval_binary_encounter(
    v_infty: float,
    b: float,
    lan: float,
    inc: float,
    aop: float,
    e: float,
    a: float,
    m1: float,
    m2: float,
    m3a: float,
    m3b: float,
    a_bin: float,
    e_bin: float,
    lan_b: float = 0.0,
    inc_b: float = 0.0,
    aop_b: float = 0.0,
    mean_anom_b: float = 0.0,
    mean_anom: float = 0.0,
    *,
    xi: float = _DEFAULT_NUMERICS.encounter_xi,
    epsilon: float = _DEFAULT_NUMERICS.ias15_epsilon,
    tidal_threshold: float = _DEFAULT_NUMERICS.tidal_threshold,
    slow_threshold: float = _DEFAULT_NUMERICS.slow_threshold,
    phase_at_pericentre: bool = False,
    allow_exchange: bool = False,
) -> dict[str, Any]:
    if not 0.0 < xi < 1.0 or not np.isfinite(epsilon) or epsilon <= 0.0:
        raise ValueError("Require 0 < xi < 1 and finite epsilon > 0")
    scalars = np.empty(6, dtype=np.float64)
    _require_lib().hj_eval_binary_encounter_c(
        float(v_infty),
        float(b),
        float(lan),
        float(inc),
        float(aop),
        float(e),
        float(a),
        float(m1),
        float(m2),
        float(m3a),
        float(m3b),
        float(a_bin),
        float(e_bin),
        float(lan_b),
        float(inc_b),
        float(aop_b),
        float(mean_anom_b),
        float(mean_anom),
        float(xi),
        float(epsilon),
        float(tidal_threshold),
        float(slow_threshold),
        int(phase_at_pericentre),
        int(allow_exchange),
        scalars.ctypes.data_as(_DP),
    )
    return {
        "duration": float(scalars[0]),
        "r_p": float(scalars[1]),
        "final_e": float(scalars[2]),
        "final_a": float(scalars[3]),
        "exchanged": bool(scalars[4]),
        "new_m1": float(scalars[5]),
    }
