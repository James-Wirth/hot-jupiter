from __future__ import annotations

import math
from typing import TYPE_CHECKING, Final, NamedTuple

import numpy as np
import rebound
from numba import njit, prange

from hj.config import IMFConfig, NumericalSettings, PlanetConfig, StoppingConfig
from hj.constants import A_OVER_RH, AU_PER_PC, G
from hj.state import STOP_UNSET, StopCode

if TYPE_CHECKING:
    from hj.clusters import Plummer

__all__ = [
    "IAS15_ADAPTIVE_MODE",
    "IAS15_MIN_DT",
    "CriticalRadii",
    "EncounterVariates",
    "EncounterParams",
    "IMFKernelParams",
    "TidalKernelParams",
    "PlummerKernelParams",
    "StepKernelParams",
    "imf_kernel_params",
    "tidal_kernel_params",
    "plummer_kernel_params",
    "step_kernel_params",
    "critical_radii",
    "compact_active",
    "collect_nbody_indices",
    "step",
    "step_with_env",
    "recheck_stop",
    "nbody_encounter_de",
]


class CriticalRadii(NamedTuple):
    td: np.ndarray
    hj: np.ndarray
    wj: np.ndarray


class EncounterVariates(NamedTuple):
    u_wt: np.ndarray
    u_b: np.ndarray
    u_lan: np.ndarray
    u_aop: np.ndarray
    u_inc: np.ndarray
    u_m3: np.ndarray
    n_x: np.ndarray
    n_y: np.ndarray
    n_z: np.ndarray


class EncounterParams(NamedTuple):
    needs_nbody: np.ndarray
    v: np.ndarray
    b: np.ndarray
    lan: np.ndarray
    inc: np.ndarray
    aop: np.ndarray
    m3: np.ndarray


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


class TidalKernelParams(NamedTuple):
    k_p: float
    tau_p: float
    r_p: float
    e_floor: float


class PlummerKernelParams(NamedTuple):
    r0: float
    expansion_rate: float
    m_fixed: float
    inv_m_avg_e6: float
    m0: float
    m1: float
    t_age: float


class StepKernelParams(NamedTuple):
    tidal_step_fraction: float
    b_max: float
    tidal_threshold: float
    slow_threshold: float


IAS15_ADAPTIVE_MODE: Final[int] = 2
IAS15_MIN_DT: Final[float] = 0.0

_TWO_PI: Final[float] = 2.0 * math.pi
_SQRT_2: Final[float] = math.sqrt(2.0)
_EPS15: Final[float] = 1.0e-15
_EPS16: Final[float] = 1.0e-16
_ADJUSTED_GAMMA: Final[float] = 3.21  # Encounter rate prefactor at b_max = 75 au
_REFERENCE_B_MAX: Final[float] = 75.0  # au
_STEP_PARALLEL_CUTOFF: Final[int] = 1024

_DEFAULT_PLANET = PlanetConfig()
_DEFAULT_STOPPING = StoppingConfig()
_DEFAULT_NUMERICS = NumericalSettings()

_DEFAULT_K_P: Final[float] = _DEFAULT_PLANET.k_p
_DEFAULT_TAU_P: Final[float] = _DEFAULT_PLANET.tau_p
_DEFAULT_R_P: Final[float] = _DEFAULT_PLANET.radius
_DEFAULT_CIRC_THRESHOLD: Final[float] = _DEFAULT_STOPPING.circularisation_threshold
_DEFAULT_XI: Final[float] = _DEFAULT_NUMERICS.encounter_xi
_DEFAULT_IAS15_EPSILON: Final[float] = _DEFAULT_NUMERICS.ias15_epsilon
_DEFAULT_TIDAL_STEP_FRACTION: Final[float] = _DEFAULT_NUMERICS.tidal_step_fraction
_DEFAULT_T_MIN: Final[float] = _DEFAULT_NUMERICS.tidal_threshold
_DEFAULT_S_MIN: Final[float] = _DEFAULT_NUMERICS.slow_threshold

_DEFAULT_TIDAL_PARAMS = TidalKernelParams(
    k_p=_DEFAULT_K_P,
    tau_p=_DEFAULT_TAU_P,
    r_p=_DEFAULT_R_P,
    e_floor=_DEFAULT_CIRC_THRESHOLD,
)
_DEFAULT_STEP_PARAMS = StepKernelParams(
    tidal_step_fraction=_DEFAULT_TIDAL_STEP_FRACTION,
    b_max=_DEFAULT_NUMERICS.b_max,
    tidal_threshold=_DEFAULT_T_MIN,
    slow_threshold=_DEFAULT_S_MIN,
)
_DUMMY_PLUMMER_PARAMS = PlummerKernelParams(
    r0=1.0,
    expansion_rate=0.0,
    m_fixed=1.0,
    inv_m_avg_e6=1.0,
    m0=1.0,
    m1=1.0,
    t_age=1.0,
)
_EMPTY_F64: np.ndarray = np.empty(0, dtype=np.float64)


def imf_kernel_params(imf: IMFConfig) -> IMFKernelParams:
    p1 = imf.alpha1 + 1.0
    p2 = imf.alpha2 + 1.0

    if p1 == 0.0:
        i1 = math.log(imf.m_br / imf.m_min)
        m_min_p1 = 0.0
        m_br_p1_diff = i1
    else:
        m_min_p1 = imf.m_min**p1
        m_br_p1_diff = imf.m_br**p1 - m_min_p1
        i1 = m_br_p1_diff / p1

    if imf.m_br == imf.m_max:
        i2 = 0.0
        m_br_p2 = 0.0
        m_max_p2_diff = 0.0
    elif p2 == 0.0:
        m_br_p2 = 0.0
        m_max_p2_diff = math.log(imf.m_max / imf.m_br)
        i2 = (imf.m_br ** (imf.alpha1 - imf.alpha2)) * m_max_p2_diff
    else:
        m_br_p2 = imf.m_br**p2
        m_max_p2_diff = imf.m_max**p2 - m_br_p2
        i2 = (imf.m_br ** (imf.alpha1 - imf.alpha2)) * m_max_p2_diff / p2

    y_crit = i1 / (i1 + i2)
    return IMFKernelParams(
        m_min=float(imf.m_min),
        m_br=float(imf.m_br),
        m_max=float(imf.m_max),
        p1=float(p1),
        p2=float(p2),
        y_crit=float(y_crit),
        m_min_p1=float(m_min_p1),
        m_br_p1_diff=float(m_br_p1_diff),
        m_br_p2=float(m_br_p2),
        m_max_p2_diff=float(m_max_p2_diff),
    )


def tidal_kernel_params(
    planet: PlanetConfig | None = None,
    stopping: StoppingConfig | None = None,
) -> TidalKernelParams:
    pl = _DEFAULT_PLANET if planet is None else planet
    st = _DEFAULT_STOPPING if stopping is None else stopping
    return TidalKernelParams(
        k_p=float(pl.k_p),
        tau_p=float(pl.tau_p),
        r_p=float(pl.radius),
        e_floor=float(st.circularisation_threshold),
    )


def plummer_kernel_params(plummer: Plummer) -> PlummerKernelParams:
    return PlummerKernelParams(
        r0=float(plummer.R0),
        expansion_rate=float(plummer.A),
        m_fixed=float(plummer.M_fixed),
        inv_m_avg_e6=float(1.0 / (plummer.M_avg * 1.0e6)),
        m0=float(plummer.M0),
        m1=float(plummer.M1),
        t_age=float(plummer.T_AGE),
    )


def step_kernel_params(numerics: NumericalSettings | None = None) -> StepKernelParams:
    num = _DEFAULT_NUMERICS if numerics is None else numerics
    return StepKernelParams(
        tidal_step_fraction=float(num.tidal_step_fraction),
        b_max=float(num.b_max),
        tidal_threshold=float(num.tidal_threshold),
        slow_threshold=float(num.slow_threshold),
    )


@njit(cache=True, fastmath=True, inline="always")
def _wrap_angle(x: float) -> float:
    x = (x + math.pi) % _TWO_PI
    if x <= 0.0:
        x += _TWO_PI
    return x - math.pi


@njit(cache=True)
def _solve_kepler(mean_anom: float, e: float) -> float:
    if not -math.pi <= mean_anom <= math.pi:
        mean_anom = _wrap_angle(mean_anom)
    if mean_anom == 0.0 or e == 0.0:
        return mean_anom
    sign = 1.0 if mean_anom > 0.0 else -1.0
    target = abs(mean_anom)
    lower = 0.0
    upper = math.pi
    ecc_anom = min(target + 0.85 * e, upper)
    for _ in range(64):
        residual = ecc_anom - e * math.sin(ecc_anom) - target
        if residual > 0.0:
            upper = ecc_anom
        else:
            lower = ecc_anom
        derivative = 1.0 - e * math.cos(ecc_anom)
        candidate = ecc_anom - residual / derivative
        if not lower <= candidate <= upper:
            candidate = 0.5 * (lower + upper)
        if abs(candidate - ecc_anom) <= 2.0e-15 * max(1.0, abs(ecc_anom)):
            return sign * candidate
        ecc_anom = candidate
    raise RuntimeError("Kepler solver did not converge")


@njit(cache=True, fastmath=True)
def _convert_mean_to_true_anomaly(mean_anom: float, e: float) -> float:
    ecc_anom = _solve_kepler(mean_anom, e)
    cos_ecc = math.cos(ecc_anom)
    sin_ecc = math.sin(ecc_anom)
    denom = 1.0 - e * cos_ecc
    if abs(denom) < _EPS15:
        denom = _EPS15 if denom >= 0.0 else -_EPS15
    sin_true = math.sqrt(max(0.0, 1.0 - e * e)) * sin_ecc / denom
    cos_true = (cos_ecc - e) / denom
    return _wrap_angle(math.atan2(sin_true, cos_true))


@njit(cache=True, fastmath=True, inline="always")
def _perturber_orbit(
    v_infty: float, b: float, m1: float, m2: float, m3: float
) -> tuple[float, float, float]:
    if v_infty <= 0.0 or not math.isfinite(v_infty):
        v_infty = 1.0e-12
    m_total = m1 + m2 + m3
    a_pert = -G * m_total / (v_infty * v_infty)
    e_pert = math.sqrt(1.0 + (b / a_pert) ** 2)
    r_p = -a_pert * (e_pert - 1.0)
    return a_pert, e_pert, r_p


@njit(cache=True, fastmath=True, inline="always")
def _critical_true_anomaly(
    a_pert: float, e_pert: float, r_p: float, xi: float = _DEFAULT_XI
) -> float:
    r_crit = r_p / xi ** (1.0 / 3.0)
    cos_theta = (1.0 / e_pert) * (((a_pert * (1.0 - e_pert * e_pert)) / r_crit) - 1.0)
    if cos_theta > 1.0:
        cos_theta = 1.0
    elif cos_theta < -1.0:
        cos_theta = -1.0
    return math.acos(cos_theta)


@njit(cache=True, fastmath=True, inline="always")
def _integration_time(
    a_pert: float,
    e_pert: float,
    r_p: float,
    m1: float,
    m2: float,
    m3: float,
    xi: float = _DEFAULT_XI,
) -> float:
    theta_crit = _critical_true_anomaly(a_pert, e_pert, r_p, xi)
    cos_theta = math.cos(theta_crit)
    acosh_arg = (e_pert + cos_theta) / (1.0 + e_pert * cos_theta)
    if acosh_arg < 1.0:
        acosh_arg = 1.0
    hyp_anom = math.acosh(acosh_arg)
    half_time = (e_pert * math.sinh(hyp_anom) - hyp_anom) * math.sqrt(
        (-a_pert) ** 3 / (G * (m1 + m2 + m3))
    )
    return 2.0 * half_time


@njit(cache=True, fastmath=True)
def _analytic_encounter_de(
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
    tidal_threshold: float = _DEFAULT_T_MIN,
    slow_threshold: float = _DEFAULT_S_MIN,
) -> tuple[bool, float]:
    a_pert, e_pert, r_p = _perturber_orbit(v_infty, b, m1, m2, m3)

    valid = True
    if r_p / a <= tidal_threshold:
        valid = False
    else:
        t_int = _integration_time(a_pert, e_pert, r_p, m1, m2, m3)
        t_per = math.sqrt(a**3 / (m1 + m2))
        if t_int / t_per <= slow_threshold:
            valid = False

    m_total = m1 + m2 + m3
    mass_factor = (
        e * math.sqrt(max(0.0, 1.0 - e * e)) * (m3 / math.sqrt((m1 + m2) * m_total))
    )
    alpha = -1.0 * (15.0 / 4.0) * ((1.0 + e_pert) ** -1.5)
    chi = math.acos(-1.0 / e_pert) + math.sqrt(e_pert * e_pert - 1.0)
    psi = (1.0 / 3.0) * (((e_pert * e_pert - 1.0) ** 1.5) / (e_pert * e_pert))

    cos_inc = math.cos(inc)
    sin_2aop = math.sin(2.0 * aop)
    cos_2aop = math.cos(2.0 * aop)
    sin_2lan = math.sin(2.0 * lan)
    cos_2lan = math.cos(2.0 * lan)

    theta1 = (1.0 - cos_inc * cos_inc) * sin_2lan
    theta2 = (1.0 + cos_inc * cos_inc) * cos_2aop * sin_2lan
    theta3 = 2.0 * cos_inc * sin_2aop * cos_2lan

    delta_e = (
        alpha
        * mass_factor
        * ((a / r_p) ** 1.5)
        * (theta1 * chi + (theta2 + theta3) * psi)
    )
    return valid, delta_e


@njit(cache=True, fastmath=True, inline="always")
def _sample_m3(u: float, imf: IMFKernelParams) -> float:
    if imf.y_crit > 0.0 and (imf.y_crit >= 1.0 or u <= imf.y_crit):
        w = u / imf.y_crit
        if imf.p1 == 0.0:
            return imf.m_min * math.exp(w * imf.m_br_p1_diff)
        return (imf.m_min_p1 + w * imf.m_br_p1_diff) ** (1.0 / imf.p1)
    w = (u - imf.y_crit) / (1.0 - imf.y_crit)
    if imf.p2 == 0.0:
        return imf.m_br * math.exp(w * imf.m_max_p2_diff)
    return (imf.m_br_p2 + w * imf.m_max_p2_diff) ** (1.0 / imf.p2)


@njit(cache=True, fastmath=True, inline="always")
def _tidal_f_factor(e: float) -> float:
    e2 = e * e
    e4 = e2 * e2
    e6 = e4 * e2
    e8 = e4 * e4
    e10 = e8 * e2
    num = (
        1.0
        + (45.0 / 14.0) * e2
        + 8.0 * e4
        + (685.0 / 224.0) * e6
        + (255.0 / 448.0) * e8
        + (25.0 / 1792.0) * e10
    )
    denom = 1.0 + 3.0 * e2 + (3.0 / 8.0) * e4
    return num / denom


@njit(cache=True, fastmath=True, inline="always")
def _tidal_derivs(
    e: float,
    a: float,
    m1: float,
    m2: float,
    k_p: float = _DEFAULT_K_P,
    tau_p: float = _DEFAULT_TAU_P,
    r_p: float = _DEFAULT_R_P,
) -> tuple[float, float]:
    mass_ratio = m2 / m1
    mean_motion_sq = 1.0e12 * G * (1.0 + mass_ratio) * m1 / (a * a * a)
    e2 = e * e
    one_minus_e2 = 1.0 - e2
    ome2_2 = one_minus_e2 * one_minus_e2
    ome2_4 = ome2_2 * ome2_2
    ome2_6p5 = ome2_4 * ome2_2 * math.sqrt(one_minus_e2)
    ome2_7p5 = ome2_6p5 * one_minus_e2
    r_over_a = r_p / a
    r_over_a2 = r_over_a * r_over_a
    r_over_a5 = r_over_a2 * r_over_a2 * r_over_a
    common = (
        -21.0
        * k_p
        * tau_p
        * mean_motion_sq
        / mass_ratio
        * r_over_a5
        * _tidal_f_factor(e)
    )
    de_dt = common * e / ome2_6p5 / 2.0
    da_dt = common * a * e2 / ome2_7p5
    return de_dt, da_dt


@njit(cache=True, fastmath=True)
def _apply_tidal(
    e: float,
    a: float,
    m1: float,
    m2: float,
    dt_total: float,
    step_factor: float = _DEFAULT_TIDAL_STEP_FRACTION,
    k_p: float = _DEFAULT_K_P,
    tau_p: float = _DEFAULT_TAU_P,
    r_p: float = _DEFAULT_R_P,
    e_floor: float = _DEFAULT_CIRC_THRESHOLD,
) -> tuple[float, float]:
    t_remaining = dt_total
    while t_remaining > 0.0 and e > e_floor:
        de1, da1 = _tidal_derivs(e, a, m1, m2, k_p, tau_p, r_p)
        rel_e = abs(de1) / max(abs(e), _EPS16)
        rel_a = abs(da1) / max(abs(a), _EPS16)
        max_rate = rel_e if rel_e > rel_a else rel_a
        if max_rate > 0.0:
            dt = step_factor / max_rate
            if dt > t_remaining:
                dt = t_remaining
        else:
            dt = t_remaining
        de2, da2 = _tidal_derivs(
            e + 0.5 * de1 * dt, a + 0.5 * da1 * dt, m1, m2, k_p, tau_p, r_p
        )
        e = e + de2 * dt
        a = a + da2 * dt
        t_remaining -= dt
    return e, a


def critical_radii(
    m1: np.ndarray,
    m2: np.ndarray,
    planet: PlanetConfig | None = None,
    stopping: StoppingConfig | None = None,
) -> CriticalRadii:
    pl = _DEFAULT_PLANET if planet is None else planet
    st = _DEFAULT_STOPPING if stopping is None else stopping
    R_td = pl.eta * pl.radius * (m1 / m2) ** (1.0 / 3.0)
    R_hj = (st.max_hj_period_yr**2 * (m1 + m2)) ** (1.0 / 3.0)
    R_wj = (st.max_wj_period_yr**2 * (m1 + m2)) ** (1.0 / 3.0)
    return CriticalRadii(td=R_td, hj=R_hj, wj=R_wj)


@njit(cache=True, fastmath=True, inline="always")
def _classify_stop(
    e: float,
    a: float,
    t: float,
    R_td: float,
    R_hj: float,
    R_wj: float,
    time_total: float,
    circ_threshold: float = _DEFAULT_CIRC_THRESHOLD,
) -> int:
    if e >= 1.0:
        return StopCode.ION.value
    if a * (1.0 - e) < R_td:
        return StopCode.TD.value
    cir = e <= circ_threshold
    timeout = t >= time_total
    if a < R_hj and (cir or timeout):
        return StopCode.HJ.value
    if R_hj < a < R_wj and (cir or timeout):
        return StopCode.WJ.value
    if cir or timeout:
        return StopCode.NM.value
    return STOP_UNSET


@njit(cache=True, fastmath=True, inline="always")
def _plummer_radius_and_env(
    plummer: PlummerKernelParams, lagrange: float, t: float
) -> tuple[float, float, float]:
    rh = (plummer.r0**1.5 + plummer.expansion_rate * t) ** (2.0 / 3.0)
    a_t = A_OVER_RH * rh
    u = lagrange ** (2.0 / 3.0)
    r = math.sqrt(u / (1.0 - u)) * a_t
    rho = (3.0 * plummer.m_fixed / (4.0 * math.pi * a_t**3)) * (
        1.0 + (r / a_t) ** 2
    ) ** -2.5
    n_tot = rho * plummer.inv_m_avg_e6
    r_au = r * AU_PER_PC
    a_au = a_t * AU_PER_PC
    M_t = plummer.m0 + (plummer.m1 - plummer.m0) * (t / plummer.t_age)
    sigma_v = math.sqrt(G * M_t / (6.0 * math.sqrt(r_au * r_au + a_au * a_au)))
    return r, n_tot, sigma_v


@njit(cache=True)
def compact_active(
    active_idx: np.ndarray, n_active: int, stop_code_arr: np.ndarray
) -> int:
    out = 0
    for k in range(n_active):
        i = active_idx[k]
        if stop_code_arr[i] == STOP_UNSET:
            active_idx[out] = i
            out += 1
    return out


@njit(cache=True)
def collect_nbody_indices(
    active_idx: np.ndarray,
    n_active: int,
    needs_nbody: np.ndarray,
    out_idx: np.ndarray,
) -> int:
    count = 0
    for k in range(n_active):
        i = active_idx[k]
        if needs_nbody[i]:
            needs_nbody[i] = False
            out_idx[count] = i
            count += 1
    return count


@njit(cache=True, fastmath=True, inline="always")
def _step_one(
    i: int,
    e_arr: np.ndarray,
    a_arr: np.ndarray,
    m1_arr: np.ndarray,
    m2_arr: np.ndarray,
    lagrange_arr: np.ndarray,
    n_tot_arr: np.ndarray,
    sigma_v_arr: np.ndarray,
    t_arr: np.ndarray,
    stop_code_arr: np.ndarray,
    stop_time_arr: np.ndarray,
    plummer: PlummerKernelParams,
    use_plummer: bool,
    critical_radii: CriticalRadii,
    time_total: float,
    hybrid_switch: bool,
    encounter_variates: EncounterVariates,
    encounter_params: EncounterParams,
    imf_params: IMFKernelParams,
    tidal_params: TidalKernelParams,
    step_params: StepKernelParams,
) -> None:
    t = t_arr[i]
    e = e_arr[i]
    a = a_arr[i]
    m1 = m1_arr[i]
    m2 = m2_arr[i]
    R_td = critical_radii.td[i]
    R_hj = critical_radii.hj[i]
    R_wj = critical_radii.wj[i]

    if use_plummer:
        _, n_tot, sigma_v = _plummer_radius_and_env(plummer, lagrange_arr[i], t)
    else:
        n_tot = n_tot_arr[i]
        sigma_v = sigma_v_arr[i]

    rate = (
        _ADJUSTED_GAMMA
        * n_tot
        * (step_params.b_max / _REFERENCE_B_MAX) ** 2
        * (sigma_v * _SQRT_2)
    )
    wt = -math.log(encounter_variates.u_wt[i]) / rate
    new_t = t + wt
    if new_t > time_total:
        new_t = time_total

    e, a = _apply_tidal(
        e,
        a,
        m1,
        m2,
        new_t - t,
        step_params.tidal_step_fraction,
        tidal_params.k_p,
        tidal_params.tau_p,
        tidal_params.r_p,
        tidal_params.e_floor,
    )
    t_arr[i] = new_t
    e_arr[i] = e
    a_arr[i] = a

    code = _classify_stop(
        e, a, new_t, R_td, R_hj, R_wj, time_total, tidal_params.e_floor
    )
    if code != STOP_UNSET:
        stop_code_arr[i] = code
        stop_time_arr[i] = new_t
        return

    sigma_rel = sigma_v * _SQRT_2
    nx = encounter_variates.n_x[i]
    ny = encounter_variates.n_y[i]
    nz = encounter_variates.n_z[i]
    v_inf = math.sqrt(nx * nx + ny * ny + nz * nz) * sigma_rel
    b = step_params.b_max * math.sqrt(encounter_variates.u_b[i])
    lan = encounter_variates.u_lan[i] * _TWO_PI
    aop = encounter_variates.u_aop[i] * _TWO_PI
    inc = math.acos(1.0 - 2.0 * encounter_variates.u_inc[i])
    m3 = _sample_m3(encounter_variates.u_m3[i], imf_params)

    valid, de = _analytic_encounter_de(
        v_inf,
        b,
        lan,
        inc,
        aop,
        e,
        a,
        m1,
        m2,
        m3,
        step_params.tidal_threshold,
        step_params.slow_threshold,
    )

    if valid or not hybrid_switch:
        e_new = e + de
        e_arr[i] = e_new
        code = _classify_stop(
            e_new, a, new_t, R_td, R_hj, R_wj, time_total, tidal_params.e_floor
        )
        if code != STOP_UNSET:
            stop_code_arr[i] = code
            stop_time_arr[i] = new_t
    else:
        encounter_params.needs_nbody[i] = True
        encounter_params.v[i] = v_inf
        encounter_params.b[i] = b
        encounter_params.lan[i] = lan
        encounter_params.inc[i] = inc
        encounter_params.aop[i] = aop
        encounter_params.m3[i] = m3


@njit(cache=True, fastmath=True)
def _step_active_serial(
    active_idx: np.ndarray,
    n_active: int,
    e_arr: np.ndarray,
    a_arr: np.ndarray,
    m1_arr: np.ndarray,
    m2_arr: np.ndarray,
    lagrange_arr: np.ndarray,
    n_tot_arr: np.ndarray,
    sigma_v_arr: np.ndarray,
    t_arr: np.ndarray,
    stop_code_arr: np.ndarray,
    stop_time_arr: np.ndarray,
    plummer: PlummerKernelParams,
    use_plummer: bool,
    critical_radii: CriticalRadii,
    time_total: float,
    hybrid_switch: bool,
    encounter_variates: EncounterVariates,
    encounter_params: EncounterParams,
    imf_params: IMFKernelParams,
    tidal_params: TidalKernelParams,
    step_params: StepKernelParams,
) -> None:
    for k in range(n_active):
        _step_one(
            active_idx[k],
            e_arr,
            a_arr,
            m1_arr,
            m2_arr,
            lagrange_arr,
            n_tot_arr,
            sigma_v_arr,
            t_arr,
            stop_code_arr,
            stop_time_arr,
            plummer,
            use_plummer,
            critical_radii,
            time_total,
            hybrid_switch,
            encounter_variates,
            encounter_params,
            imf_params,
            tidal_params,
            step_params,
        )


@njit(parallel=True, cache=True, fastmath=True)
def _step_active_parallel(
    active_idx: np.ndarray,
    n_active: int,
    e_arr: np.ndarray,
    a_arr: np.ndarray,
    m1_arr: np.ndarray,
    m2_arr: np.ndarray,
    lagrange_arr: np.ndarray,
    n_tot_arr: np.ndarray,
    sigma_v_arr: np.ndarray,
    t_arr: np.ndarray,
    stop_code_arr: np.ndarray,
    stop_time_arr: np.ndarray,
    plummer: PlummerKernelParams,
    use_plummer: bool,
    critical_radii: CriticalRadii,
    time_total: float,
    hybrid_switch: bool,
    encounter_variates: EncounterVariates,
    encounter_params: EncounterParams,
    imf_params: IMFKernelParams,
    tidal_params: TidalKernelParams,
    step_params: StepKernelParams,
) -> None:
    for k in prange(n_active):
        _step_one(
            active_idx[k],
            e_arr,
            a_arr,
            m1_arr,
            m2_arr,
            lagrange_arr,
            n_tot_arr,
            sigma_v_arr,
            t_arr,
            stop_code_arr,
            stop_time_arr,
            plummer,
            use_plummer,
            critical_radii,
            time_total,
            hybrid_switch,
            encounter_variates,
            encounter_params,
            imf_params,
            tidal_params,
            step_params,
        )


def _dispatch_step(
    active_idx: np.ndarray | None,
    n_active: int | None,
    e_arr: np.ndarray,
    a_arr: np.ndarray,
    m1_arr: np.ndarray,
    m2_arr: np.ndarray,
    lagrange_arr: np.ndarray,
    n_tot_arr: np.ndarray,
    sigma_v_arr: np.ndarray,
    t_arr: np.ndarray,
    stop_code_arr: np.ndarray,
    stop_time_arr: np.ndarray,
    plummer: PlummerKernelParams,
    use_plummer: bool,
    critical_radii: CriticalRadii,
    time_total: float,
    hybrid_switch: bool,
    encounter_variates: EncounterVariates,
    encounter_params: EncounterParams,
    imf_params: IMFKernelParams,
    tidal_params: TidalKernelParams,
    step_params: StepKernelParams,
) -> None:
    if active_idx is None:
        active_idx = np.flatnonzero(stop_code_arr == STOP_UNSET)
        n_active = int(active_idx.shape[0])
    elif n_active is None:
        n_active = int(active_idx.shape[0])
    if n_active == 0:
        return
    kernel = (
        _step_active_parallel
        if n_active >= _STEP_PARALLEL_CUTOFF
        else _step_active_serial
    )
    kernel(
        active_idx,
        n_active,
        e_arr,
        a_arr,
        m1_arr,
        m2_arr,
        lagrange_arr,
        n_tot_arr,
        sigma_v_arr,
        t_arr,
        stop_code_arr,
        stop_time_arr,
        plummer,
        use_plummer,
        critical_radii,
        time_total,
        hybrid_switch,
        encounter_variates,
        encounter_params,
        imf_params,
        tidal_params,
        step_params,
    )


def step(
    e_arr: np.ndarray,
    a_arr: np.ndarray,
    m1_arr: np.ndarray,
    m2_arr: np.ndarray,
    lagrange_arr: np.ndarray,
    t_arr: np.ndarray,
    stop_code_arr: np.ndarray,
    stop_time_arr: np.ndarray,
    plummer_static: PlummerKernelParams,
    critical_radii: CriticalRadii,
    time_total: float,
    hybrid_switch: bool,
    encounter_variates: EncounterVariates,
    encounter_params: EncounterParams,
    imf_params: IMFKernelParams,
    tidal_params: TidalKernelParams = _DEFAULT_TIDAL_PARAMS,
    step_params: StepKernelParams = _DEFAULT_STEP_PARAMS,
    *,
    active_idx: np.ndarray | None = None,
    n_active: int | None = None,
) -> None:
    _dispatch_step(
        active_idx,
        n_active,
        e_arr,
        a_arr,
        m1_arr,
        m2_arr,
        lagrange_arr,
        _EMPTY_F64,
        _EMPTY_F64,
        t_arr,
        stop_code_arr,
        stop_time_arr,
        plummer_static,
        True,
        critical_radii,
        time_total,
        hybrid_switch,
        encounter_variates,
        encounter_params,
        imf_params,
        tidal_params,
        step_params,
    )


def step_with_env(
    e_arr: np.ndarray,
    a_arr: np.ndarray,
    m1_arr: np.ndarray,
    m2_arr: np.ndarray,
    n_tot_arr: np.ndarray,
    sigma_v_arr: np.ndarray,
    t_arr: np.ndarray,
    stop_code_arr: np.ndarray,
    stop_time_arr: np.ndarray,
    critical_radii: CriticalRadii,
    time_total: float,
    hybrid_switch: bool,
    encounter_variates: EncounterVariates,
    encounter_params: EncounterParams,
    imf_params: IMFKernelParams,
    tidal_params: TidalKernelParams = _DEFAULT_TIDAL_PARAMS,
    step_params: StepKernelParams = _DEFAULT_STEP_PARAMS,
    *,
    active_idx: np.ndarray | None = None,
    n_active: int | None = None,
) -> None:
    _dispatch_step(
        active_idx,
        n_active,
        e_arr,
        a_arr,
        m1_arr,
        m2_arr,
        _EMPTY_F64,
        n_tot_arr,
        sigma_v_arr,
        t_arr,
        stop_code_arr,
        stop_time_arr,
        _DUMMY_PLUMMER_PARAMS,
        False,
        critical_radii,
        time_total,
        hybrid_switch,
        encounter_variates,
        encounter_params,
        imf_params,
        tidal_params,
        step_params,
    )


@njit(cache=True, fastmath=True)
def _recheck_stop_serial(
    idx: np.ndarray,
    e_arr: np.ndarray,
    a_arr: np.ndarray,
    t_arr: np.ndarray,
    stop_code_arr: np.ndarray,
    stop_time_arr: np.ndarray,
    critical_radii: CriticalRadii,
    time_total: float,
    circ_threshold: float,
) -> None:
    R_td_arr = critical_radii.td
    R_hj_arr = critical_radii.hj
    R_wj_arr = critical_radii.wj
    for k in range(idx.shape[0]):
        i = idx[k]
        code = _classify_stop(
            e_arr[i],
            a_arr[i],
            t_arr[i],
            R_td_arr[i],
            R_hj_arr[i],
            R_wj_arr[i],
            time_total,
            circ_threshold,
        )
        if code != STOP_UNSET:
            stop_code_arr[i] = code
            stop_time_arr[i] = t_arr[i]


@njit(parallel=True, cache=True, fastmath=True)
def _recheck_stop_parallel(
    idx: np.ndarray,
    e_arr: np.ndarray,
    a_arr: np.ndarray,
    t_arr: np.ndarray,
    stop_code_arr: np.ndarray,
    stop_time_arr: np.ndarray,
    critical_radii: CriticalRadii,
    time_total: float,
    circ_threshold: float,
) -> None:
    R_td_arr = critical_radii.td
    R_hj_arr = critical_radii.hj
    R_wj_arr = critical_radii.wj
    for k in prange(idx.shape[0]):
        i = idx[k]
        code = _classify_stop(
            e_arr[i],
            a_arr[i],
            t_arr[i],
            R_td_arr[i],
            R_hj_arr[i],
            R_wj_arr[i],
            time_total,
            circ_threshold,
        )
        if code != STOP_UNSET:
            stop_code_arr[i] = code
            stop_time_arr[i] = t_arr[i]


def recheck_stop(
    idx: np.ndarray,
    e_arr: np.ndarray,
    a_arr: np.ndarray,
    t_arr: np.ndarray,
    stop_code_arr: np.ndarray,
    stop_time_arr: np.ndarray,
    critical_radii: CriticalRadii,
    time_total: float,
    circ_threshold: float = _DEFAULT_CIRC_THRESHOLD,
) -> None:
    if idx.shape[0] == 0:
        return
    kernel = (
        _recheck_stop_parallel
        if idx.shape[0] >= _STEP_PARALLEL_CUTOFF
        else _recheck_stop_serial
    )
    kernel(
        idx,
        e_arr,
        a_arr,
        t_arr,
        stop_code_arr,
        stop_time_arr,
        critical_radii,
        time_total,
        circ_threshold,
    )


def nbody_encounter_de(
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
    mean_anom: float,
    *,
    xi: float = _DEFAULT_XI,
    epsilon: float = _DEFAULT_IAS15_EPSILON,
    phase_at_pericentre: bool = False,
) -> tuple[float, float]:
    sim, t_int = _create_encounter_simulation(
        v_infty,
        b,
        lan,
        inc,
        aop,
        e,
        a,
        m1,
        m2,
        m3,
        mean_anom,
        xi=xi,
        epsilon=epsilon,
        phase_at_pericentre=phase_at_pericentre,
    )
    sim.integrate(t_int)
    orbit = sim.particles[1].orbit(primary=sim.particles[0])
    return orbit.e - e, orbit.a - a


def _create_encounter_simulation(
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
    mean_anom: float,
    *,
    xi: float = _DEFAULT_XI,
    epsilon: float = _DEFAULT_IAS15_EPSILON,
    phase_at_pericentre: bool = False,
) -> tuple[rebound.Simulation, float]:
    if not 0.0 < xi < 1.0 or not math.isfinite(epsilon) or epsilon <= 0.0:
        raise ValueError("Require 0 < xi < 1 and finite epsilon > 0")
    a_pert, e_pert, r_p = _perturber_orbit(v_infty, b, m1, m2, m3)
    t_int = _integration_time(a_pert, e_pert, r_p, m1, m2, m3, xi)
    f0 = -_critical_true_anomaly(a_pert, e_pert, r_p, xi)
    if phase_at_pericentre:
        mean_anom -= math.sqrt(G * (m1 + m2) / a**3) * t_int / 2.0
    f_phase = _convert_mean_to_true_anomaly(mean_anom, e)

    sim = rebound.Simulation()
    sim.G = G
    sim.integrator = "ias15"
    sim.ri_ias15.epsilon = epsilon
    sim.ri_ias15.min_dt = IAS15_MIN_DT
    sim.ri_ias15.adaptive_mode = IAS15_ADAPTIVE_MODE
    sim.add(m=m1)
    sim.add(m=m2, a=a, e=e, f=f_phase)
    sim.add(m=m3, a=a_pert, e=e_pert, f=f0, Omega=lan, inc=inc, omega=aop)
    sim.move_to_com()
    return sim, t_int
