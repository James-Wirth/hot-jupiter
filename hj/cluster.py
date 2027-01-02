from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import MISSING, asdict, dataclass, fields
from functools import lru_cache
from typing import Any, NamedTuple

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import betainc, betaincinv, erf
from scipy.special import gamma as sp_gamma

from hj.types import A_OVER_RH, AU_PER_PC, G

__all__ = [
    "LocalEnvironment",
    "Cluster",
    "Plummer",
    "King",
    "EFF",
    "Dehnen",
    "TabulatedCluster",
    "cluster_from_dict",
]


def _is_finite_real(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
    )


class LocalEnvironment(NamedTuple):
    n_tot: float | np.ndarray
    sigma_v: float | np.ndarray


class Cluster(ABC):
    r_max: float

    def __init__(self, r_max: float = 100.0):
        if not _is_finite_real(r_max) or r_max <= 0.0:
            raise ValueError("r_max must be finite and positive")
        self.r_max = float(r_max)

    @abstractmethod
    def radius(
        self, lagrange: float | np.ndarray, t: float | np.ndarray
    ) -> float | np.ndarray: ...

    @abstractmethod
    def local_environment(
        self, r: float | np.ndarray, t: float | np.ndarray
    ) -> LocalEnvironment: ...

    @abstractmethod
    def enclosed_mass_fraction(self, r: float, t: float) -> float: ...

    def to_dict(self) -> dict[str, Any]:
        return dict(vars(self))

    def sample_lagrange(
        self, n_samples: int, t: float, rng: np.random.Generator | None = None
    ) -> np.ndarray:
        rng = np.random.default_rng() if rng is None else rng
        cdf_max = self.enclosed_mass_fraction(self.r_max, t)
        if not (0.0 < cdf_max <= 1.0):
            raise ValueError(
                f"Invalid CDF value {cdf_max:.3f} returned for r_max={self.r_max} at time t={t}"
            )
        bins = np.linspace(0.0, cdf_max, n_samples + 1)
        return rng.uniform(bins[:-1], bins[1:])


@dataclass(frozen=True)
class Plummer(Cluster):
    N0: float
    R0: float  # pc
    A: float  # pc^(3/2) Myr^-1
    M_avg: float  # M_sun
    M0: float  # M_sun
    M1: float  # M_sun
    T_AGE: float  # Myr
    r_max: float = 100.0  # pc

    def __post_init__(self) -> None:
        for name in ("N0", "R0", "M_avg", "M0", "M1", "T_AGE", "r_max"):
            v = getattr(self, name)
            if not _is_finite_real(v) or v <= 0.0:
                raise ValueError(f"cluster.{name} must be finite and positive")
        if not _is_finite_real(self.A) or self.A < 0.0:
            raise ValueError("cluster.A must be finite and non-negative")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Plummer:
        if not isinstance(data, Mapping):
            raise ValueError("[cluster] must be a table")
        if (ctype := data.get("type", "plummer")) != "plummer":
            raise ValueError(
                f"Unsupported cluster type '{ctype}'. Supported: 'plummer'"
            )
        body = {k: v for k, v in data.items() if k != "type"}
        flds = fields(cls)
        allowed = {f.name for f in flds}
        required = {
            f.name
            for f in flds
            if f.default is MISSING and f.default_factory is MISSING
        }
        keys = set(body)
        if unknown := sorted(keys - allowed):
            raise ValueError(f"Unknown key(s) in [cluster]: {', '.join(unknown)}")
        if missing := sorted(required - keys):
            raise ValueError(
                f"Missing required key(s) in [cluster]: {', '.join(missing)}"
            )
        return cls(**body)

    def to_dict(self) -> dict[str, Any]:
        return {"type": "plummer", **asdict(self)}

    @property
    def M_fixed(self) -> float:
        return self.N0 * self.M_avg

    def _c_params(self) -> tuple[float, ...]:
        return (
            float(self.R0),
            float(self.A),
            float(self.M_fixed),
            1.0 / (float(self.M_avg) * 1.0e6),
            float(self.M0),
            float(self.M1),
            float(self.T_AGE),
        )

    def _a_t(self, t: float | np.ndarray) -> float | np.ndarray:
        return A_OVER_RH * (self.R0**1.5 + self.A * t) ** (2.0 / 3.0)

    def _M_t(self, t: float | np.ndarray) -> float | np.ndarray:
        return self.M0 + (self.M1 - self.M0) * (t / self.T_AGE)

    def radius(
        self, lagrange: float | np.ndarray, t: float | np.ndarray
    ) -> float | np.ndarray:
        u = lagrange ** (2.0 / 3.0)
        return np.sqrt(u / (1.0 - u)) * self._a_t(t)

    def local_environment(
        self, r: float | np.ndarray, t: float | np.ndarray
    ) -> LocalEnvironment:
        a_t = self._a_t(t)
        rho = (
            (3.0 * self.M_fixed)
            / (4.0 * np.pi * a_t**3)
            * (1.0 + (r / a_t) ** 2) ** -2.5
        )
        r_au, a_au = r * AU_PER_PC, a_t * AU_PER_PC
        sigma_v = np.sqrt(G * self._M_t(t) / (6.0 * np.sqrt(r_au**2 + a_au**2)))
        return LocalEnvironment(
            n_tot=rho / (self.M_avg * 1.0e6),
            sigma_v=sigma_v,
        )

    def enclosed_mass_fraction(self, r: float, t: float) -> float:
        x = r / self._a_t(t)
        return float((x**3) / ((1.0 + x**2) ** 1.5))


class TabulatedCluster(Cluster):
    """Cluster environment interpolated from external (lagrange, t) grids (e.g. CMC/MOCCA)."""

    def __init__(
        self,
        lagrange_grid: np.ndarray,
        t_grid: np.ndarray,
        radius_grid: np.ndarray,
        n_tot_grid: np.ndarray,
        sigma_v_grid: np.ndarray,
        *,
        m_avg: float = 0.5,
        r_max: float = 100.0,
    ):
        super().__init__(r_max=r_max)
        if not _is_finite_real(m_avg) or m_avg <= 0.0:
            raise ValueError("m_avg must be finite and positive")
        self.lagrange_grid = np.asarray(lagrange_grid, dtype=np.float64)
        self.t_grid = np.asarray(t_grid, dtype=np.float64)
        self.radius_grid = np.asarray(radius_grid, dtype=np.float64)
        self.n_tot_grid = np.asarray(n_tot_grid, dtype=np.float64)
        self.sigma_v_grid = np.asarray(sigma_v_grid, dtype=np.float64)
        self.M_avg = float(m_avg)
        expected = (self.lagrange_grid.size, self.t_grid.size)
        if self.lagrange_grid.ndim != 1 or self.t_grid.ndim != 1:
            raise ValueError("lagrange_grid and t_grid must be 1D arrays")
        if self.lagrange_grid.size < 2 or self.t_grid.size < 1:
            raise ValueError("Require at least 2 lagrange points and 1 time point")
        if not np.all(np.diff(self.lagrange_grid) > 0.0):
            raise ValueError("lagrange_grid must be strictly increasing")
        if self.t_grid.size > 1 and not np.all(np.diff(self.t_grid) > 0.0):
            raise ValueError("t_grid must be strictly increasing")
        for name, arr in (
            ("radius_grid", self.radius_grid),
            ("n_tot_grid", self.n_tot_grid),
            ("sigma_v_grid", self.sigma_v_grid),
        ):
            if arr.shape != expected or not np.all(np.isfinite(arr)):
                raise ValueError(f"{name} must be finite with shape {expected}")

    def _interp2d(
        self, grid: np.ndarray, lagrange: float | np.ndarray, t: float | np.ndarray
    ) -> np.ndarray:
        lag_arr, t_arr = np.broadcast_arrays(
            np.asarray(lagrange, dtype=np.float64), np.asarray(t, dtype=np.float64)
        )
        lag_c = np.clip(lag_arr, self.lagrange_grid[0], self.lagrange_grid[-1])
        i1 = np.clip(
            np.searchsorted(self.lagrange_grid, lag_c, side="right"),
            1,
            self.lagrange_grid.size - 1,
        )
        i0 = i1 - 1
        fl = (lag_c - self.lagrange_grid[i0]) / (
            self.lagrange_grid[i1] - self.lagrange_grid[i0]
        )

        if self.t_grid.size == 1:
            return (1.0 - fl) * grid[i0, 0] + fl * grid[i1, 0]

        t_c = np.clip(t_arr, self.t_grid[0], self.t_grid[-1])
        j1 = np.clip(
            np.searchsorted(self.t_grid, t_c, side="right"), 1, self.t_grid.size - 1
        )
        j0 = j1 - 1
        ft = (t_c - self.t_grid[j0]) / (self.t_grid[j1] - self.t_grid[j0])
        return (
            (1.0 - fl) * (1.0 - ft) * grid[i0, j0]
            + (1.0 - fl) * ft * grid[i0, j1]
            + fl * (1.0 - ft) * grid[i1, j0]
            + fl * ft * grid[i1, j1]
        )

    def radius(
        self, lagrange: float | np.ndarray, t: float | np.ndarray
    ) -> float | np.ndarray:
        out = self._interp2d(self.radius_grid, lagrange, t)
        return float(out) if np.ndim(lagrange) == 0 and np.ndim(t) == 0 else out

    def local_environment(
        self, r: float | np.ndarray, t: float | np.ndarray
    ) -> LocalEnvironment:
        r_arr, t_arr = np.broadcast_arrays(
            np.asarray(r, dtype=np.float64), np.asarray(t, dtype=np.float64)
        )
        lag_est = np.empty_like(r_arr)
        for idx in np.ndindex(r_arr.shape):
            r_col = self._interp2d(
                self.radius_grid, self.lagrange_grid, float(t_arr[idx])
            )
            lag_est[idx] = np.interp(r_arr[idx], r_col, self.lagrange_grid)
        n_tot = self._interp2d(self.n_tot_grid, lag_est, t_arr)
        sigma_v = self._interp2d(self.sigma_v_grid, lag_est, t_arr)
        if np.ndim(r) == 0 and np.ndim(t) == 0:
            return LocalEnvironment(n_tot=float(n_tot), sigma_v=float(sigma_v))
        return LocalEnvironment(n_tot=n_tot, sigma_v=sigma_v)

    def enclosed_mass_fraction(self, r: float, t: float) -> float:
        r_col = self._interp2d(self.radius_grid, self.lagrange_grid, float(t))
        return float(np.interp(r, r_col, self.lagrange_grid))

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "tabulated",
            "n_lag": int(self.lagrange_grid.size),
            "n_t": int(self.t_grid.size),
            "m_avg": self.M_avg,
            "r_max": self.r_max,
        }


# ---------------------------------------------------------------------------
# Michie-King (1966) lowered isothermal sphere (Poisson-King ODE solver)
# ---------------------------------------------------------------------------


def _king_rho_tilde(W: float | np.ndarray) -> np.ndarray:
    """Dimensionless King density rho_tilde(W) >= 0 without cancellation near W -> 0."""
    w = np.maximum(np.asarray(W, dtype=np.float64), 0.0)
    out = np.zeros_like(w)
    small = (w > 0.0) & (w < 1.0e-3)
    large = w >= 1.0e-3
    if np.any(small):
        ws = w[small]
        out[small] = (
            (8.0 / (15.0 * math.sqrt(math.pi)))
            * (ws**2.5)
            * (1.0 + (2.0 / 7.0) * ws + (4.0 / 63.0) * ws * ws)
        )
    if np.any(large):
        wl = w[large]
        out[large] = np.exp(wl) * erf(np.sqrt(wl)) - np.sqrt(4.0 * wl / math.pi) * (
            1.0 + (2.0 / 3.0) * wl
        )
    return out


def _king_sigma2_ratio(W: float | np.ndarray) -> np.ndarray:
    """Dimensionless local 1D velocity dispersion squared sigma_v^2(W) / sigma_0^2."""
    w = np.maximum(np.asarray(W, dtype=np.float64), 0.0)
    out = np.zeros_like(w)
    small = (w > 0.0) & (w < 1.0e-3)
    large = w >= 1.0e-3
    if np.any(small):
        ws = w[small]
        out[small] = (
            (2.0 / 7.0)
            * ws
            * (1.0 + (2.0 / 9.0) * ws + (4.0 / 99.0) * ws * ws)
            / (1.0 + (2.0 / 7.0) * ws + (4.0 / 63.0) * ws * ws)
        )
    if np.any(large):
        wl = w[large]
        ew = np.exp(wl) * erf(np.sqrt(wl))
        sw = np.sqrt(4.0 * wl / math.pi)
        num = ew - sw * (1.0 + (2.0 / 3.0) * wl + (4.0 / 15.0) * wl * wl)
        den = ew - sw * (1.0 + (2.0 / 3.0) * wl)
        out[large] = np.maximum(0.0, num / np.maximum(den, 1.0e-300))
    return out


class _KingSolution(NamedTuple):
    x: np.ndarray  # r / r_c from 0 to x_t
    lag: np.ndarray  # enclosed mass fraction L(x) from 0 to 1
    rho_ratio: np.ndarray  # rho(x) / rho_0
    sigma2_ratio: np.ndarray  # sigma_v^2(x) / sigma_0^2
    x_t: float  # tidal radius / r_c
    m_tilde_tot: float  # total dimensionless mass M / (rho_0 * r_c^3)


@lru_cache(maxsize=256)
def _solve_king_ode(W0_key: float) -> _KingSolution:
    """Solve the dimensionless Poisson-King ODE once for a given W0."""
    W0 = float(W0_key)
    rho0_tilde = float(_king_rho_tilde(W0))

    def rhs(x: float, y: np.ndarray) -> list[float]:
        w, dw = float(y[0]), float(y[1])
        if w <= 0.0:
            return [dw, -2.0 * dw / x]
        rho_r = float(_king_rho_tilde(w)) / rho0_tilde
        return [dw, -2.0 * dw / x - 9.0 * rho_r]

    def hit_zero(_x: float, y: np.ndarray) -> float:
        return float(y[0])

    hit_zero.terminal = True  # type: ignore[attr-defined]
    hit_zero.direction = -1  # type: ignore[attr-defined]

    x0 = 1.0e-5
    y0 = [W0 - 1.5 * x0 * x0, -3.0 * x0]
    x_upper = max(100.0, 20.0 * math.exp(0.65 * W0))

    sol = solve_ivp(
        rhs,
        (x0, x_upper),
        y0,
        method="DOP853",
        events=hit_zero,
        rtol=1.0e-11,
        atol=1.0e-13,
        dense_output=True,
    )
    if not sol.success or sol.t_events[0].size == 0:
        raise RuntimeError(f"Poisson-King ODE failed to find tidal radius for W0={W0}")

    x_t = float(sol.t_events[0][0])
    dw_t = float(sol.y_events[0][0][1])
    m_tilde_tot = -(4.0 * math.pi / 9.0) * (x_t**2) * dw_t

    # Build a dense log-spaced + linear-tail grid for accurate interpolation
    n_log = 512
    n_tail = 128
    x_split = min(x_t * 0.9, max(x0 * 10.0, 0.5 * x_t))
    x_grid = np.concatenate(
        [
            np.array([0.0]),
            np.geomspace(x0, x_split, n_log, endpoint=False),
            np.linspace(x_split, x_t, n_tail),
        ]
    )
    y_eval = sol.sol(x_grid[1:])
    w_grid = np.concatenate([[W0], np.maximum(0.0, y_eval[0])])
    dw_grid = np.concatenate([[0.0], y_eval[1]])
    w_grid[-1] = 0.0

    # Enclosed mass from Gauss's law: M_tilde(x) = -(4*pi/9) * x^2 * W'(x)
    m_enc = -(4.0 * math.pi / 9.0) * (x_grid**2) * dw_grid
    lag = np.clip(m_enc / m_tilde_tot, 0.0, 1.0)
    lag[0] = 0.0
    lag[-1] = 1.0
    # Enforce strict monotonicity for np.interp inversion
    lag = np.maximum.accumulate(lag)

    rho_ratio = _king_rho_tilde(w_grid) / rho0_tilde
    rho_ratio[0] = 1.0
    rho_ratio[-1] = 0.0
    sigma2_ratio = _king_sigma2_ratio(w_grid)
    sigma2_ratio[-1] = 0.0

    return _KingSolution(
        x=x_grid,
        lag=lag,
        rho_ratio=rho_ratio,
        sigma2_ratio=sigma2_ratio,
        x_t=x_t,
        m_tilde_tot=m_tilde_tot,
    )


def _validate_dataclass_from_dict(
    cls: type[Any], data: Mapping[str, Any], expected_type: str
) -> dict[str, Any]:
    if not isinstance(data, Mapping):
        raise ValueError("[cluster] must be a table")
    if (ctype := data.get("type", expected_type)) != expected_type:
        raise ValueError(f"Expected cluster type '{expected_type}', got '{ctype}'")
    body = {k: v for k, v in data.items() if k != "type"}
    flds = fields(cls)
    allowed = {f.name for f in flds}
    required = {
        f.name for f in flds if f.default is MISSING and f.default_factory is MISSING
    }
    keys = set(body)
    if unknown := sorted(keys - allowed):
        raise ValueError(f"Unknown key(s) in [cluster]: {', '.join(unknown)}")
    if missing := sorted(required - keys):
        raise ValueError(f"Missing required key(s) in [cluster]: {', '.join(missing)}")
    return body


@dataclass(frozen=True)
class King(Cluster):
    """Michie-King (1966) lowered isothermal sphere with optional W0(t) core collapse."""

    W0: float
    r_c: float  # pc
    M0: float  # M_sun
    M_avg: float  # M_sun
    W0_final: float | None = None
    t_cc: float | None = None  # Myr (optional core-collapse epoch)
    W0_cc: float | None = None  # optional peak W0 at core collapse
    r_c_final: float | None = None  # pc
    M1: float | None = None  # M_sun
    T_AGE: float = 12000.0  # Myr
    r_max: float = 0.0  # pc; <= 0 means use tidal radius r_t(0)

    def __post_init__(self) -> None:
        for name in ("W0", "r_c", "M0", "M_avg", "T_AGE"):
            v = getattr(self, name)
            if not _is_finite_real(v) or v <= 0.0:
                raise ValueError(f"cluster.{name} must be finite and positive")
        if not (0.5 <= self.W0 <= 14.0):
            raise ValueError("cluster.W0 must lie in [0.5, 14.0]")
        for opt_w in ("W0_final", "W0_cc"):
            val = getattr(self, opt_w)
            if val is not None and (
                not _is_finite_real(val) or not (0.5 <= val <= 14.0)
            ):
                raise ValueError(f"cluster.{opt_w} must lie in [0.5, 14.0]")
        if (self.t_cc is None) != (self.W0_cc is None):
            raise ValueError("cluster.t_cc and cluster.W0_cc must be set together")
        if self.t_cc is not None and (
            not _is_finite_real(self.t_cc) or not (0.0 < self.t_cc < self.T_AGE)
        ):
            raise ValueError("cluster.t_cc must satisfy 0 < t_cc < T_AGE")
        for opt_pos in ("r_c_final", "M1"):
            val = getattr(self, opt_pos)
            if val is not None and (not _is_finite_real(val) or val <= 0.0):
                raise ValueError(f"cluster.{opt_pos} must be finite and positive")
        if not _is_finite_real(self.r_max) or self.r_max < 0.0:
            raise ValueError("cluster.r_max must be finite and non-negative")
        if self.r_max == 0.0:
            sol0 = _solve_king_ode(round(float(self.W0), 6))
            object.__setattr__(self, "r_max", float(sol0.x_t * self.r_c))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> King:
        return cls(**_validate_dataclass_from_dict(cls, data, "king"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "king",
            **{k: v for k, v in asdict(self).items() if v is not None},
        }

    def _W0_at(self, t: float) -> float:
        t_c = min(max(float(t), 0.0), self.T_AGE)
        w_end = self.W0 if self.W0_final is None else self.W0_final
        if self.t_cc is not None and self.W0_cc is not None:
            if t_c <= self.t_cc:
                return self.W0 + (self.W0_cc - self.W0) * (t_c / self.t_cc)
            return self.W0_cc + (w_end - self.W0_cc) * (
                (t_c - self.t_cc) / (self.T_AGE - self.t_cc)
            )
        return self.W0 + (w_end - self.W0) * (t_c / self.T_AGE)

    def _rc_at(self, t: float) -> float:
        if self.r_c_final is None:
            return self.r_c
        frac = min(max(float(t), 0.0) / self.T_AGE, 1.0)
        return self.r_c + (self.r_c_final - self.r_c) * frac

    def _M_at(self, t: float) -> float:
        if self.M1 is None:
            return self.M0
        frac = min(max(float(t), 0.0) / self.T_AGE, 1.0)
        return self.M0 + (self.M1 - self.M0) * frac

    def _sol_at(self, t: float) -> _KingSolution:
        return _solve_king_ode(round(self._W0_at(t), 4))

    def tidal_radius(self, t: float = 0.0) -> float:
        return float(self._sol_at(t).x_t * self._rc_at(t))

    def concentration(self, t: float = 0.0) -> float:
        return float(math.log10(self._sol_at(t).x_t))

    def radius(
        self, lagrange: float | np.ndarray, t: float | np.ndarray
    ) -> float | np.ndarray:
        lag_arr, t_arr = np.broadcast_arrays(
            np.asarray(lagrange, dtype=np.float64), np.asarray(t, dtype=np.float64)
        )
        out = np.empty_like(lag_arr)
        for t_val in np.unique(t_arr):
            mask = t_arr == t_val
            sol = self._sol_at(float(t_val))
            rc = self._rc_at(float(t_val))
            out[mask] = np.interp(np.clip(lag_arr[mask], 0.0, 1.0), sol.lag, sol.x) * rc
        return float(out) if np.ndim(lagrange) == 0 and np.ndim(t) == 0 else out

    def local_environment(
        self, r: float | np.ndarray, t: float | np.ndarray
    ) -> LocalEnvironment:
        r_arr, t_arr = np.broadcast_arrays(
            np.asarray(r, dtype=np.float64), np.asarray(t, dtype=np.float64)
        )
        n_tot = np.empty_like(r_arr)
        sigma_v = np.empty_like(r_arr)
        for t_val in np.unique(t_arr):
            mask = t_arr == t_val
            tf = float(t_val)
            sol = self._sol_at(tf)
            rc = self._rc_at(tf)
            M_t = self._M_at(tf)
            rho0 = M_t / (rc**3 * sol.m_tilde_tot)
            sigma0_sq = (
                4.0 * math.pi * G * M_t / (9.0 * rc * AU_PER_PC * sol.m_tilde_tot)
            )
            x = np.asarray(r_arr[mask], dtype=np.float64) / rc
            rho_r = np.interp(x, sol.x, sol.rho_ratio, right=0.0)
            sig2_r = np.interp(x, sol.x, sol.sigma2_ratio, right=0.0)
            n_tot[mask] = (rho0 * rho_r) / (self.M_avg * 1.0e6)
            sigma_v[mask] = np.sqrt(np.maximum(0.0, sigma0_sq * sig2_r))
        if np.ndim(r) == 0 and np.ndim(t) == 0:
            return LocalEnvironment(n_tot=float(n_tot), sigma_v=float(sigma_v))
        return LocalEnvironment(n_tot=n_tot, sigma_v=sigma_v)

    def enclosed_mass_fraction(self, r: float, t: float) -> float:
        sol = self._sol_at(t)
        rc = self._rc_at(t)
        return float(np.interp(r / rc, sol.x, sol.lag, left=0.0, right=1.0))


# ---------------------------------------------------------------------------
# Elson-Fall-Freeman (1987) profile for young massive & open clusters
# ---------------------------------------------------------------------------


@lru_cache(maxsize=128)
def _eff_jeans_table(gamma_key: float) -> tuple[np.ndarray, np.ndarray]:
    """Precompute dimensionless sigma_v^2(s) * a / (G M) on s = x^2/(1+x^2) in [0, 1]."""
    g = float(gamma_key)
    q = 0.5 * (g - 2.0)
    n_pts = 512
    # Grid in s = x^2 / (1 + x^2) from 0 to 1
    s_grid = np.linspace(0.0, 1.0, n_pts, dtype=np.float64)
    nodes, weights = np.polynomial.legendre.leggauss(16)
    mid = 0.5 * (s_grid[:-1] + s_grid[1:])
    half = 0.5 * (s_grid[1:] - s_grid[:-1])
    sq = mid[:, None] + half[:, None] * nodes[None, :]

    # Integrand: I_s(3/2, (g-2)/2) * s^(-3/2) * (1 - s)^(g/2)
    # Regular at s -> 0 since I_s(3/2, q) ~ s^(3/2) / (1.5 * B(3/2, q))
    inc = betainc(1.5, q, sq)
    integrand = inc * (sq**-1.5) * ((1.0 - sq) ** (0.5 * g))
    sub = half * np.sum(integrand * weights[None, :], axis=1)

    # Integral from s_i to 1
    tail = np.zeros(n_pts, dtype=np.float64)
    tail[:-1] = np.cumsum(sub[::-1])[::-1]

    sig2_tilde = np.zeros(n_pts, dtype=np.float64)
    sig2_tilde[:-1] = 0.5 * ((1.0 - s_grid[:-1]) ** (-0.5 * (g + 1.0))) * tail[:-1]
    sig2_tilde[-1] = 0.0
    return s_grid, sig2_tilde


@dataclass(frozen=True)
class EFF(Cluster):
    """Elson-Fall-Freeman (1987) profile rho(r) ~ (1 + r^2/a^2)^(-(gamma+1)/2)."""

    M0: float  # M_sun
    a0: float  # pc
    gamma: float  # > 2.0 (Plummer is gamma = 4.0)
    M_avg: float  # M_sun
    M1: float | None = None  # M_sun
    a1: float | None = None  # pc (optional final scale radius after expansion)
    T_AGE: float = 100.0  # Myr
    t_exp: float = 0.0  # Myr (0 = linear expansion over T_AGE; >0 = exp relaxation)
    r_max: float = 100.0  # pc

    def __post_init__(self) -> None:
        for name in ("M0", "a0", "M_avg", "T_AGE", "r_max"):
            v = getattr(self, name)
            if not _is_finite_real(v) or v <= 0.0:
                raise ValueError(f"cluster.{name} must be finite and positive")
        if not _is_finite_real(self.gamma) or self.gamma <= 2.0:
            raise ValueError("cluster.gamma must be finite and > 2.0 for finite mass")
        if not _is_finite_real(self.t_exp) or self.t_exp < 0.0:
            raise ValueError("cluster.t_exp must be finite and non-negative")
        for opt_pos in ("M1", "a1"):
            val = getattr(self, opt_pos)
            if val is not None and (not _is_finite_real(val) or val <= 0.0):
                raise ValueError(f"cluster.{opt_pos} must be finite and positive")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EFF:
        return cls(**_validate_dataclass_from_dict(cls, data, "eff"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "eff",
            **{k: v for k, v in asdict(self).items() if v is not None},
        }

    @property
    def _i_tot(self) -> float:
        return float(
            math.sqrt(math.pi)
            * sp_gamma(0.5 * (self.gamma - 2.0))
            / (4.0 * sp_gamma(0.5 * (self.gamma + 1.0)))
        )

    def _a_t(self, t: float | np.ndarray) -> float | np.ndarray:
        if self.a1 is None:
            return np.full_like(t, self.a0, dtype=np.float64) if np.ndim(t) else self.a0
        t_pos = np.maximum(t, 0.0)
        if self.t_exp > 0.0:
            return self.a0 + (self.a1 - self.a0) * (1.0 - np.exp(-t_pos / self.t_exp))
        frac = np.minimum(t_pos / self.T_AGE, 1.0)
        return self.a0 + (self.a1 - self.a0) * frac

    def _M_t(self, t: float | np.ndarray) -> float | np.ndarray:
        if self.M1 is None:
            return np.full_like(t, self.M0, dtype=np.float64) if np.ndim(t) else self.M0
        frac = np.clip(t / self.T_AGE, 0.0, 1.0)
        return self.M0 + (self.M1 - self.M0) * frac

    def radius(
        self, lagrange: float | np.ndarray, t: float | np.ndarray
    ) -> float | np.ndarray:
        lag_c = np.clip(np.asarray(lagrange, dtype=np.float64), 0.0, 1.0 - 1.0e-15)
        s = betaincinv(1.5, 0.5 * (self.gamma - 2.0), lag_c)
        x = np.sqrt(s / np.maximum(1.0 - s, 1.0e-300))
        out = x * self._a_t(t)
        return float(out) if np.ndim(lagrange) == 0 and np.ndim(t) == 0 else out

    def local_environment(
        self, r: float | np.ndarray, t: float | np.ndarray
    ) -> LocalEnvironment:
        a_t = self._a_t(t)
        M_t = self._M_t(t)
        x = np.asarray(r, dtype=np.float64) / a_t
        x2 = x * x
        rho = (
            M_t
            / (4.0 * math.pi * (a_t**3) * self._i_tot)
            * ((1.0 + x2) ** (-0.5 * (self.gamma + 1.0)))
        )
        s = x2 / (1.0 + x2)
        s_grid, sig2_grid = _eff_jeans_table(round(float(self.gamma), 6))
        sig2_tilde = np.interp(s, s_grid, sig2_grid)
        sigma_v = np.sqrt(np.maximum(0.0, G * M_t / (a_t * AU_PER_PC) * sig2_tilde))
        n_tot = rho / (self.M_avg * 1.0e6)
        if np.ndim(r) == 0 and np.ndim(t) == 0:
            return LocalEnvironment(n_tot=float(n_tot), sigma_v=float(sigma_v))
        return LocalEnvironment(n_tot=n_tot, sigma_v=sigma_v)

    def enclosed_mass_fraction(self, r: float, t: float) -> float:
        x = r / float(self._a_t(t))
        s = (x * x) / (1.0 + x * x)
        return float(betainc(1.5, 0.5 * (self.gamma - 2.0), s))


# ---------------------------------------------------------------------------
# Dehnen (1993) cuspy profile (Hernquist gamma=1, Jaffe gamma=2)
# ---------------------------------------------------------------------------

_GL8_X, _GL8_W = np.polynomial.legendre.leggauss(8)
_GL8_T = 0.5 * (_GL8_X + 1.0)
_GL8_WT = 0.5 * _GL8_W


def _dehnen_sigma2_tilde(u0: np.ndarray, gamma: float) -> np.ndarray:
    """Dimensionless sigma_v^2(r) * a / (G M) for Dehnen (1993), exact for all gamma in [0, 3)."""
    u = np.clip(np.asarray(u0, dtype=np.float64), 1.0e-12, 1.0 - 1.0e-12)
    out = np.empty_like(u)
    inner = u < 0.5
    outer = ~inner
    if np.any(inner):
        ui = u[inner]
        ln_u = np.log(ui)
        integral = np.zeros_like(ui)
        coeffs = (1.0, -4.0, 6.0, -4.0, 1.0)
        for k, c in enumerate(coeffs):
            q = (k + 2.0) - 2.0 * gamma
            term = -ln_u if abs(q) < 1.0e-10 else -np.expm1(q * ln_u) / q
            integral += c * term
        out[inner] = (ui**gamma) * ((1.0 - ui) ** -4.0) * integral
    if np.any(outer):
        uo = u[outer]
        v = 1.0 - uo
        # integral = v^5 * int_0^1 (1 - v*t)^(1 - 2*gamma) * t^4 dt
        # divide by (1 - u)^4 = v^4 -> v * int_0^1 (1 - v*t)^(1 - 2*gamma) * t^4 dt
        t_q = _GL8_T[None, :]
        w_q = _GL8_WT[None, :]
        integrand = ((1.0 - v[:, None] * t_q) ** (1.0 - 2.0 * gamma)) * (t_q**4)
        out[outer] = (uo**gamma) * v * np.sum(integrand * w_q, axis=1)
    return np.maximum(0.0, out)


@dataclass(frozen=True)
class Dehnen(Cluster):
    """Dehnen (1993) profile rho(r) ~ r^(-gamma) (r + a)^(gamma - 4), 0 <= gamma < 3."""

    M0: float  # M_sun
    a0: float  # pc
    gamma: float  # [0, 3); Hernquist = 1.0, Jaffe = 2.0
    M_avg: float  # M_sun
    M1: float | None = None  # M_sun
    a1: float | None = None  # pc
    T_AGE: float = 100.0  # Myr
    t_exp: float = 0.0  # Myr
    r_max: float = 100.0  # pc

    def __post_init__(self) -> None:
        for name in ("M0", "a0", "M_avg", "T_AGE", "r_max"):
            v = getattr(self, name)
            if not _is_finite_real(v) or v <= 0.0:
                raise ValueError(f"cluster.{name} must be finite and positive")
        if not _is_finite_real(self.gamma) or not (0.0 <= self.gamma < 3.0):
            raise ValueError("cluster.gamma must satisfy 0 <= gamma < 3")
        if not _is_finite_real(self.t_exp) or self.t_exp < 0.0:
            raise ValueError("cluster.t_exp must be finite and non-negative")
        for opt_pos in ("M1", "a1"):
            val = getattr(self, opt_pos)
            if val is not None and (not _is_finite_real(val) or val <= 0.0):
                raise ValueError(f"cluster.{opt_pos} must be finite and positive")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Dehnen:
        return cls(**_validate_dataclass_from_dict(cls, data, "dehnen"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "dehnen",
            **{k: v for k, v in asdict(self).items() if v is not None},
        }

    def _c_params(self) -> tuple[float, ...]:
        return (
            float(self.M0),
            float(self.M0 if self.M1 is None else self.M1),
            float(self.a0),
            float(self.a0 if self.a1 is None else self.a1),
            float(self.gamma),
            1.0 / (float(self.M_avg) * 1.0e6),
            float(self.T_AGE),
            float(self.t_exp),
        )

    def _a_t(self, t: float | np.ndarray) -> float | np.ndarray:
        if self.a1 is None:
            return np.full_like(t, self.a0, dtype=np.float64) if np.ndim(t) else self.a0
        t_pos = np.maximum(t, 0.0)
        if self.t_exp > 0.0:
            return self.a0 + (self.a1 - self.a0) * (1.0 - np.exp(-t_pos / self.t_exp))
        frac = np.minimum(t_pos / self.T_AGE, 1.0)
        return self.a0 + (self.a1 - self.a0) * frac

    def _M_t(self, t: float | np.ndarray) -> float | np.ndarray:
        if self.M1 is None:
            return np.full_like(t, self.M0, dtype=np.float64) if np.ndim(t) else self.M0
        frac = np.clip(t / self.T_AGE, 0.0, 1.0)
        return self.M0 + (self.M1 - self.M0) * frac

    def radius(
        self, lagrange: float | np.ndarray, t: float | np.ndarray
    ) -> float | np.ndarray:
        lag_c = np.clip(np.asarray(lagrange, dtype=np.float64), 0.0, 1.0 - 1.0e-15)
        u = lag_c ** (1.0 / (3.0 - self.gamma))
        out = self._a_t(t) * u / np.maximum(1.0 - u, 1.0e-300)
        return float(out) if np.ndim(lagrange) == 0 and np.ndim(t) == 0 else out

    def local_environment(
        self, r: float | np.ndarray, t: float | np.ndarray
    ) -> LocalEnvironment:
        a_t = self._a_t(t)
        M_t = self._M_t(t)
        r_arr = np.maximum(np.asarray(r, dtype=np.float64), 1.0e-12 * a_t)
        u = r_arr / (r_arr + a_t)
        rho = (
            ((3.0 - self.gamma) * M_t / (4.0 * math.pi * (a_t**3)))
            * (u ** (-self.gamma))
            * ((1.0 - u) ** 4.0)
        )
        sig2_tilde = _dehnen_sigma2_tilde(u, self.gamma)
        sigma_v = np.sqrt(np.maximum(0.0, G * M_t / (a_t * AU_PER_PC) * sig2_tilde))
        n_tot = rho / (self.M_avg * 1.0e6)
        if np.ndim(r) == 0 and np.ndim(t) == 0:
            return LocalEnvironment(n_tot=float(n_tot), sigma_v=float(sigma_v))
        return LocalEnvironment(n_tot=n_tot, sigma_v=sigma_v)

    def enclosed_mass_fraction(self, r: float, t: float) -> float:
        a_t = float(self._a_t(t))
        if r <= 0.0:
            return 0.0
        return float((r / (r + a_t)) ** (3.0 - self.gamma))


_CLUSTER_TYPES: dict[str, type[Cluster]] = {
    "plummer": Plummer,
    "king": King,
    "eff": EFF,
    "dehnen": Dehnen,
}


def cluster_from_dict(data: Mapping[str, Any]) -> Cluster:
    if not isinstance(data, Mapping):
        raise ValueError("[cluster] must be a table")
    ctype = data.get("type", "plummer")
    cls = _CLUSTER_TYPES.get(ctype)
    if cls is None:
        supported = ", ".join(f"'{k}'" for k in _CLUSTER_TYPES)
        raise ValueError(f"Unsupported cluster type '{ctype}'. Supported: {supported}")
    return cls.from_dict(data)  # type: ignore[attr-defined]
