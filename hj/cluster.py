from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import MISSING, asdict, dataclass, fields
from typing import Any, NamedTuple

import numpy as np

from hj.types import A_OVER_RH, AU_PER_PC, G

__all__ = ["LocalEnvironment", "Cluster", "Plummer"]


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
