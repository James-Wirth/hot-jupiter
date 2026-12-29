from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, NamedTuple

import numpy as np

from hj.config import PlummerConfig
from hj.constants import A_OVER_RH, AU_PER_PC, G

__all__ = ["LocalEnvironment", "Cluster", "Plummer"]


class LocalEnvironment(NamedTuple):
    n_tot: float | np.ndarray
    sigma_v: float | np.ndarray


class Cluster(ABC):
    def __init__(self, r_max: float = 100.0):
        if not np.isfinite(r_max) or r_max <= 0:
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
        if rng is None:
            rng = np.random.default_rng()
        cdf_max = self.enclosed_mass_fraction(self.r_max, t)
        if not (0 < cdf_max <= 1):
            raise ValueError(
                f"Invalid CDF value {cdf_max:.3f} returned for r_max={self.r_max} at time t={t}"
            )
        bins = np.linspace(0.0, cdf_max, n_samples + 1)
        return rng.uniform(bins[:-1], bins[1:])


class Plummer(Cluster):
    def __init__(
        self,
        N0: float,
        R0: float,
        A: float,
        M_avg: float,
        M0: float,
        M1: float,
        T_AGE: float,
        r_max: float = 100.0,
    ):
        cfg = PlummerConfig(
            N0=N0,
            R0=R0,
            A=A,
            M_avg=M_avg,
            M0=M0,
            M1=M1,
            T_AGE=T_AGE,
            r_max=r_max,
        )
        super().__init__(r_max=cfg.r_max)
        self.N0 = float(cfg.N0)
        self.R0 = float(cfg.R0)
        self.A = float(cfg.A)
        self.M_avg = float(cfg.M_avg)
        self.M0 = float(cfg.M0)
        self.M1 = float(cfg.M1)
        self.T_AGE = float(cfg.T_AGE)
        self.M_fixed = self.N0 * self.M_avg
        self._inv_m_avg_e6 = 1.0 / (self.M_avg * 1.0e6)

    def __repr__(self) -> str:
        return (
            f"Plummer(N0={self.N0!r}, R0={self.R0!r}, A={self.A!r}, "
            f"M_avg={self.M_avg!r}, M0={self.M0!r}, M1={self.M1!r}, "
            f"T_AGE={self.T_AGE!r}, r_max={self.r_max!r})"
        )

    @classmethod
    def from_config(cls, config: PlummerConfig) -> Plummer:
        return cls(
            N0=config.N0,
            R0=config.R0,
            A=config.A,
            M_avg=config.M_avg,
            M0=config.M0,
            M1=config.M1,
            T_AGE=config.T_AGE,
            r_max=config.r_max,
        )

    def to_config(self) -> PlummerConfig:
        return PlummerConfig(
            N0=self.N0,
            R0=self.R0,
            A=self.A,
            M_avg=self.M_avg,
            M0=self.M0,
            M1=self.M1,
            T_AGE=self.T_AGE,
            r_max=self.r_max,
        )

    def to_dict(self) -> dict[str, Any]:
        return self.to_config().to_dict()

    def _a_t(self, t: float | np.ndarray) -> float | np.ndarray:
        rh = (self.R0**1.5 + self.A * t) ** (2.0 / 3.0)
        return A_OVER_RH * rh

    def _M_t(self, t: float | np.ndarray) -> float | np.ndarray:
        return self.M0 + (self.M1 - self.M0) * (t / self.T_AGE)

    def radius(
        self, lagrange: float | np.ndarray, t: float | np.ndarray
    ) -> float | np.ndarray:
        a_t = self._a_t(t)
        u = lagrange ** (2.0 / 3.0)
        return np.sqrt(u / (1.0 - u)) * a_t

    def local_environment(
        self, r: float | np.ndarray, t: float | np.ndarray
    ) -> LocalEnvironment:
        a_t = self._a_t(t)
        rho = (
            (3.0 * self.M_fixed)
            / (4.0 * np.pi * a_t**3)
            * (1.0 + (r / a_t) ** 2) ** -2.5
        )
        n_tot = rho * self._inv_m_avg_e6
        r_au = r * AU_PER_PC
        a_au = a_t * AU_PER_PC
        sigma_v = np.sqrt(G * self._M_t(t) / (6.0 * np.sqrt(r_au**2 + a_au**2)))
        return LocalEnvironment(n_tot=n_tot, sigma_v=sigma_v)

    def enclosed_mass_fraction(self, r: float, t: float) -> float:
        a_t = self._a_t(t)
        x = r / a_t
        return float((x**3) / ((1.0 + x**2) ** 1.5))
