from __future__ import annotations

import math
from dataclasses import dataclass
from enum import IntEnum
from typing import TYPE_CHECKING, Any, Final

import numpy as np

if TYPE_CHECKING:
    import pandas as pd

__all__ = [
    "G",
    "AU_PER_PC",
    "A_OVER_RH",
    "DAYS_PER_YEAR",
    "IAS15_ADAPTIVE_MODE",
    "IAS15_MIN_DT",
    "StopCode",
    "STOP_UNSET",
    "State",
    "RunResult",
]

G: Final[float] = 4.0 * math.pi**2  # au^3 M_sun^-1 yr^-2
AU_PER_PC: Final[float] = 206265.0
A_OVER_RH: Final[float] = 0.766  # sqrt(2^(2/3) - 1) ~ 0.76642
DAYS_PER_YEAR: Final[float] = 365.0

IAS15_ADAPTIVE_MODE: Final[int] = 2
IAS15_MIN_DT: Final[float] = 0.0

DEFAULT_PLANET_RADIUS_AU: Final[float] = 4.7e-4


class StopCode(IntEnum):
    NM = 0
    ION = 1
    TD = 2
    HJ = 3
    WJ = 4


STOP_UNSET: Final[int] = -1


@dataclass(slots=True)
class State:
    e: np.ndarray
    a: np.ndarray
    r_p: np.ndarray
    e_init: np.ndarray
    a_init: np.ndarray
    m1: np.ndarray
    m1_final: np.ndarray
    m2: np.ndarray
    m2_final: np.ndarray
    lagrange: np.ndarray
    lagrange_final: np.ndarray
    t: np.ndarray
    obliquity: np.ndarray
    omega_star: np.ndarray
    n_exchanges: np.ndarray
    comp_a: np.ndarray
    comp_e: np.ndarray
    comp_inc: np.ndarray
    comp_m: np.ndarray
    comp_active: np.ndarray
    n_scatterings: np.ndarray
    escaped: np.ndarray
    escape_time: np.ndarray
    stop_code: np.ndarray
    stop_time: np.ndarray

    @classmethod
    def empty(cls, n: int, *, r_p: float = DEFAULT_PLANET_RADIUS_AU) -> State:
        return cls(
            e=np.empty(n, np.float64),
            a=np.empty(n, np.float64),
            r_p=np.full(n, r_p, np.float64),
            e_init=np.empty(n, np.float64),
            a_init=np.empty(n, np.float64),
            m1=np.empty(n, np.float64),
            m1_final=np.empty(n, np.float64),
            m2=np.empty(n, np.float64),
            m2_final=np.empty(n, np.float64),
            lagrange=np.empty(n, np.float64),
            lagrange_final=np.empty(n, np.float64),
            t=np.zeros(n, np.float64),
            obliquity=np.zeros(n, np.float64),
            omega_star=np.zeros(n, np.float64),
            n_exchanges=np.zeros(n, np.int32),
            comp_a=np.zeros(n, np.float64),
            comp_e=np.zeros(n, np.float64),
            comp_inc=np.zeros(n, np.float64),
            comp_m=np.zeros(n, np.float64),
            comp_active=np.zeros(n, np.int8),
            n_scatterings=np.zeros(n, np.int32),
            escaped=np.zeros(n, np.int8),
            escape_time=np.full(n, np.nan, np.float64),
            stop_code=np.full(n, STOP_UNSET, np.int8),
            stop_time=np.zeros(n, np.float64),
        )

    def __len__(self) -> int:
        return self.e.shape[0]


@dataclass(frozen=True)
class RunResult:
    df: pd.DataFrame
    metadata: dict[str, Any]
