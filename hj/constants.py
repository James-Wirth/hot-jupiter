from __future__ import annotations

import math
from typing import Final

__all__ = [
    "G",
    "AU_PER_PC",
    "A_OVER_RH",
    "DAYS_PER_YEAR",
]

# Gravitational constant in natural units (au^3 M_sun^-1 yr^-2)
G: Final[float] = 4.0 * math.pi**2

# Astronomical units per parsec
AU_PER_PC: Final[float] = 206265.0

# Plummer scale radius / half-mass radius ratio: sqrt(2^(2/3) - 1) ~ 0.76642
A_OVER_RH: Final[float] = 0.766

# Nominal days per year used in HJ/WJ orbital period cutoffs
DAYS_PER_YEAR: Final[float] = 365.0
