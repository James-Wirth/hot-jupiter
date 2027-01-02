from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.stats import binomtest

from hj import engine
from hj.config import NumericalSettings, PlanetConfig
from hj.io import runtime_metadata
from hj.types import G

__all__ = [
    "Encounter",
    "EncounterSettings",
    "integrate_encounter",
    "benchmark_encounters",
    "encounter_convergence",
    "summarize_convergence",
    "run_validation_study",
]

_DEFAULT_NUMERICS = NumericalSettings()
_REGIMES = [
    ("weak_slow", 2.0, 60.0, 0.3, 1.0),
    ("fast", 12.0, 15.0, 0.3, 1.0),
    ("penetrating", 3.0, 8.0, 0.3, 5.0),
    ("high_e", 5.0, 20.0, 0.99, 1.0),
    ("tidal_boundary", 3.0, 27.0, 0.6, 1.5),
    ("wide_planet", 6.0, 25.0, 0.6, 20.0),
]


@dataclass(frozen=True)
class Encounter:
    name: str
    v_infty: float
    b: float
    lan: float
    inc: float
    aop: float
    e: float
    a: float
    m1: float
    m2: float
    m3: float
    mean_anomaly_at_pericentre: float

    def __post_init__(self) -> None:
        vals = asdict(self)
        vals.pop("name")
        if not self.name or not all(math.isfinite(v) for v in vals.values()):
            raise ValueError("Encounter requires a name and finite parameters")
        if min(self.v_infty, self.b, self.a, self.m1, self.m2, self.m3) <= 0:
            raise ValueError(
                "Speed, impact parameter, semimajor axis and masses must be positive"
            )
        if not 0 <= self.e < 1 or not 0 <= self.inc <= math.pi:
            raise ValueError("Require 0 <= eccentricity < 1 and 0 <= inclination <= pi")

    def arguments(self) -> tuple[float, ...]:
        return (
            self.v_infty,
            self.b,
            self.lan,
            self.inc,
            self.aop,
            self.e,
            self.a,
            self.m1,
            self.m2,
            self.m3,
        )


@dataclass(frozen=True)
class EncounterSettings:
    xi: float = _DEFAULT_NUMERICS.encounter_xi
    epsilon: float = _DEFAULT_NUMERICS.ias15_epsilon

    def __post_init__(self) -> None:
        if not 0 < self.xi < 1 or not math.isfinite(self.epsilon) or self.epsilon <= 0:
            raise ValueError("Require 0 < xi < 1 and finite epsilon > 0")


def _invariants(
    masses: np.ndarray, state18: np.ndarray
) -> tuple[float, float, np.ndarray, float]:
    pos, vel = state18[:9].reshape(3, 3), state18[9:].reshape(3, 3)
    kinetic = float(np.sum(masses[:, None] * vel**2) / 2)
    potential = sum(
        -G * masses[i] * masses[j] / np.linalg.norm(pos[j] - pos[i])
        for i in range(3)
        for j in range(i + 1, 3)
    )
    ang = masses[:, None] * np.cross(pos, vel)
    return (
        kinetic + potential,
        kinetic + abs(potential),
        ang.sum(axis=0),
        float(np.linalg.norm(ang, axis=1).sum()),
    )


def _two_body_orbit(
    m_primary: float, m_secondary: float, r_vec: np.ndarray, v_vec: np.ndarray
) -> tuple[float, float]:
    mu = G * (m_primary + m_secondary)
    r = float(np.linalg.norm(r_vec))
    v2 = float(np.dot(v_vec, v_vec))
    h = np.cross(r_vec, v_vec)
    e = float(np.linalg.norm(np.cross(v_vec, h) / mu - r_vec / r))
    a = 1.0 / (2.0 / r - v2 / mu)
    return a, e


def _integrate_dop853(
    masses: np.ndarray, init18: np.ndarray, duration: float, rtol: float, atol: float
) -> np.ndarray:
    def deriv(_t: float, state: np.ndarray) -> np.ndarray:
        r = state[:9].reshape(3, 3)
        disp = r[None, :, :] - r[:, None, :]
        dist2 = np.sum(disp**2, axis=2)
        np.fill_diagonal(dist2, np.inf)
        acc = G * np.sum(disp * (masses[None, :] / dist2**1.5)[:, :, None], axis=1)
        return np.concatenate((state[9:], acc.ravel()))

    sol = solve_ivp(
        deriv, (0.0, duration), init18, method="DOP853", rtol=rtol, atol=atol
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.y[:, -1]


def integrate_encounter(
    encounter: Encounter,
    settings: EncounterSettings | None = None,
    *,
    integrator: str = "ias15",
    rtol: float = 1e-11,
    atol: float = 1e-13,
    planet: PlanetConfig | None = None,
) -> dict[str, Any]:
    settings = EncounterSettings() if settings is None else settings
    if integrator not in {"ias15", "dop853"}:
        raise ValueError("Integrator must be ias15 or dop853")
    if not all(math.isfinite(v) and v > 0 for v in (rtol, atol)):
        raise ValueError("DOP853 tolerances must be finite and positive")

    start = perf_counter()
    c_res = engine.eval_encounter(
        *encounter.arguments(),
        encounter.mean_anomaly_at_pericentre,
        xi=settings.xi,
        epsilon=settings.epsilon,
        phase_at_pericentre=True,
        integrate=(integrator == "ias15"),
        need_state=True,
    )
    masses = np.array([encounter.m1, encounter.m2, encounter.m3], dtype=np.float64)
    init18 = c_res["init_state"]
    duration = c_res["duration"]
    e0, e_scale, l0, l_scale = _invariants(masses, init18)

    if integrator == "ias15":
        final18 = c_res["final_state"]
        final_e, final_a = c_res["final_e"], c_res["final_a"]
        perturber_bound = c_res["perturber_bound"]
    else:
        final18 = _integrate_dop853(masses, init18, duration, rtol, atol)
        pos1, vel1 = final18[:9].reshape(3, 3), final18[9:].reshape(3, 3)
        final_a, final_e = _two_body_orbit(
            encounter.m1, encounter.m2, pos1[1] - pos1[0], vel1[1] - vel1[0]
        )
        other_a, other_e = _two_body_orbit(
            encounter.m3, encounter.m2, pos1[1] - pos1[2], vel1[1] - vel1[2]
        )
        perturber_bound = other_a > 0 and other_e < 1

    e1, _, l1, _ = _invariants(masses, final18)
    q = final_a * (1.0 - final_e)
    host_bound = final_a > 0 and final_e < 1
    pl = PlanetConfig() if planet is None else planet
    r_td = pl.eta * pl.radius * (encounter.m1 / encounter.m2) ** (1.0 / 3.0)
    return {
        **asdict(encounter),
        **asdict(settings),
        "integrator": integrator,
        "dop853_rtol": rtol if integrator == "dop853" else None,
        "dop853_atol": atol if integrator == "dop853" else None,
        "duration_years": duration,
        "runtime_seconds": perf_counter() - start,
        "tidal_ratio": c_res["r_p"] / encounter.a,
        "slowness_at_default_xi": c_res["base_duration"]
        / math.sqrt(encounter.a**3 / (encounter.m1 + encounter.m2)),
        "analytic_valid": c_res["analytic_valid"],
        "analytic_delta_e": c_res["analytic_delta_e"],
        "delta_e": final_e - encounter.e,
        "delta_a": final_a - encounter.a,
        "final_e": final_e,
        "final_a": final_a,
        "final_q": q,
        "host_bound": host_bound,
        "endpoint_class": "ION" if not host_bound else "TD" if q < r_td else "BOUND",
        "perturber_bound_at_endpoint": perturber_bound,
        "endpoint_energy_error_scaled": abs(e1 - e0) / e_scale,
        "endpoint_angular_momentum_error_scaled": float(
            np.linalg.norm(l1 - l0) / l_scale
        ),
    }


def benchmark_encounters(seed: int = 42, phases: int = 2) -> list[Encounter]:
    if phases < 1:
        raise ValueError("phases must be positive")
    rngs = [
        np.random.default_rng(c)
        for c in np.random.SeedSequence(seed).spawn(len(_REGIMES))
    ]
    return [
        Encounter(
            f"{name}_{phase:03d}",
            v,
            b,
            1.0,
            1.0,
            1.0,
            e,
            a,
            0.5,
            0.001,
            0.5,
            float(rng.uniform(-math.pi, math.pi)),
        )
        for (name, v, b, e, a), rng in zip(_REGIMES, rngs, strict=True)
        for phase in range(phases)
    ]


def encounter_convergence(
    encounters: list[Encounter],
    settings: list[EncounterSettings],
    reference: EncounterSettings | None = None,
) -> pd.DataFrame:
    ref = EncounterSettings(1e-6, 1e-12) if reference is None else reference
    if not encounters or not settings:
        raise ValueError("Provide encounters and numerical settings")
    if len({e.name for e in encounters}) != len(encounters):
        raise ValueError("Encounter names must be unique")
    if any(ref.xi > s.xi or ref.epsilon > s.epsilon for s in settings):
        raise ValueError(
            "Reference must use at least as small xi and epsilon as every trial"
        )
    rows = []
    for enc in encounters:
        ref_res = integrate_encounter(enc, ref)
        for s in settings:
            res = integrate_encounter(enc, s)
            res.update(
                {
                    "reference_xi": ref.xi,
                    "reference_epsilon": ref.epsilon,
                    "reference_delta_e": ref_res["delta_e"],
                    "reference_delta_a": ref_res["delta_a"],
                    "reference_final_q": ref_res["final_q"],
                    "reference_host_bound": ref_res["host_bound"],
                    "reference_endpoint_class": ref_res["endpoint_class"],
                    "endpoint_class_disagreement": res["endpoint_class"]
                    != ref_res["endpoint_class"],
                    "reference_energy_error_scaled": ref_res[
                        "endpoint_energy_error_scaled"
                    ],
                    "reference_angular_momentum_error_scaled": ref_res[
                        "endpoint_angular_momentum_error_scaled"
                    ],
                    "reference_runtime_seconds": ref_res["runtime_seconds"],
                    "abs_delta_e_error": abs(res["delta_e"] - ref_res["delta_e"]),
                    "abs_delta_a_error_over_initial_a": abs(
                        res["delta_a"] - ref_res["delta_a"]
                    )
                    / enc.a,
                    "abs_q_error_over_initial_q": abs(
                        res["final_q"] - ref_res["final_q"]
                    )
                    / (enc.a * (1.0 - enc.e)),
                    "host_bound_disagreement": res["host_bound"]
                    != ref_res["host_bound"],
                }
            )
            rows.append(res)
    return pd.DataFrame(rows)


def summarize_convergence(
    results: pd.DataFrame, confidence: float = 0.95
) -> pd.DataFrame:
    if results.empty or not 0 < confidence < 1:
        raise ValueError("Provide nonempty results and 0 < confidence < 1")
    data = results.assign(regime=results.name.str.rsplit("_", n=1).str[0])
    rows = []
    for (regime, xi, eps), grp in data.groupby(["regime", "xi", "epsilon"]):
        if grp.name.duplicated().any():
            raise ValueError("Duplicate encounter within a numerical setting")
        n = len(grp)
        dis = int(grp.endpoint_class_disagreement.sum())
        iv = binomtest(dis, n).proportion_ci(confidence, method="exact")
        surv = grp[grp.host_bound & grp.reference_host_bound]
        row: dict[str, Any] = {
            "regime": regime,
            "xi": xi,
            "epsilon": eps,
            "phases": n,
            "class_disagreements": dis,
            "class_disagreement_fraction": dis / n,
            "class_disagreement_lower": iv.low,
            "class_disagreement_upper": iv.high,
            "confidence": confidence,
            "host_bound_disagreements": int(grp.host_bound_disagreement.sum()),
            "energy_error_max": grp.endpoint_energy_error_scaled.max(),
            "surviving_pairs": len(surv),
            "ionised_pairs": int((~grp.host_bound & ~grp.reference_host_bound).sum()),
        }
        for col in ("abs_delta_e_error", "abs_q_error_over_initial_q"):
            row[f"{col}_median"] = grp[col].median()
            row[f"{col}_p95"] = grp[col].quantile(0.95)
            row[f"{col}_max"] = grp[col].max()
            row[f"surviving_{col}_p95"] = surv[col].quantile(0.95)
            row[f"surviving_{col}_max"] = surv[col].max()
        rows.append(row)
    return pd.DataFrame(rows)


def run_validation_study(
    output: Path | str,
    *,
    seed: int = 42,
    phases: int = 2,
    xi: Sequence[float] = (1e-3, 1e-4, 1e-5),
    epsilon: Sequence[float] = (1e-9, 1e-11),
    reference_xi: float = 1e-6,
    reference_epsilon: float = 1e-12,
    regimes: Sequence[str] | None = None,
    independent_check: bool = False,
) -> pd.DataFrame:
    encounters = benchmark_encounters(seed, phases)
    if regimes:
        avail = {e.name.rsplit("_", 1)[0] for e in encounters}
        if not set(regimes) <= avail:
            raise ValueError(f"Regimes must be selected from {sorted(avail)}")
        encounters = [e for e in encounters if e.name.rsplit("_", 1)[0] in regimes]
    settings = [EncounterSettings(x, e) for x in xi for e in epsilon]
    ref = EncounterSettings(reference_xi, reference_epsilon)
    if any(ref.xi > s.xi or ref.epsilon > s.epsilon for s in settings):
        raise ValueError(
            "Reference xi and epsilon must be no larger than the trial values"
        )

    out_dir = Path(output)
    out_dir.mkdir(parents=True, exist_ok=False)
    metadata = {
        **runtime_metadata(),
        "seed": seed,
        "phase_reference": "unperturbed planetary mean anomaly at perturber pericentre",
        "phase_sampling_scheme": "per_regime_seed_sequence_v1",
        "encounters": [asdict(e) for e in encounters],
        "settings": [asdict(s) for s in settings],
        "reference": asdict(ref),
        "independent_check": independent_check,
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    results = encounter_convergence(encounters, settings, ref)
    results.to_parquet(out_dir / "convergence.parquet", index=False)
    summary = summarize_convergence(results)
    summary.to_csv(out_dir / "summary.csv", index=False)
    if independent_check:
        rows = [
            integrate_encounter(enc, integrator=m)
            for enc in encounters
            if enc.name.startswith("fast_")
            for m in ("ias15", "dop853")
        ]
        pd.DataFrame(rows).to_parquet(out_dir / "independent.parquet", index=False)
    return summary
