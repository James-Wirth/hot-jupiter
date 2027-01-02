from __future__ import annotations

import logging
import math
from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy.stats import binomtest, norm, t

from hj.types import DAYS_PER_YEAR, StopCode

__all__ = [
    "filter_outcomes",
    "outcome_probabilities",
    "outcome_diagnostics",
    "outcome_intervals",
    "replicate_probabilities",
    "replicate_intervals",
    "paired_replicate_comparison",
    "paired_outcome_transitions",
    "binomial_sample_size",
    "project_radius",
    "radius_histogram",
    "orbital_period_days",
    "obliquity_summary",
    "field_vs_cluster_summary",
    "mass_loss_summary",
]

logger = logging.getLogger(__name__)
LabelOrEnum = str | StopCode

_OUTCOMES: dict[str, int] = {sc.name: sc.value for sc in StopCode}


def _to_code(label: LabelOrEnum) -> int:
    if isinstance(label, StopCode):
        return label.value
    try:
        return StopCode[label].value
    except KeyError as err:
        raise ValueError(
            f"Invalid outcome label: {label}. Valid keys: {list(_OUTCOMES)}"
        ) from err


def _codes(labels: Iterable[LabelOrEnum]) -> list[int]:
    return [_to_code(lbl) for lbl in labels]


def _validate_confidence(confidence: float) -> None:
    if not 0 < confidence < 1:
        raise ValueError("confidence must lie strictly between zero and one")


def _validate_codes(stop_codes: ArrayLike) -> np.ndarray:
    codes = np.asarray(stop_codes)
    if codes.ndim != 1 or not np.isin(codes, list(_OUTCOMES.values())).all():
        raise ValueError(
            "Outcomes must be a one-dimensional array of completed stop codes"
        )
    return codes


def filter_outcomes(
    df: pd.DataFrame,
    *,
    include: Sequence[LabelOrEnum] | None = None,
    exclude: Sequence[LabelOrEnum] | None = None,
    sample_frac: dict[LabelOrEnum, float] | None = None,
    r_range: tuple[float, float] | None = None,
    r_max: float | None = None,
    random_state: int | None = 0,
) -> pd.DataFrame:
    out = df
    if include:
        out = out[out["stop_code"].isin(_codes(include))]
    if exclude:
        out = out[~out["stop_code"].isin(_codes(exclude))]
    if r_range is not None:
        out = out[out["r"].between(*r_range)]
    elif r_max is not None:
        out = out[out["r"] <= r_max]
    if sample_frac:
        frac_by_code = {_to_code(lbl): frac for lbl, frac in sample_frac.items()}
        parts = [
            g.sample(frac=frac, random_state=random_state)
            if (frac := frac_by_code.get(code)) is not None
            else g
            for code, g in out.groupby("stop_code", sort=False)
        ]
        out = pd.concat(parts, ignore_index=True) if parts else out.iloc[0:0]
    return out


def outcome_probabilities(
    df: pd.DataFrame,
    *,
    r_range: tuple[float, float] | None = None,
    r_max: float | None = None,
) -> dict[str, float]:
    sub = filter_outcomes(df, r_range=r_range, r_max=r_max)
    counts = sub["stop_code"].value_counts()
    total = int(counts.sum())
    if total == 0:
        logger.warning("[outcome_probabilities] empty filtered dataset.")
        return {label: 0.0 for label in _OUTCOMES}
    return {
        label: float(counts.get(code, 0)) / total for label, code in _OUTCOMES.items()
    }


def outcome_diagnostics(
    df: pd.DataFrame,
    *,
    r_range: tuple[float, float] | None = None,
    r_max: float | None = None,
) -> pd.DataFrame:
    sub = (
        filter_outcomes(df, r_range=r_range, r_max=r_max)
        if (r_range is not None or r_max is not None)
        else df
    )
    required = {"e", "a", "stop_code"}
    if missing := sorted(required - set(sub.columns)):
        raise ValueError(f"Missing columns: {missing}")
    ecc = pd.to_numeric(sub.e, errors="coerce")
    sma = pd.to_numeric(sub.a, errors="coerce")
    finite = np.isfinite(ecc) & np.isfinite(sma)
    ionised = sub.stop_code == StopCode.ION
    valid_code = sub.stop_code.isin(list(_OUTCOMES.values()))
    flags = pd.DataFrame(
        {
            "negative_eccentricity": ecc < 0,
            "nonfinite_orbit": ~finite,
            "nonpositive_bound_semimajor_axis": finite & ~ionised & (sma <= 0),
            "unbound_eccentricity_in_bound_outcome": finite & ~ionised & (ecc >= 1),
            "bound_orbit_in_ionised_outcome": finite
            & ionised
            & (sma > 0)
            & (ecc >= 0)
            & (ecc < 1),
            "invalid_stop_code": ~valid_code,
        },
        index=sub.index,
    )
    flags["flagged_system"] = flags.any(axis=1)
    masks = {
        **{sc.name: sub.stop_code == sc.value for sc in StopCode},
        "UNCLASSIFIED": ~valid_code,
        "ALL": pd.Series(True, index=sub.index),
    }
    rows = [
        {
            "outcome": label,
            "total": len(sel := flags.loc[mask]),
            **{name: int(sel[name].sum()) for name in flags},
            "flagged_fraction": sel.flagged_system.mean() if len(sel) else np.nan,
        }
        for label, mask in masks.items()
    ]
    return pd.DataFrame(rows).set_index("outcome")


def outcome_intervals(
    stop_codes: ArrayLike, confidence: float = 0.95, method: str = "wilson"
) -> pd.DataFrame:
    _validate_confidence(confidence)
    if method not in {"wilson", "exact"}:
        raise ValueError("method must be wilson or exact")
    codes = _validate_codes(stop_codes)
    total = len(codes)
    rows = []
    for label, code in _OUTCOMES.items():
        count = int(np.count_nonzero(codes == code))
        if total:
            iv = binomtest(count, total).proportion_ci(confidence, method=method)
            lower, upper = iv.low, iv.high
        else:
            lower = upper = np.nan
        rows.append(
            {
                "outcome": label,
                "count": count,
                "total": total,
                "probability": count / total if total else np.nan,
                "lower": lower,
                "upper": upper,
                "confidence": confidence,
                "method": method,
            }
        )
    return pd.DataFrame(rows).set_index("outcome")


def replicate_probabilities(
    df: pd.DataFrame, replicate_column: str = "replicate_id"
) -> pd.DataFrame:
    if df.empty or df[replicate_column].isna().any():
        raise ValueError("Replicates must be nonempty and have complete identifiers")
    _validate_codes(df.stop_code)
    if "system_id" in df and df.duplicated([replicate_column, "system_id"]).any():
        raise ValueError(
            "Repeated systems within a replicate; check for reused seeds or duplicate runs"
        )
    counts = pd.crosstab(df[replicate_column], df.stop_code).reindex(
        columns=list(_OUTCOMES.values()), fill_value=0
    )
    counts.columns = list(_OUTCOMES)
    return counts.div(counts.sum(axis=1), axis=0)


def _mean_interval(
    values: np.ndarray | Sequence[float],
    confidence: float,
    bounds: tuple[float, float],
) -> tuple[float, float, float, float, str]:
    n = len(values)
    mean = float(np.mean(values))
    se = float(np.std(values, ddof=1) / np.sqrt(n))
    if np.ptp(values) <= 8 * np.finfo(float).eps * max(1.0, abs(mean)):
        return mean, 0.0, *bounds, "unresolved"
    hw = float(t.ppf((1 + confidence) / 2, n - 1) * se)
    return mean, se, max(bounds[0], mean - hw), min(bounds[1], mean + hw), "estimated"


def replicate_intervals(
    df: pd.DataFrame,
    confidence: float = 0.95,
    replicate_column: str = "replicate_id",
) -> pd.DataFrame:
    _validate_confidence(confidence)
    probs = replicate_probabilities(df, replicate_column)
    if len(probs) < 2:
        raise ValueError("At least two independent replicates are required")
    rows = []
    for label in _OUTCOMES:
        mean, err, lo, hi, status = _mean_interval(
            probs[label].to_numpy(), confidence, (0.0, 1.0)
        )
        rows.append(
            {
                "outcome": label,
                "probability": mean,
                "standard_error": err,
                "lower": lo,
                "upper": hi,
                "replicates": len(probs),
                "confidence": confidence,
                "status": status,
                "method": "replicate_student_t",
            }
        )
    return pd.DataFrame(rows).set_index("outcome")


def paired_replicate_comparison(
    treatment: pd.DataFrame,
    baseline: pd.DataFrame,
    confidence: float = 0.95,
    replicate_column: str = "replicate_id",
) -> pd.DataFrame:
    _validate_confidence(confidence)
    tr = replicate_probabilities(treatment, replicate_column)
    bl = replicate_probabilities(baseline, replicate_column)
    if set(tr.index) != set(bl.index):
        raise ValueError(
            "Treatment and baseline must contain the same replicate identifiers"
        )
    bl = bl.loc[tr.index]
    if len(tr) < 2:
        raise ValueError("At least two independent replicate pairs are required")
    rows = []
    for label in _OUTCOMES:
        diff, err, lo, hi, status = _mean_interval(
            (tr[label] - bl[label]).to_numpy(), confidence, (-1.0, 1.0)
        )
        rows.append(
            {
                "outcome": label,
                "treatment_probability": tr[label].mean(),
                "baseline_probability": bl[label].mean(),
                "difference": diff,
                "standard_error": err,
                "lower": lo,
                "upper": hi,
                "replicate_pairs": len(tr),
                "confidence": confidence,
                "status": status,
                "method": "paired_replicate_student_t",
            }
        )
    return pd.DataFrame(rows).set_index("outcome")


def binomial_sample_size(
    probability: float, relative_half_width: float = 0.05, confidence: float = 0.95
) -> int:
    _validate_confidence(confidence)
    if (
        not 0 < probability < 1
        or not math.isfinite(relative_half_width)
        or relative_half_width <= 0
    ):
        raise ValueError(
            "Require 0 < probability < 1 and a finite positive relative half width"
        )
    return math.ceil(
        norm.ppf((1 + confidence) / 2) ** 2
        * (1 - probability)
        / (probability * relative_half_width**2)
    )


def paired_outcome_transitions(
    treatment: pd.DataFrame, baseline: pd.DataFrame
) -> pd.DataFrame:
    keys = ["replicate_id", "system_id"]
    for df in (treatment, baseline):
        if not set(keys) <= set(df.columns):
            raise ValueError("Paired transitions require replicate_id and system_id")
        if df[keys].isna().any().any() or df.duplicated(keys).any():
            raise ValueError("Paired system identifiers must be complete and unique")
        _validate_codes(df.stop_code)
    left = baseline.set_index(keys).stop_code
    right = treatment.set_index(keys).stop_code
    if len(left) != len(right) or not left.index.isin(right.index).all():
        raise ValueError(
            "Treatment and baseline must contain identical paired system identifiers"
        )
    counts = pd.crosstab(left.to_numpy(), right.reindex(left.index).to_numpy()).reindex(
        index=list(_OUTCOMES.values()),
        columns=list(_OUTCOMES.values()),
        fill_value=0,
    )
    counts.index = pd.Index(list(_OUTCOMES), name="baseline")
    counts.columns = pd.Index(list(_OUTCOMES), name="treatment")
    return counts.astype(int)


def project_radius(
    r: ArrayLike, *, rng: np.random.Generator | int | None = None
) -> np.ndarray:
    r_arr = np.asarray(r, dtype=np.float64)
    gen = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
    cos_i = gen.uniform(-1.0, 1.0, size=r_arr.shape)
    return r_arr * np.sqrt(1.0 - cos_i**2)


def radius_histogram(
    df: pd.DataFrame,
    *,
    column: str = "r_proj",
    bins: int = 100,
    min_counts: int = 1000,
) -> tuple[pd.Series, float, float]:
    empty = (pd.Series(dtype=float), 0.0, 0.0)
    data = df[column].abs()
    data = data[data > 0]
    if data.empty:
        logger.warning("[radius_histogram] no valid data for column %s", column)
        return empty
    binned = pd.cut(data, np.geomspace(data.min() * 0.99, data.max() * 1.01, bins))
    valid_bins = binned.value_counts().loc[lambda s: s > min_counts].index
    if valid_bins.empty:
        logger.warning("[radius_histogram] no bins exceed min_counts=%d", min_counts)
        return empty
    valid_mask = binned.isin(valid_bins)
    grouped = (
        df.loc[data.index[valid_mask]]
        .groupby(binned[valid_mask], observed=True)["stop_code"]
        .value_counts(normalize=True)
    )
    if grouped.empty:
        return empty
    lefts = [iv.left for iv in grouped.index.get_level_values(0)]
    return grouped, min(lefts), max(lefts)


def orbital_period_days(df: pd.DataFrame) -> pd.Series:
    """Keplerian orbital period [days] using final masses when available."""
    m1 = df["m1_final"] if "m1_final" in df.columns else df["m1"]
    m2 = df["m2_final"] if "m2_final" in df.columns else df["m2"]
    a = pd.to_numeric(df["a"], errors="coerce")
    m_tot = pd.to_numeric(m1, errors="coerce") + pd.to_numeric(m2, errors="coerce")
    valid = (a > 0.0) & (m_tot > 0.0)
    out = pd.Series(np.nan, index=df.index, dtype=np.float64, name="period_days")
    out.loc[valid] = DAYS_PER_YEAR * np.sqrt((a.loc[valid] ** 3) / m_tot.loc[valid])
    return out


def obliquity_summary(
    df: pd.DataFrame,
    *,
    include: Sequence[LabelOrEnum] = ("HJ", "WJ"),
    kraft_mass_msun: float = 1.3,
    misaligned_deg: float = 30.0,
) -> pd.DataFrame:
    """Summarize spin-orbit obliquities (deg) split across the Kraft break."""
    if "obliquity" not in df.columns:
        raise ValueError("DataFrame must contain an 'obliquity' column")
    sub = filter_outcomes(df, include=include) if include else df
    m1_col = "m1_final" if "m1_final" in sub.columns else "m1"
    psi_deg = np.degrees(pd.to_numeric(sub["obliquity"], errors="coerce"))
    m1_vals = pd.to_numeric(sub[m1_col], errors="coerce")
    slices = {
        "cool": psi_deg[m1_vals < kraft_mass_msun].dropna(),
        "hot": psi_deg[m1_vals >= kraft_mass_msun].dropna(),
        "all": psi_deg.dropna(),
    }
    rows = []
    for regime, vals in slices.items():
        n = len(vals)
        rows.append(
            {
                "regime": regime,
                "count": n,
                "mean_deg": float(vals.mean()) if n else np.nan,
                "median_deg": float(vals.median()) if n else np.nan,
                "std_deg": float(vals.std(ddof=1)) if n > 1 else np.nan,
                "misaligned_fraction": (
                    float((vals > misaligned_deg).mean()) if n else np.nan
                ),
                "retrograde_fraction": float((vals > 90.0).mean()) if n else np.nan,
            }
        )
    return pd.DataFrame(rows).set_index("regime")


def field_vs_cluster_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Compare outcome probabilities between cluster-retained and escaped field systems."""
    if "escaped" not in df.columns:
        raise ValueError("DataFrame must contain an 'escaped' column")
    total_all = len(df)
    groups = {
        "retained": df[df["escaped"] == 0],
        "escaped": df[df["escaped"] == 1],
        "all": df,
    }
    rows = []
    for label, sub in groups.items():
        n = len(sub)
        probs = (
            outcome_probabilities(sub) if n else {name: np.nan for name in _OUTCOMES}
        )
        esc_t = (
            pd.to_numeric(sub["escape_time"], errors="coerce").dropna()
            if "escape_time" in sub.columns
            else pd.Series(dtype=float)
        )
        rows.append(
            {
                "population": label,
                "count": n,
                "fraction": n / total_all if total_all else np.nan,
                "median_escape_time_myr": float(esc_t.median())
                if len(esc_t)
                else np.nan,
                **probs,
            }
        )
    return pd.DataFrame(rows).set_index("population")


def mass_loss_summary(
    df: pd.DataFrame,
    *,
    include: Sequence[LabelOrEnum] = ("HJ", "WJ"),
    neptune_mass_msun: float = 1.0e-4,
) -> pd.DataFrame:
    """Summarize XUV/RLOF planetary mass stripping for selected outcomes."""
    sub = filter_outcomes(df, include=include) if include else df
    m2_init = pd.to_numeric(sub["m2"], errors="coerce")
    m2_fin = (
        pd.to_numeric(sub["m2_final"], errors="coerce")
        if "m2_final" in sub.columns
        else m2_init
    )
    mj_per_msun = 1.0e3  # 1 M_J = 1e-3 M_sun in codebase units
    valid = (m2_init > 0.0) & np.isfinite(m2_fin)
    m2_i = m2_init[valid]
    m2_f = m2_fin[valid]
    n = len(m2_i)
    retained = m2_f / m2_i if n else pd.Series(dtype=float)
    row = {
        "count": n,
        "median_m2_init_mj": float(m2_i.median() * mj_per_msun) if n else np.nan,
        "median_m2_final_mj": float(m2_f.median() * mj_per_msun) if n else np.nan,
        "median_mass_retained_frac": float(retained.median()) if n else np.nan,
        "stripped_fraction": float((retained < 0.9).mean()) if n else np.nan,
        "hot_neptune_fraction": float((m2_f <= neptune_mass_msun).mean())
        if n
        else np.nan,
    }
    return pd.DataFrame([row], index=pd.Index(["selected"], name="subset"))
