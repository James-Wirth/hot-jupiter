from __future__ import annotations

import logging
from collections.abc import Iterable, Iterator, Sequence
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from hj.stats import (
    LabelOrEnum,
    _to_code,
    field_vs_cluster_summary,
    filter_outcomes,
    orbital_period_days,
    project_radius,
    radius_histogram,
)
from hj.types import StopCode

if TYPE_CHECKING:
    from matplotlib.axes import Axes

__all__ = [
    "STOPCODE_COLORS",
    "plot_phase_plane",
    "plot_stopping_cdf",
    "plot_sma_distribution",
    "plot_sma_scatter",
    "plot_projected_probability",
    "plot_obliquity_kraft_break",
    "plot_mass_period",
    "plot_field_vs_cluster_outcomes",
]

logger = logging.getLogger(__name__)

STOPCODE_COLORS: dict[StopCode, str] = {
    StopCode.NM: "#D3D3D3",
    StopCode.ION: "#1b2a49",
    StopCode.TD: "#769EAA",
    StopCode.HJ: "#D62728",
    StopCode.WJ: "#FF7F0E",
}

_ID_TO_LABEL: dict[int, str] = {sc.value: sc.name for sc in StopCode}
_HEX_BY_ID: dict[int, str] = {sc.value: STOPCODE_COLORS[sc] for sc in StopCode}


def _remove_legend(ax: Axes) -> None:
    if (legend := ax.get_legend()) is not None:
        legend.remove()


def _iter_outcome_slices(
    df: pd.DataFrame, outcomes: Iterable[LabelOrEnum]
) -> Iterator[tuple[int, str, str, pd.DataFrame]]:
    groups = dict(tuple(df.groupby("stop_code", sort=False)))
    empty = df.iloc[0:0]
    for lbl in outcomes:
        code = _to_code(lbl)
        yield code, _HEX_BY_ID[code], _ID_TO_LABEL[code], groups.get(code, empty)


def plot_phase_plane(
    df: pd.DataFrame,
    ax: Axes,
    *,
    exclude: Sequence[LabelOrEnum] = ("ION",),
    xrange: tuple[float, float] = (1e-2, 1e3),
    yrange: tuple[float, float] = (1, 1e5),
) -> None:
    import matplotlib.colors as mcolors

    sub = filter_outcomes(df, exclude=exclude)
    cmap = mcolors.ListedColormap([_HEX_BY_ID[i] for i in sorted(_HEX_BY_ID)])
    ax.scatter(
        sub["a"],
        1.0 / (1.0 - sub["e"]),
        c=sub["stop_code"],
        cmap=cmap,
        s=1,
        rasterized=True,
        edgecolors="none",
    )
    for sc in StopCode:
        ax.scatter([], [], color=STOPCODE_COLORS[sc], label=sc.name, s=10)
    ax.set(
        xscale="log",
        yscale="log",
        xlim=xrange,
        ylim=yrange,
        xlabel="$a$",
        ylabel="$1/(1-e)$",
    )


def plot_stopping_cdf(
    df: pd.DataFrame,
    ax: Axes,
    *,
    include: Sequence[LabelOrEnum] = ("ION", "TD", "HJ"),
    xrange: tuple[float, float] = (1e-3, 11.99),
    yrange: tuple[float, float] = (0.01, 1),
) -> None:
    import seaborn as sns

    sub = filter_outcomes(df, include=include).assign(
        stopping_time_Gyr=lambda d: d["stop_time"] / 1e3,
        stopping_label=lambda d: d["stop_code"].map(_ID_TO_LABEL),
    )
    bins = np.logspace(np.log10(xrange[0]), np.log10(xrange[1]), 1000)
    sns.histplot(
        data=sub,
        x="stopping_time_Gyr",
        hue="stopping_label",
        ax=ax,
        hue_order=["HJ", "TD", "ION"],
        palette={sc.name: STOPCODE_COLORS[sc] for sc in StopCode},
        element="step",
        fill=False,
        common_norm=False,
        stat="density",
        cumulative=True,
        bins=bins,
    )
    ax.set(
        xscale="log",
        yscale="linear",
        xlim=xrange,
        ylim=yrange,
        xlabel=r"$T_{\mathrm{stop}}$ / Gyr",
        ylabel="CDF",
    )
    _remove_legend(ax)


def plot_sma_distribution(
    df: pd.DataFrame,
    ax: Axes,
    *,
    conditions: Sequence[LabelOrEnum] = ("NM", "TD", "HJ", "WJ"),
    cumulative: bool = True,
    drop_frac: float = 0.0,
) -> None:
    import seaborn as sns

    sub = filter_outcomes(df, include=conditions, sample_frac={"NM": 1.0 - drop_frac})
    bins = np.logspace(-2, 3, 200)
    for _, hex_color, _, grp in _iter_outcome_slices(sub, conditions):
        sns.histplot(
            data=grp,
            y="a",
            ax=ax,
            color=hex_color,
            cumulative=cumulative,
            stat="density",
            element="step",
            bins=bins,
            fill=False,
            rasterized=True,
        )
    ax.set(yscale="log", ylim=(0.01, 100), xlabel="CDF")
    ax.tick_params(left=False)
    ax.set_xticks([0.0, 0.5, 1.0])
    ax.margins(x=0)
    ax.set_yticks([])


def plot_sma_scatter(
    df: pd.DataFrame,
    ax: Axes,
    *,
    conditions: Sequence[LabelOrEnum] = ("NM", "TD", "HJ", "WJ"),
    drop_frac: float = 0.95,
    xrange: tuple[float, float] = (0.5, 15),
    yrange: tuple[float, float] = (0.01, 100),
) -> None:
    sub = filter_outcomes(df, include=conditions, sample_frac={"NM": 1.0 - drop_frac})
    for z, (_, hex_color, name, grp) in enumerate(
        _iter_outcome_slices(sub, conditions)
    ):
        ax.scatter(
            grp["r"],
            grp["a"],
            s=3,
            linewidth=0,
            color=hex_color,
            label=name,
            zorder=z,
            rasterized=True,
        )
    ax.set(
        xscale="log",
        yscale="log",
        xlim=xrange,
        ylim=yrange,
        xlabel="$r$ / pc",
        ylabel="$a$ / au",
    )
    _remove_legend(ax)


def plot_projected_probability(
    df: pd.DataFrame,
    ax: Axes,
    *,
    linestyle: str = "solid",
    xrange: tuple[float, float] = (1e-1, 1e1),
    yrange: tuple[float, float] = (1e-4, 1),
    bins: int = 100,
    min_counts: int = 1000,
    rng: np.random.Generator | int | None = None,
) -> None:
    projected = df.assign(r_proj=project_radius(df["r"], rng=rng))
    hist, _, _ = radius_histogram(
        projected, column="r_proj", bins=bins, min_counts=min_counts
    )
    if hist.empty:
        logger.warning("[plot_projected_probability] empty histogram, skipping.")
        return
    frame = hist.rename("proportion").reset_index()
    frame["bin_left"] = frame[hist.index.names[0]].apply(lambda iv: iv.left)
    for code, grp in frame.groupby("stop_code"):
        ax.step(
            grp["bin_left"],
            grp["proportion"],
            label=_ID_TO_LABEL.get(code, str(code)),
            linestyle=linestyle,
            color=_HEX_BY_ID.get(code, "#000000"),
        )
    ax.set(
        xscale="log",
        yscale="log",
        xlim=xrange,
        ylim=yrange,
        xlabel="Projected $r_{\\bot}$ / pc",
        ylabel="Probability",
    )


def plot_obliquity_kraft_break(
    df: pd.DataFrame,
    ax: Axes,
    *,
    include: Sequence[LabelOrEnum] = ("HJ", "WJ"),
    kraft_mass_msun: float = 1.3,
    bins: int = 18,
) -> None:
    """Plot spin-orbit obliquity distributions split across the Kraft break."""
    sub = filter_outcomes(df, include=include) if include else df
    m1_col = "m1_final" if "m1_final" in sub.columns else "m1"
    psi_deg = np.degrees(pd.to_numeric(sub["obliquity"], errors="coerce"))
    m1_vals = pd.to_numeric(sub[m1_col], errors="coerce")
    edges = np.linspace(0.0, 180.0, bins + 1)

    cool = psi_deg[m1_vals < kraft_mass_msun].dropna()
    hot = psi_deg[m1_vals >= kraft_mass_msun].dropna()
    if len(cool):
        ax.hist(
            cool,
            bins=edges,
            density=True,
            histtype="step",
            linewidth=1.8,
            color="#1f77b4",
            label=rf"Cool ($M_* < {kraft_mass_msun:.1f}\,M_\odot$)",
        )
    if len(hot):
        ax.hist(
            hot,
            bins=edges,
            density=True,
            histtype="step",
            linewidth=1.8,
            color="#d62728",
            label=rf"Hot ($M_* \geq {kraft_mass_msun:.1f}\,M_\odot$)",
        )
    ax.axvline(90.0, color="#666666", linestyle="--", linewidth=1.0)
    ax.set(
        xlim=(0.0, 180.0),
        xlabel=r"Spin–orbit obliquity $\psi$ / deg",
        ylabel="Density",
    )
    if len(cool) or len(hot):
        ax.legend(frameon=False)


def plot_mass_period(
    df: pd.DataFrame,
    ax: Axes,
    *,
    include: Sequence[LabelOrEnum] = ("HJ", "WJ", "NM"),
    xrange: tuple[float, float] = (0.5, 200.0),
    yrange: tuple[float, float] = (1e-2, 15.0),
) -> None:
    """Plot final planet mass (M_J) vs orbital period (days) with mass-loss tracks."""
    sub = filter_outcomes(df, include=include) if include else df
    if sub.empty:
        return
    periods = orbital_period_days(sub)
    m2_i = pd.to_numeric(sub["m2"], errors="coerce") * 1.0e3
    m2_f = (
        pd.to_numeric(sub["m2_final"], errors="coerce") * 1.0e3
        if "m2_final" in sub.columns
        else m2_i
    )
    plot_df = sub.assign(_period=periods, _m2_i=m2_i, _m2_f=m2_f).dropna(
        subset=["_period", "_m2_f"]
    )
    stripped = plot_df[plot_df["_m2_f"] < 0.95 * plot_df["_m2_i"]]
    if not stripped.empty:
        ax.vlines(
            stripped["_period"],
            stripped["_m2_f"],
            stripped["_m2_i"],
            colors="#888888",
            alpha=0.35,
            linewidth=0.8,
            zorder=1,
        )
    for z, (_, hex_color, name, grp) in enumerate(
        _iter_outcome_slices(plot_df, include), start=2
    ):
        if grp.empty:
            continue
        ax.scatter(
            grp["_period"],
            grp["_m2_f"],
            s=10,
            color=hex_color,
            label=name,
            zorder=z,
            edgecolors="none",
            rasterized=True,
        )
    ax.set(
        xscale="log",
        yscale="log",
        xlim=xrange,
        ylim=yrange,
        xlabel=r"Orbital period $P$ / days",
        ylabel=r"Final planet mass $m_p / M_J$",
    )
    ax.legend(frameon=False)


def plot_field_vs_cluster_outcomes(
    df: pd.DataFrame,
    ax: Axes,
    *,
    outcomes: Sequence[LabelOrEnum] = ("HJ", "WJ", "TD", "ION"),
) -> None:
    """Grouped bar chart of outcome probabilities for retained vs escaped field systems."""
    summary = field_vs_cluster_summary(df)
    labels = [_ID_TO_LABEL[_to_code(o)] for o in outcomes]
    x = np.arange(len(labels), dtype=np.float64)
    width = 0.36
    ret_vals = [float(summary.loc["retained", lbl]) for lbl in labels]
    esc_vals = [float(summary.loc["escaped", lbl]) for lbl in labels]
    ax.bar(
        x - 0.5 * width,
        np.nan_to_num(ret_vals),
        width=width,
        color="#1f77b4",
        label="Cluster-retained",
    )
    ax.bar(
        x + 0.5 * width,
        np.nan_to_num(esc_vals),
        width=width,
        color="#ff7f0e",
        label="Escaped (field)",
    )
    ax.set(
        xticks=x,
        xticklabels=labels,
        ylabel="Outcome probability",
    )
    ax.legend(frameon=False)
