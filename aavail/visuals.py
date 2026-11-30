"""Render reusable, aggregate-only charts for EDA and forecast evaluation."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter

from .data import AGGREGATE

INK = "#203449"
TEAL = "#087c72"
ORANGE = "#c57225"


def style_axis(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.22)
    ax.set_axisbelow(True)


def format_revenue(ax, axis="y"):
    getattr(ax, f"{axis}axis").set_major_formatter(StrMethodFormatter("{x:,.0f}"))


def eda_plots(dataset, directory: Path):
    directory.mkdir(parents=True, exist_ok=True)
    revenue = dataset.revenue[AGGREGATE]
    summary = dataset.country_summary

    fig, axes = plt.subplots(2, 1, figsize=(11, 7), layout="constrained",
                             gridspec_kw={"height_ratios": [2, 1]})
    axes[0].plot(revenue, label="Daily", color=INK, alpha=0.38, linewidth=0.9)
    axes[0].plot(revenue.rolling(30).mean(), label="Trailing 30-day mean", color=TEAL, linewidth=2)
    axes[0].set(title="All-country training revenue by calendar day", ylabel="Revenue (source units)")
    axes[0].legend(frameon=False)
    format_revenue(axes[0])

    weekday = revenue.groupby(revenue.index.dayofweek).mean().reindex(range(7))
    axes[1].bar(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], weekday, color=TEAL)
    axes[1].set(title="Mean daily revenue by weekday", ylabel="Revenue (source units)")
    format_revenue(axes[1])
    for ax in axes:
        style_axis(ax)
    fig.savefig(directory / "eda_daily_and_weekday.png", dpi=150)
    plt.close(fig)

    top = summary["revenue"].head(10)
    values = top.copy()
    values.loc["Other source labels"] = summary["revenue"].iloc[10:].sum()
    share = 100 * values / summary["revenue"].sum()
    fig, ax = plt.subplots(figsize=(10, 5.5), layout="constrained")
    bars = ax.barh(share.index, share.to_numpy(), color=[INK] + [TEAL] * (len(share) - 1))
    ax.invert_yaxis()
    ax.bar_label(bars, fmt="%.2f%%", padding=4)
    ax.set(xlabel="Share of training revenue (%)", title="Training revenue is concentrated in the United Kingdom",
           xlim=(0, 103))
    style_axis(ax)
    fig.savefig(directory / "eda_country_revenue.png", dpi=150)
    plt.close(fig)


def comparison_plot(frame, selected, baseline, output: Path, title: str, scores=None,
                    selected_label=None, baseline_label=None):
    fig, ax = plt.subplots(figsize=(11, 5), layout="constrained")
    ax.plot(frame.index, frame["actual"], label="Observed 30-day revenue", color=INK, linewidth=2)
    ax.plot(frame.index, frame[selected], label=f"Selected · {selected_label or selected}",
            color=TEAL, linewidth=2, marker="." if len(frame) < 7 else None)
    if selected != baseline:
        ax.plot(frame.index, frame[baseline], label=f"Baseline · {baseline_label or baseline}", color=ORANGE,
                linewidth=1.6, linestyle="--")
    if scores:
        selected_rmse = scores[selected]["all_rmse"]
        baseline_rmse = scores[baseline]["all_rmse"]
        title = f"{title}\nRMSE {selected_rmse:,.0f} selected  |  {baseline_rmse:,.0f} baseline"
    ax.set(title=title, ylabel="Revenue (source units)", xlabel="Forecast start date")
    format_revenue(ax)
    style_axis(ax)
    ax.legend(frameon=False)
    fig.savefig(output, dpi=150)
    plt.close(fig)
