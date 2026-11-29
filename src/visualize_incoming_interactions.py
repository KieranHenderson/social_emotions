"""Visualize incoming connections and test for rich-get-richer behavior."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {"round", "agent", "incoming_interactions"}


def load_metrics(filename: Path) -> pd.DataFrame:
    """Load and validate cumulative per-agent network metrics."""
    metrics = pd.read_csv(filename)
    missing = REQUIRED_COLUMNS - set(metrics.columns)
    if missing:
        missing_columns = ", ".join(sorted(missing))
        raise ValueError(f"{filename} is missing required columns: {missing_columns}")

    metrics = metrics.sort_values(["agent", "round"]).copy()
    metrics["round"] = pd.to_numeric(metrics["round"], errors="raise")
    metrics["incoming_interactions"] = pd.to_numeric(
        metrics["incoming_interactions"],
        errors="raise",
    )
    metrics["new_incoming_interactions"] = (
        metrics.groupby("agent")["incoming_interactions"].diff()
    )
    metrics["prior_incoming_interactions"] = metrics.groupby("agent")[
        "incoming_interactions"
    ].shift()
    return metrics


def spearman_correlation(x: pd.Series, y: pd.Series) -> float:
    """Calculate Spearman correlation without adding a scipy dependency."""
    return float(np.corrcoef(x.rank().to_numpy(), y.rank().to_numpy())[0, 1])


def plot_incoming_evolution(
    metrics: pd.DataFrame,
    output: Path,
    label_top_n: int,
) -> None:
    """Plot each agent's cumulative incoming-interaction trajectory."""
    totals = (
        metrics.groupby("agent")["incoming_interactions"]
        .max()
        .sort_values(ascending=False)
    )
    labelled_agents = set(totals.head(max(0, label_top_n)).index)

    fig, ax = plt.subplots(figsize=(14, 8))
    for agent, subset in metrics.groupby("agent", sort=False):
        highlighted = agent in labelled_agents
        ax.plot(
            subset["round"],
            subset["incoming_interactions"],
            color="tab:blue" if highlighted else "0.65",
            alpha=0.9 if highlighted else 0.25,
            linewidth=1.8 if highlighted else 0.7,
        )
        if highlighted:
            final = subset.iloc[-1]
            ax.annotate(
                agent,
                (final["round"], final["incoming_interactions"]),
                xytext=(5, 0),
                textcoords="offset points",
                fontsize=8,
            )

    ax.set_xlabel("Round")
    ax.set_ylabel("Cumulative incoming interactions")
    ax.set_title("Incoming connections over time")
    ax.set_xticks(sorted(metrics["round"].unique()))
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_rich_get_richer(
    metrics: pd.DataFrame,
    output: Path,
) -> dict[str, float | int]:
    """Plot prior popularity against the next round's incoming growth."""
    observations = metrics.dropna(
        subset=["prior_incoming_interactions", "new_incoming_interactions"]
    ).copy()
    if len(observations) < 2:
        raise ValueError("At least two round-to-round observations are required")

    x = observations["prior_incoming_interactions"]
    y = observations["new_incoming_interactions"]
    pearson = float(x.corr(y))
    spearman = spearman_correlation(x, y)
    slope, intercept = np.polyfit(x, y, 1)

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.scatter(x, y, alpha=0.35, s=28, color="tab:purple", edgecolors="none")
    x_line = np.linspace(float(x.min()), float(x.max()), 100)
    ax.plot(
        x_line,
        intercept + slope * x_line,
        color="black",
        linewidth=2,
        label=f"Linear trend (slope={slope:.3f})",
    )
    ax.set_xlabel("Incoming interactions before next round")
    ax.set_ylabel("New incoming interactions in next round")
    ax.set_title("Rich-get-richer diagnostic")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.text(
        0.02,
        0.98,
        f"Pearson r = {pearson:.3f}\nSpearman rho = {spearman:.3f}\n"
        f"Observations = {len(observations)}",
        transform=ax.transAxes,
        va="top",
        bbox={"facecolor": "white", "alpha": 0.85},
    )
    fig.tight_layout()
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return {
        "observations": len(observations),
        "pearson_r": pearson,
        "spearman_rho": spearman,
        "linear_slope": float(slope),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot incoming interactions and test rich-get-richer behavior."
    )
    parser.add_argument(
        "input",
        type=Path,
        nargs="?",
        default=Path("network_agent_metrics.csv"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("network_visualizations"),
    )
    parser.add_argument("--label-top-n", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics = load_metrics(args.input)

    evolution_output = args.output_dir / "incoming_interactions_over_time.png"
    rich_get_richer_output = args.output_dir / "rich_get_richer_diagnostic.png"
    plot_incoming_evolution(metrics, evolution_output, args.label_top_n)
    result = plot_rich_get_richer(metrics, rich_get_richer_output)

    print(f"Saved {evolution_output}")
    print(f"Saved {rich_get_richer_output}")
    print(
        "Rich-get-richer diagnostic: "
        f"Pearson r={result['pearson_r']:.3f}, "
        f"Spearman rho={result['spearman_rho']:.3f}, "
        f"slope={result['linear_slope']:.3f}"
    )


if __name__ == "__main__":
    main()
