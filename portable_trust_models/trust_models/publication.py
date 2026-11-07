"""Publication-style comparison plot and consolidated summaries."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde


MODEL_SOURCES = (
    ("Base — naïve", "base_naive", "individual_parameter_fits.csv", "alpha_hat", None),
    ("Base — hierarchical Bayesian", "base_hierarchical_bayesian", "agent_posteriors.csv", "alpha_posterior_mean", None),
    ("Forgetting — naïve", "forgetting_naive", "individual_parameter_fits.csv", "alpha_hat", "phi_hat"),
    ("Forgetting — hierarchical Bayesian", "forgetting_hierarchical_bayesian", "agent_posteriors.csv", "alpha_posterior_mean", "phi_posterior_mean"),
)


def _validated_values(path: Path, column: str) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"Required result file is missing: {path}")
    frame = pd.read_csv(path)
    if column not in frame.columns:
        raise ValueError(f"Required column {column!r} is missing from {path}")
    values = frame[column].to_numpy(dtype=float)
    if len(values) == 0 or not np.isfinite(values).all():
        raise ValueError(f"Column {column!r} in {path} is empty or non-finite")
    if ((values < 0.0) | (values > 1.0)).any():
        raise ValueError(f"Column {column!r} in {path} contains values outside [0, 1]")
    return values


def _density(values: np.ndarray, x: np.ndarray) -> np.ndarray:
    if len(values) < 2 or np.isclose(np.std(values), 0.0):
        return np.zeros_like(x)
    return gaussian_kde(values, bw_method="scott")(x)


def _summary_row(model: str, parameter: str, values: np.ndarray) -> dict[str, object]:
    return {
        "model": model,
        "parameter": parameter,
        "n_agents": len(values),
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "sd": float(np.std(values, ddof=1)),
        "q10": float(np.quantile(values, 0.10)),
        "q25": float(np.quantile(values, 0.25)),
        "q75": float(np.quantile(values, 0.75)),
        "q90": float(np.quantile(values, 0.90)),
    }


def create_human_publication_outputs(human_root: str | Path) -> tuple[Path, Path]:
    root = Path(human_root)
    comparison = root / "comparison"
    comparison.mkdir(parents=False, exist_ok=False)

    alpha_sets: list[tuple[str, np.ndarray]] = []
    phi_sets: list[tuple[str, np.ndarray]] = []
    summary_rows: list[dict[str, object]] = []
    expected_agents: int | None = None
    for label, directory, filename, alpha_column, phi_column in MODEL_SOURCES:
        result_path = root / directory / filename
        alpha = _validated_values(result_path, alpha_column)
        if expected_agents is None:
            expected_agents = len(alpha)
        elif len(alpha) != expected_agents:
            raise ValueError(f"Agent-count mismatch for {label}: expected {expected_agents}, found {len(alpha)}")
        alpha_sets.append((label, alpha))
        summary_rows.append(_summary_row(label, "alpha", alpha))
        if phi_column is not None:
            phi = _validated_values(result_path, phi_column)
            if len(phi) != expected_agents:
                raise ValueError(f"Agent-count mismatch for {label} phi: expected {expected_agents}, found {len(phi)}")
            phi_sets.append((label, phi))
            summary_rows.append(_summary_row(label, "phi", phi))

    summary_path = comparison / "human_model_parameter_summary.csv"
    pd.DataFrame(summary_rows).to_csv(summary_path, index=False)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "legend.fontsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 120,
        "savefig.dpi": 300,
    })
    colors = ("#0072B2", "#56B4E9", "#D55E00", "#E69F00")
    line_styles = ("-", "--", "-", "--")
    x = np.linspace(0.0, 1.0, 600)
    figure, axes = plt.subplots(1, 2, figsize=(12.0, 5.0), constrained_layout=False)

    for index, (label, values) in enumerate(alpha_sets):
        axes[0].plot(x, _density(values, x), color=colors[index], linestyle=line_styles[index], linewidth=2.2, label=f"{label} (mean={values.mean():.2f})")
    axes[0].set(xlim=(0, 1), xlabel=r"Trust learning rate $\alpha$", ylabel="Kernel density", title=r"A. Trust updating ($\alpha$)")
    axes[0].legend(frameon=False, loc="upper right")

    for index, (label, values) in enumerate(phi_sets):
        color = colors[index + 2]
        style = line_styles[index + 2]
        axes[1].plot(x, _density(values, x), color=color, linestyle=style, linewidth=2.2, label=f"{label} (mean={values.mean():.2f})")
    axes[1].set(xlim=(0, 1), xlabel=r"Forgetting rate $\phi$", ylabel="Kernel density", title=r"B. Memory decay ($\phi$)")
    axes[1].legend(frameon=False, loc="upper right")

    figure.suptitle("Human trust-learning parameters across model variants", fontsize=15, fontweight="semibold", y=0.98)
    figure.text(0.5, 0.015, "Naïve curves use individual maximum-likelihood estimates; hierarchical curves use individual posterior means.", ha="center", va="bottom", fontsize=9, color="#444444")
    figure.tight_layout(rect=(0, 0.055, 1, 0.94))
    figure_path = comparison / "human_trust_model_comparison.png"
    figure.savefig(figure_path, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return figure_path, summary_path
