"""Publication figures for participant parameter relationships."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde, linregress, pearsonr, spearmanr, t

from .common import prepare_output_directory, seed_everything, sha256_file, write_run_metadata


def _correlations(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    pearson = pearsonr(x, y)
    spearman = spearmanr(x, y)
    return {
        "pearson_r": float(pearson.statistic),
        "pearson_p": float(pearson.pvalue),
        "spearman_rho": float(spearman.statistic),
        "spearman_p": float(spearman.pvalue),
    }


def _kde(values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    if len(values) < 2 or np.isclose(np.std(values), 0.0):
        return np.zeros_like(grid)
    return gaussian_kde(values, bw_method="scott")(grid)


def _style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 120,
        "savefig.dpi": 300,
    })


def _alpha_phi_figure(frame: pd.DataFrame, output: Path) -> dict[str, float]:
    alpha = frame["alpha_posterior_mean"].to_numpy(float)
    phi = frame["phi_posterior_mean"].to_numpy(float)
    statistics = _correlations(alpha, phi)
    x_max = max(0.10, float(alpha.max()) * 1.08)
    y_max = max(0.10, float(phi.max()) * 1.08)
    x_grid = np.linspace(0.0, x_max, 500)
    y_grid = np.linspace(0.0, y_max, 500)

    figure = plt.figure(figsize=(8.2, 7.2))
    grid = figure.add_gridspec(4, 4, hspace=0.05, wspace=0.05)
    top = figure.add_subplot(grid[0, :3])
    main = figure.add_subplot(grid[1:, :3], sharex=top)
    right = figure.add_subplot(grid[1:, 3], sharey=main)

    x_density = _kde(alpha, x_grid)
    y_density = _kde(phi, y_grid)
    top.fill_between(x_grid, x_density, color="#0072B2", alpha=0.30)
    top.plot(x_grid, x_density, color="#0072B2", linewidth=2.0)
    right.fill_betweenx(y_grid, y_density, color="#D55E00", alpha=0.30)
    right.plot(y_density, y_grid, color="#D55E00", linewidth=2.0)
    main.scatter(alpha, phi, s=26, alpha=0.58, color="#6A3D9A", edgecolors="white", linewidths=0.35)
    regression = linregress(alpha, phi)
    main.plot(x_grid, regression.intercept + regression.slope * x_grid, color="#333333", linewidth=1.8, linestyle="--", label="Linear trend")
    annotation = f"Pearson r = {statistics['pearson_r']:.2f} (p = {statistics['pearson_p']:.3g})\nSpearman ρ = {statistics['spearman_rho']:.2f} (p = {statistics['spearman_p']:.3g})\nn = {len(frame)} participants"
    main.text(0.97, 0.97, annotation, transform=main.transAxes, ha="right", va="top", bbox={"boxstyle": "round,pad=0.4", "facecolor": "white", "edgecolor": "#BBBBBB", "alpha": 0.92})
    main.set(xlim=(0, x_max), ylim=(0, y_max), xlabel=r"Participant posterior mean learning rate $\alpha$", ylabel=r"Participant posterior mean forgetting rate $\phi$")
    main.legend(frameon=False, loc="lower right")
    top.set_ylabel("Density")
    right.set_xlabel("Density")
    top.tick_params(labelbottom=False)
    right.tick_params(labelleft=False)
    top.set_title(r"Human learning and forgetting: participant-level $\alpha$–$\phi$ relationship", fontweight="semibold", pad=12)
    figure.savefig(output, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return statistics


def _age_alpha_figure(frame: pd.DataFrame, output: Path) -> dict[str, float]:
    age = frame["age_years"].to_numpy(float)
    alpha = frame["alpha_posterior_mean"].to_numpy(float)
    statistics = _correlations(age, alpha)
    regression = linregress(age, alpha)
    x_grid = np.linspace(age.min(), age.max(), 400)
    fitted = regression.intercept + regression.slope * x_grid
    residuals = alpha - (regression.intercept + regression.slope * age)
    residual_sd = np.sqrt(np.sum(residuals**2) / (len(age) - 2))
    sxx = np.sum((age - age.mean()) ** 2)
    mean_se = residual_sd * np.sqrt(1.0 / len(age) + (x_grid - age.mean()) ** 2 / sxx)
    critical = t.ppf(0.975, df=len(age) - 2)

    figure, axis = plt.subplots(figsize=(8.3, 5.8))
    axis.scatter(age, alpha, s=27, alpha=0.58, color="#0072B2", edgecolors="white", linewidths=0.35, label="Participants")
    axis.plot(x_grid, fitted, color="#D55E00", linewidth=2.2, label="Linear age trend")
    axis.fill_between(x_grid, fitted - critical * mean_se, fitted + critical * mean_se, color="#D55E00", alpha=0.18, label="95% confidence band")
    annotation = f"Pearson r = {statistics['pearson_r']:.2f} (p = {statistics['pearson_p']:.3g})\nSpearman ρ = {statistics['spearman_rho']:.2f} (p = {statistics['spearman_p']:.3g})\nn = {len(frame)} participants"
    axis.text(0.98, 0.97, annotation, transform=axis.transAxes, ha="right", va="top", bbox={"boxstyle": "round,pad=0.4", "facecolor": "white", "edgecolor": "#BBBBBB", "alpha": 0.92})
    axis.set(xlabel="Age (years)", ylabel=r"Participant posterior mean learning rate $\alpha$", title=r"Human trust learning rate $\alpha$ across age")
    axis.legend(frameon=False, loc="upper left")
    figure.tight_layout()
    figure.savefig(output, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return statistics


def create_relationship_outputs(args) -> None:
    seed_everything(args.seed)
    results_root = Path(args.results_root)
    base_path = results_root / "base_hierarchical_bayesian" / "agent_posteriors.csv"
    forgetting_path = results_root / "forgetting_hierarchical_bayesian" / "agent_posteriors.csv"
    for path in (base_path, forgetting_path):
        if not path.exists():
            raise FileNotFoundError(f"Required fitted result is missing: {path}")
    if args.overwrite:
        outdir = Path(args.outdir)
        outdir.mkdir(parents=True, exist_ok=True)
    else:
        outdir = prepare_output_directory(args.outdir)
    human = pd.read_csv(args.data, usecols=["participant_id", "age_years"]).drop_duplicates()
    if human["participant_id"].duplicated().any():
        raise ValueError("A participant has multiple age values")
    human["agent_id"] = human["participant_id"].astype(str)
    base = pd.read_csv(base_path, dtype={"agent_id": str})[["agent_id", "alpha_posterior_mean"]]
    forgetting = pd.read_csv(forgetting_path, dtype={"agent_id": str})[["agent_id", "alpha_posterior_mean", "phi_posterior_mean"]]
    if base["agent_id"].duplicated().any() or forgetting["agent_id"].duplicated().any():
        raise ValueError("Posterior files contain duplicate participant IDs")
    age_alpha = base.merge(human[["agent_id", "age_years"]], on="agent_id", how="inner", validate="one_to_one")
    if len(age_alpha) != len(base):
        raise ValueError("Could not match every fitted participant to one age")

    _style()
    alpha_phi_stats = _alpha_phi_figure(forgetting, outdir / "human_alpha_phi_relationship.png")
    age_alpha_stats = _age_alpha_figure(age_alpha, outdir / "human_alpha_age_relationship.png")
    rows = [
        {"relationship": "forgetting_hierarchical_alpha_vs_phi", "n_participants": len(forgetting), **alpha_phi_stats},
        {"relationship": "base_hierarchical_age_vs_alpha", "n_participants": len(age_alpha), **age_alpha_stats},
    ]
    pd.DataFrame(rows).to_csv(outdir / "human_relationship_statistics.csv", index=False)
    summary = {row["relationship"]: {key: value for key, value in row.items() if key != "relationship"} for row in rows}
    (outdir / "human_relationship_statistics.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    write_run_metadata(
        outdir / "run_metadata.json",
        configuration=vars(args),
        data_path=args.data,
        source_columns={"participant_id": "participant_id", "age": "age_years"},
        seed=args.seed,
        extra={"input_result_sha256": {str(base_path): sha256_file(base_path), str(forgetting_path): sha256_file(forgetting_path)}},
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    print(f"Saved relationship outputs to: {outdir.resolve()}")
