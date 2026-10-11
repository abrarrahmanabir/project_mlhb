#!/usr/bin/env python3
# Run from C:\Users\abrar\Desktop\project_mlhb: $env:PYTHONHASHSEED='42'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'; python fit_human_alpha_distribution.py --data westhoff_trust_game_trial_level.csv --outdir results --seed 42
"""
Fit one trust-learning model per human participant.

Model
-----
For each group g:
    p[g] <- p[g] + alpha * (y - p[g])

Expected advantage:
    Delta = 2*p[g] - 1

Choice model:
    P(Trust) = sigmoid(beta * Delta + bias)

Parameters alpha, beta, and bias are estimated separately for each participant
by maximum likelihood.

Usage
-----
python fit_human_alpha_distribution.py --data westhoff_trust_game_trial_level.csv --outdir results --seed 42

"""

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize


def prepare_participant(dfi):
    dfi = dfi.sort_values(["environment_id", "environment_encounter"])
    group = (dfi["environment_id"].to_numpy() == "G2").astype(int)
    choice = dfi["trust_choice"].to_numpy(dtype=float)
    outcome = dfi["partner_cooperated"].to_numpy(dtype=float)
    return group, choice, outcome


def negative_log_likelihood(params, arrays, p0=0.5):
    alpha, beta, bias = params
    group, choice, outcome = arrays

    p = np.array([p0, p0], dtype=float)
    nll = 0.0

    for t in range(len(choice)):
        g = group[t]
        delta = 2.0 * p[g] - 1.0
        eta = beta * delta + bias

        # Stable Bernoulli negative log-likelihood
        nll += np.logaddexp(0.0, eta) - choice[t] * eta

        # Update only the group observed on this trial
        p[g] = p[g] + alpha * (outcome[t] - p[g])

    return float(nll)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--outdir", default="human_alpha_results")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.data)

    data_path = Path(args.data).resolve()
    dataset_sha256 = hashlib.sha256(data_path.read_bytes()).hexdigest()

    participant_data = {
        pid: prepare_participant(dfi)
        for pid, dfi in df.groupby("participant_id")
    }

    starts = [
        (0.15, 1.0, 0.0),
        (0.40, 2.0, 0.0),
        (0.75, 2.0, 0.0),
        (0.40, 5.0, 0.0),
        (0.40, 1.0, -1.0),
        (0.40, 1.0, 1.0),
    ]

    bounds = [
        (1e-4, 0.9999),
        (1e-3, 20.0),
        (-10.0, 10.0),
    ]

    rows = []

    for pid, arrays in participant_data.items():
        best = None

        for start in starts:
            result = minimize(
                negative_log_likelihood,
                start,
                args=(arrays,),
                method="L-BFGS-B",
                bounds=bounds,
                options={"maxiter": 300, "ftol": 1e-10},
            )

            if best is None or result.fun < best.fun:
                best = result

        if not best.success:
            best = minimize(
                negative_log_likelihood,
                best.x,
                args=(arrays,),
                method="Powell",
                bounds=bounds,
                options={"maxiter": 1000, "xtol": 1e-8, "ftol": 1e-10},
            )

        rows.append({
            "participant_id": pid,
            "alpha_hat": best.x[0],
            "beta_hat": best.x[1],
            "bias_hat": best.x[2],
            "negative_log_likelihood": best.fun,
            "optimizer_success": bool(best.success),
        })

    fits = pd.DataFrame(rows).sort_values("participant_id").reset_index(drop=True)

    fits["alpha_near_lower_bound"] = fits["alpha_hat"] <= 1.1e-4
    fits["alpha_near_upper_bound"] = fits["alpha_hat"] >= 0.99989
    fits["beta_near_upper_bound"] = fits["beta_hat"] >= 19.999

    fits.to_csv(outdir / "human_individual_parameter_fits.csv", index=False)

    metadata = {
        "resolved_configuration": vars(args),
        "dataset": str(data_path),
        "dataset_sha256": dataset_sha256,
        "split_indices": None,
        "split_overlap_check": "not applicable: the analysis does not split the dataset",
        "software_versions": {
            "python": sys.version,
            **{
                package: importlib.metadata.version(package)
                for package in ("numpy", "pandas", "matplotlib", "scipy")
            },
        },
        "hardware": {
            "machine": platform.machine(),
            "processor": platform.processor(),
            "platform": platform.platform(),
        },
        "environment": {
            key: os.environ.get(key)
            for key in (
                "PYTHONHASHSEED",
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
            )
        },
        "determinism": "CPU-only deterministic optimization with fixed starts and one thread",
    }
    with open(outdir / "run_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, sort_keys=True)

    summary = {
        "n_participants": len(fits),
        "alpha_mean": fits["alpha_hat"].mean(),
        "alpha_median": fits["alpha_hat"].median(),
        "alpha_std": fits["alpha_hat"].std(),
        "alpha_q10": fits["alpha_hat"].quantile(0.10),
        "alpha_q25": fits["alpha_hat"].quantile(0.25),
        "alpha_q75": fits["alpha_hat"].quantile(0.75),
        "alpha_q90": fits["alpha_hat"].quantile(0.90),
        "alpha_near_lower_bound_n": int(fits["alpha_near_lower_bound"].sum()),
        "alpha_near_upper_bound_n": int(fits["alpha_near_upper_bound"].sum()),
        "beta_near_upper_bound_n": int(fits["beta_near_upper_bound"].sum()),
    }

    with open(outdir / "human_alpha_summary.txt", "w", encoding="utf-8") as f:
        for key, value in summary.items():
            f.write(f"{key}: {value}\n")

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    ax.hist(fits["alpha_hat"], bins=20, range=(0, 1), edgecolor="black")
    ax.axvline(
        fits["alpha_hat"].mean(),
        label=f"Mean = {fits['alpha_hat'].mean():.3f}",
    )
    ax.axvline(
        fits["alpha_hat"].median(),
        label=f"Median = {fits['alpha_hat'].median():.3f}",
    )
    ax.set_xlabel(r"Estimated trust learning rate $\hat{\alpha}$")
    ax.set_ylabel("Number of participants")
    ax.set_title("Human distribution of fitted trust learning rates")
    ax.set_xlim(0, 1)
    ax.legend()
    fig.tight_layout()
    fig.savefig(outdir / "human_alpha_distribution.png", dpi=200, bbox_inches="tight")

    print(pd.Series(summary))
    print(f"\nSaved results to: {outdir.resolve()}")


if __name__ == "__main__":
    main()
