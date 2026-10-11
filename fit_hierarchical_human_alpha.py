#!/usr/bin/env python3
# Run from C:\Users\abrar\Desktop\project_mlhb: $env:PYTHONHASHSEED='42'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'; python fit_hierarchical_human_alpha.py --data westhoff_trust_game_trial_level.csv --outdir hierarchical_alpha_results --quadrature 200 --seed 42
"""
Hierarchical empirical-Bayes model for the Westhoff Trust Game.

Model
-----
For participant i:
    alpha_i ~ Beta(a, b)

Belief update:
    p[g] <- p[g] + alpha_i * (outcome - p[g])

Choice model:
    P(Trust) = sigmoid(beta * (2*p[g] - 1) + bias)

The participant-specific alpha_i values are integrated out when estimating
the population hyperparameters (a,b). This produces an estimate of

    P_H(alpha) = Beta(a,b)

and a posterior distribution for alpha_i for every participant.

beta and bias are treated as shared nuisance choice parameters. They are first
estimated from the pooled human data to reduce instability from fitting
alpha, beta, and bias independently with only 30 trials per participant.

Usage
-----
python fit_hierarchical_human_alpha.py --data westhoff_trust_game_trial_level.csv --outdir hierarchical_alpha_results --quadrature 200 --seed 42
"""

from pathlib import Path
import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.optimize import minimize
from scipy.special import expit, gammaln, logsumexp
from scipy.stats import beta as beta_dist
from numpy.polynomial.legendre import leggauss


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--outdir", default="hierarchical_alpha_results")
    parser.add_argument("--quadrature", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    out_dir = Path(args.outdir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.data)

    data_path = Path(args.data).resolve()
    dataset_sha256 = hashlib.sha256(data_path.read_bytes()).hexdigest()

    participant_ids = np.sort(df["participant_id"].unique())
    n = len(participant_ids)
    pid_to_idx = {pid: i for i, pid in enumerate(participant_ids)}

    choices = np.zeros((n, 2, 15), dtype=np.int8)
    outcomes = np.zeros((2, 15), dtype=np.float64)

    for g_idx, g in enumerate(["G1", "G2"]):
        dfg = df[df["environment_id"] == g].copy()

        outcomes[g_idx] = (
            dfg.groupby("environment_encounter")["partner_cooperated"]
            .first()
            .sort_index()
            .to_numpy(dtype=float)
        )

        for row in dfg.itertuples(index=False):
            i = pid_to_idx[row.participant_id]
            k = int(row.environment_encounter) - 1
            choices[i, g_idx, k] = int(row.trust_choice)

    # -------------------------------------------------------------
    # Stage 1: pooled nuisance choice parameters
    # -------------------------------------------------------------
    def pooled_nll(theta):
        alpha = expit(theta[0])
        beta = np.exp(theta[1])
        bias = theta[2]

        nll = 0.0

        for g in range(2):
            p = 0.5

            for k in range(15):
                delta = 2.0 * p - 1.0
                eta = beta * delta + bias
                y = choices[:, g, k]

                nll += np.sum(np.logaddexp(0.0, eta) - y * eta)

                p = p + alpha * (outcomes[g, k] - p)

        return float(nll)

    starts = [
        [-2.0, np.log(2.0), -0.5],
        [-1.0, np.log(1.0), 0.0],
        [-3.0, np.log(5.0), -0.5],
    ]

    best = None

    for start in starts:
        res = minimize(
            pooled_nll,
            start,
            method="L-BFGS-B",
            bounds=[
                (-10.0, 10.0),
                (np.log(0.05), np.log(20.0)),
                (-5.0, 5.0),
            ],
            options={"maxiter": 1000, "ftol": 1e-12},
        )

        if best is None or res.fun < best.fun:
            best = res

    pooled_alpha = expit(best.x[0])
    shared_beta = np.exp(best.x[1])
    shared_bias = best.x[2]

    # -------------------------------------------------------------
    # Stage 2: hierarchical population alpha distribution
    # -------------------------------------------------------------
    x_nodes, x_weights = leggauss(args.quadrature)
    alpha_nodes = (x_nodes + 1.0) / 2.0
    log_quad_weights = np.log(x_weights / 2.0)

    belief = np.zeros((args.quadrature, 2, 15), dtype=float)

    for q, alpha in enumerate(alpha_nodes):
        for g in range(2):
            p = 0.5

            for k in range(15):
                belief[q, g, k] = p
                p = p + alpha * (outcomes[g, k] - p)

    delta = 2.0 * belief - 1.0
    eta = shared_beta * delta + shared_bias

    log_p_trust = -np.logaddexp(0.0, -eta)
    log_p_safe = -np.logaddexp(0.0, eta)

    loglik = (
        choices[:, None, :, :] * log_p_trust[None, :, :, :]
        + (1 - choices[:, None, :, :]) * log_p_safe[None, :, :, :]
    ).sum(axis=(2, 3))

    def beta_logpdf(a, b):
        log_beta_fn = gammaln(a) + gammaln(b) - gammaln(a + b)
        return (
            (a - 1.0) * np.log(alpha_nodes)
            + (b - 1.0) * np.log1p(-alpha_nodes)
            - log_beta_fn
        )

    def hierarchical_nll(log_ab):
        a, b = np.exp(log_ab)
        log_prior = beta_logpdf(a, b)

        log_marginal = logsumexp(
            loglik
            + log_prior[None, :]
            + log_quad_weights[None, :],
            axis=1,
        )

        return float(-np.sum(log_marginal))

    starts = [
        [np.log(2.0), np.log(5.0)],
        [np.log(1.0), np.log(4.0)],
        [np.log(0.5), np.log(3.0)],
        [np.log(1.0), np.log(8.0)],
    ]

    best = None

    for start in starts:
        res = minimize(
            hierarchical_nll,
            start,
            method="L-BFGS-B",
            bounds=[
                (np.log(0.15), np.log(30.0)),
                (np.log(0.15), np.log(30.0)),
            ],
            options={"maxiter": 1000, "ftol": 1e-12},
        )

        if best is None or res.fun < best.fun:
            best = res

    a_hat, b_hat = np.exp(best.x)

    # -------------------------------------------------------------
    # Participant posterior alpha_i
    # -------------------------------------------------------------
    log_prior = beta_logpdf(a_hat, b_hat)

    log_post = (
        loglik
        + log_prior[None, :]
        + log_quad_weights[None, :]
    )

    log_post -= logsumexp(log_post, axis=1, keepdims=True)
    weights = np.exp(log_post)

    posterior_mean = (weights * alpha_nodes[None, :]).sum(axis=1)
    posterior_cdf = np.cumsum(weights, axis=1)

    def q_from_cdf(cdf, q):
        idx = np.searchsorted(cdf, q, side="left")
        return alpha_nodes[min(idx, len(alpha_nodes) - 1)]

    posterior_median = np.array([
        q_from_cdf(cdf, 0.50) for cdf in posterior_cdf
    ])
    posterior_q05 = np.array([
        q_from_cdf(cdf, 0.05) for cdf in posterior_cdf
    ])
    posterior_q95 = np.array([
        q_from_cdf(cdf, 0.95) for cdf in posterior_cdf
    ])

    result_df = pd.DataFrame({
        "participant_id": participant_ids,
        "alpha_posterior_mean": posterior_mean,
        "alpha_posterior_median": posterior_median,
        "alpha_posterior_q05": posterior_q05,
        "alpha_posterior_q95": posterior_q95,
    })

    result_df.to_csv(
        out_dir / "hierarchical_alpha_participant_posteriors.csv",
        index=False,
    )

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
        "determinism": "CPU-only deterministic optimization and quadrature with fixed starts and one thread",
    }
    with open(out_dir / "run_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, sort_keys=True)

    pop_mean = a_hat / (a_hat + b_hat)
    pop_sd = np.sqrt(
        a_hat * b_hat
        / ((a_hat + b_hat) ** 2 * (a_hat + b_hat + 1.0))
    )

    with open(out_dir / "hierarchical_alpha_summary.txt", "w") as f:
        f.write(f"n_participants: {n}\n")
        f.write(f"pooled_alpha_for_nuisance_fit: {pooled_alpha}\n")
        f.write(f"shared_beta: {shared_beta}\n")
        f.write(f"shared_bias: {shared_bias}\n")
        f.write(f"population_beta_shape_a: {a_hat}\n")
        f.write(f"population_beta_shape_b: {b_hat}\n")
        f.write(f"population_alpha_mean: {pop_mean}\n")
        f.write(f"population_alpha_median: {beta_dist.median(a_hat,b_hat)}\n")
        f.write(f"population_alpha_sd: {pop_sd}\n")
        f.write(f"population_alpha_q10: {beta_dist.ppf(.10,a_hat,b_hat)}\n")
        f.write(f"population_alpha_q25: {beta_dist.ppf(.25,a_hat,b_hat)}\n")
        f.write(f"population_alpha_q75: {beta_dist.ppf(.75,a_hat,b_hat)}\n")
        f.write(f"population_alpha_q90: {beta_dist.ppf(.90,a_hat,b_hat)}\n")

    # -------------------------------------------------------------
    # Plot
    # -------------------------------------------------------------
    x = np.linspace(0.001, 0.999, 800)
    pdf = beta_dist.pdf(x, a_hat, b_hat)

    fig, ax = plt.subplots(figsize=(8.6, 5.4))

    ax.hist(
        posterior_mean,
        bins=20,
        range=(0, 1),
        density=True,
        alpha=0.35,
        label="Participant posterior means",
    )

    ax.plot(
        x,
        pdf,
        linewidth=2.2,
        label=r"Fitted population $P_H(\alpha)$",
    )

    ax.axvline(
        pop_mean,
        linestyle="--",
        linewidth=1.5,
        label=fr"Population mean = {pop_mean:.3f}",
    )

    ax.set_xlim(0, 1)
    ax.set_xlabel(r"Trust learning rate $\alpha$")
    ax.set_ylabel("Density")
    ax.set_title("Hierarchical estimate of the human trust-learning distribution")
    ax.legend()

    fig.tight_layout()
    fig.savefig(
        out_dir / "hierarchical_human_alpha_distribution.png",
        dpi=220,
        bbox_inches="tight",
    )

    print("Finished.")
    print(f"Participants: {n}")
    print(f"Shared beta: {shared_beta:.4f}")
    print(f"Shared bias: {shared_bias:.4f}")
    print(f"Beta(a,b): a={a_hat:.4f}, b={b_hat:.4f}")
    print(f"Population mean alpha: {pop_mean:.4f}")


if __name__ == "__main__":
    main()
