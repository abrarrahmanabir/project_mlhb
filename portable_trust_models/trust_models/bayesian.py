"""Hierarchical Bayesian trust models using NumPy/SciPy Metropolis sampling."""

from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import betaln, expit, gammaln, logit
from scipy.stats import beta as beta_distribution

from .common import build_trial_matrices, load_trials, prepare_output_directory, resolve_global_order, seed_everything, write_run_metadata


def add_common_arguments(parser, *, forgetting: bool) -> None:
    parser.add_argument("--data", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--p0", type=float, default=0.5)
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--tune", type=int, default=2000)
    parser.add_argument("--chains", type=int, default=4)
    parser.add_argument("--prior-alpha-a", type=float, default=2.0)
    parser.add_argument("--prior-alpha-b", type=float, default=2.0)
    parser.add_argument("--prior-concentration-shape", type=float, default=2.0)
    parser.add_argument("--prior-concentration-rate", type=float, default=0.5)
    parser.add_argument("--prior-beta-sigma", type=float, default=5.0)
    parser.add_argument("--prior-bias-sigma", type=float, default=2.5)
    parser.add_argument("--proposal-agent", type=float, default=0.35)
    parser.add_argument("--proposal-population-mean", type=float, default=0.15)
    parser.add_argument("--proposal-log-concentration", type=float, default=0.15)
    parser.add_argument("--proposal-log-beta", type=float, default=0.10)
    parser.add_argument("--proposal-bias", type=float, default=0.10)
    parser.add_argument("--adapt-interval", type=int, default=50)
    parser.add_argument("--target-accept", type=float, default=0.44)
    parser.add_argument("--id-cols", default=None)
    parser.add_argument("--environment-col", default=None)
    parser.add_argument("--encounter-col", default=None)
    parser.add_argument("--choice-col", default=None)
    parser.add_argument("--outcome-col", default=None)
    parser.add_argument("--global-trial-col", default=None)
    parser.add_argument("--filter", action="append", default=[], metavar="COL=VALUE")
    if forgetting:
        parser.add_argument("--prior-phi-a", type=float, default=2.0)
        parser.add_argument("--prior-phi-b", type=float, default=2.0)
        parser.add_argument("--interleaving", choices=("observed", "simulated"), required=True)
        parser.add_argument("--interleaving-scope", choices=("shared", "per-agent"), default="shared")


def _log_likelihood(matrices, alpha: np.ndarray, beta: float, bias: float, p0: float, phi: np.ndarray | None) -> np.ndarray:
    n_agents = len(matrices.agent_ids)
    beliefs = np.full((n_agents, len(matrices.environment_ids)), p0, dtype=float)
    loglik = np.zeros(n_agents, dtype=float)
    rows = np.arange(n_agents)
    for trial in range(matrices.group.shape[1]):
        group = matrices.group[:, trial]
        mask = matrices.mask[:, trial]
        current = beliefs[rows, group]
        eta = beta * (2.0 * current - 1.0) + bias
        loglik += mask * (matrices.choice[:, trial] * eta - np.logaddexp(0.0, eta))
        updated = current + alpha * (matrices.outcome[:, trial] - current)
        if phi is not None:
            beliefs += mask[:, None] * phi[:, None] * (p0 - beliefs)
        active = rows[mask]
        beliefs[active, group[mask]] = updated[mask]
    return loglik


def _beta_logpdf(values: np.ndarray, mean: float, concentration: float) -> np.ndarray:
    shape_a, shape_b = mean * concentration, (1.0 - mean) * concentration
    values = np.clip(values, 1e-12, 1.0 - 1e-12)
    return (shape_a - 1.0) * np.log(values) + (shape_b - 1.0) * np.log1p(-values) - betaln(shape_a, shape_b)


def _mean_target(z: float, values: np.ndarray, concentration: float, prior_a: float, prior_b: float) -> float:
    mean = float(expit(z))
    prior = (prior_a - 1.0) * np.log(mean) + (prior_b - 1.0) * np.log1p(-mean) - betaln(prior_a, prior_b)
    return float(prior + np.log(mean) + np.log1p(-mean) + _beta_logpdf(values, mean, concentration).sum())


def _concentration_target(log_kappa: float, values: np.ndarray, mean: float, shape: float, rate: float) -> float:
    kappa = float(np.exp(log_kappa))
    prior = shape * np.log(rate) - gammaln(shape) + (shape - 1.0) * np.log(kappa) - rate * kappa
    return float(prior + log_kappa + _beta_logpdf(values, mean, kappa).sum())


def _rhat(samples: np.ndarray) -> np.ndarray:
    chains, draws = samples.shape[:2]
    if chains < 2 or draws < 2:
        return np.full(samples.shape[2:] or (), np.nan)
    between = draws * samples.mean(axis=1).var(axis=0, ddof=1)
    within = samples.var(axis=1, ddof=1).mean(axis=0)
    variance = ((draws - 1.0) / draws) * within + between / draws
    return np.sqrt(np.divide(variance, within, out=np.full_like(variance, np.nan), where=within > 0))


def _adapt(step: float, rate: float, target: float, iteration: int, interval: int) -> float:
    gain = min(0.10, 1.0 / np.sqrt((iteration + 1) / interval))
    return float(np.clip(step * np.exp(gain * (rate - target)), 0.01, 2.0))


def _run_chain(matrices, args, *, forgetting: bool, chain_seed: int):
    rng = np.random.default_rng(chain_seed)
    n_agents = len(matrices.agent_ids)
    z_alpha = logit(np.clip(0.35 + rng.normal(0.0, 0.03, n_agents), 0.05, 0.95))
    z_phi = logit(np.clip(0.15 + rng.normal(0.0, 0.02, n_agents), 0.02, 0.80)) if forgetting else None
    mean_alpha_z, mean_phi_z = float(logit(0.35)), float(logit(0.15))
    log_kappa_alpha = float(np.log(args.prior_concentration_shape / args.prior_concentration_rate))
    log_kappa_phi = log_kappa_alpha
    log_beta, bias = float(np.log(2.0)), 0.0
    steps = {"alpha": args.proposal_agent, "phi": args.proposal_agent, "mean_alpha": args.proposal_population_mean, "mean_phi": args.proposal_population_mean, "kappa_alpha": args.proposal_log_concentration, "kappa_phi": args.proposal_log_concentration, "beta": args.proposal_log_beta, "bias": args.proposal_bias}
    window = {name: 0.0 for name in steps}
    total_accept = {name: 0.0 for name in steps}
    saved = {name: [] for name in ("alpha", "mu_alpha", "alpha_concentration", "beta", "bias")}
    if forgetting:
        saved.update({name: [] for name in ("phi", "mu_phi", "phi_concentration")})
    alpha, phi = expit(z_alpha), expit(z_phi) if forgetting else None
    loglik = _log_likelihood(matrices, alpha, np.exp(log_beta), bias, args.p0, phi)

    def record(name: str, value: float) -> None:
        window[name] += value
        total_accept[name] += value

    for iteration in range(args.tune + args.draws):
        mean_alpha, kappa_alpha = float(expit(mean_alpha_z)), float(np.exp(log_kappa_alpha))
        proposal_z = z_alpha + rng.normal(0.0, steps["alpha"], n_agents)
        proposal = expit(proposal_z)
        proposal_ll = _log_likelihood(matrices, proposal, np.exp(log_beta), bias, args.p0, phi)
        current_target = loglik + _beta_logpdf(alpha, mean_alpha, kappa_alpha) + np.log(alpha) + np.log1p(-alpha)
        proposal_target = proposal_ll + _beta_logpdf(proposal, mean_alpha, kappa_alpha) + np.log(proposal) + np.log1p(-proposal)
        accepted = np.log(rng.random(n_agents)) < proposal_target - current_target
        z_alpha[accepted], alpha[accepted], loglik[accepted] = proposal_z[accepted], proposal[accepted], proposal_ll[accepted]
        record("alpha", float(accepted.mean()))

        if forgetting:
            assert z_phi is not None and phi is not None
            mean_phi, kappa_phi = float(expit(mean_phi_z)), float(np.exp(log_kappa_phi))
            proposal_z = z_phi + rng.normal(0.0, steps["phi"], n_agents)
            proposal = expit(proposal_z)
            proposal_ll = _log_likelihood(matrices, alpha, np.exp(log_beta), bias, args.p0, proposal)
            current_target = loglik + _beta_logpdf(phi, mean_phi, kappa_phi) + np.log(phi) + np.log1p(-phi)
            proposal_target = proposal_ll + _beta_logpdf(proposal, mean_phi, kappa_phi) + np.log(proposal) + np.log1p(-proposal)
            accepted = np.log(rng.random(n_agents)) < proposal_target - current_target
            z_phi[accepted], phi[accepted], loglik[accepted] = proposal_z[accepted], proposal[accepted], proposal_ll[accepted]
            record("phi", float(accepted.mean()))

        proposal_z = mean_alpha_z + rng.normal(0.0, steps["mean_alpha"])
        accepted_scalar = np.log(rng.random()) < _mean_target(proposal_z, alpha, kappa_alpha, args.prior_alpha_a, args.prior_alpha_b) - _mean_target(mean_alpha_z, alpha, kappa_alpha, args.prior_alpha_a, args.prior_alpha_b)
        if accepted_scalar:
            mean_alpha_z = proposal_z
        record("mean_alpha", float(accepted_scalar))
        mean_alpha = float(expit(mean_alpha_z))
        proposal_z = log_kappa_alpha + rng.normal(0.0, steps["kappa_alpha"])
        accepted_scalar = np.log(rng.random()) < _concentration_target(proposal_z, alpha, mean_alpha, args.prior_concentration_shape, args.prior_concentration_rate) - _concentration_target(log_kappa_alpha, alpha, mean_alpha, args.prior_concentration_shape, args.prior_concentration_rate)
        if accepted_scalar:
            log_kappa_alpha = proposal_z
        record("kappa_alpha", float(accepted_scalar))

        if forgetting:
            mean_phi, kappa_phi = float(expit(mean_phi_z)), float(np.exp(log_kappa_phi))
            proposal_z = mean_phi_z + rng.normal(0.0, steps["mean_phi"])
            accepted_scalar = np.log(rng.random()) < _mean_target(proposal_z, phi, kappa_phi, args.prior_phi_a, args.prior_phi_b) - _mean_target(mean_phi_z, phi, kappa_phi, args.prior_phi_a, args.prior_phi_b)
            if accepted_scalar:
                mean_phi_z = proposal_z
            record("mean_phi", float(accepted_scalar))
            mean_phi = float(expit(mean_phi_z))
            proposal_z = log_kappa_phi + rng.normal(0.0, steps["kappa_phi"])
            accepted_scalar = np.log(rng.random()) < _concentration_target(proposal_z, phi, mean_phi, args.prior_concentration_shape, args.prior_concentration_rate) - _concentration_target(log_kappa_phi, phi, mean_phi, args.prior_concentration_shape, args.prior_concentration_rate)
            if accepted_scalar:
                log_kappa_phi = proposal_z
            record("kappa_phi", float(accepted_scalar))

        proposal_log_beta = log_beta + rng.normal(0.0, steps["beta"])
        proposal_ll = _log_likelihood(matrices, alpha, np.exp(proposal_log_beta), bias, args.p0, phi)
        current_prior = -0.5 * (np.exp(log_beta) / args.prior_beta_sigma) ** 2 + log_beta
        proposal_prior = -0.5 * (np.exp(proposal_log_beta) / args.prior_beta_sigma) ** 2 + proposal_log_beta
        accepted_scalar = np.log(rng.random()) < proposal_ll.sum() + proposal_prior - loglik.sum() - current_prior
        if accepted_scalar:
            log_beta, loglik = proposal_log_beta, proposal_ll
        record("beta", float(accepted_scalar))

        proposal_bias = bias + rng.normal(0.0, steps["bias"])
        proposal_ll = _log_likelihood(matrices, alpha, np.exp(log_beta), proposal_bias, args.p0, phi)
        accepted_scalar = np.log(rng.random()) < proposal_ll.sum() - 0.5 * (proposal_bias / args.prior_bias_sigma) ** 2 - loglik.sum() + 0.5 * (bias / args.prior_bias_sigma) ** 2
        if accepted_scalar:
            bias, loglik = proposal_bias, proposal_ll
        record("bias", float(accepted_scalar))

        if iteration < args.tune and (iteration + 1) % args.adapt_interval == 0:
            for name in steps:
                if not forgetting and name in {"phi", "mean_phi", "kappa_phi"}:
                    continue
                steps[name] = _adapt(steps[name], window[name] / args.adapt_interval, args.target_accept, iteration, args.adapt_interval)
            window = {name: 0.0 for name in steps}
        if iteration >= args.tune:
            saved["alpha"].append(alpha.copy())
            saved["mu_alpha"].append(float(expit(mean_alpha_z)))
            saved["alpha_concentration"].append(float(np.exp(log_kappa_alpha)))
            saved["beta"].append(float(np.exp(log_beta)))
            saved["bias"].append(float(bias))
            if forgetting:
                saved["phi"].append(phi.copy())
                saved["mu_phi"].append(float(expit(mean_phi_z)))
                saved["phi_concentration"].append(float(np.exp(log_kappa_phi)))
        if (iteration + 1) % 500 == 0 or iteration + 1 == args.tune + args.draws:
            phase = "tuning" if iteration < args.tune else "sampling"
            print(f"  {phase}: {iteration + 1}/{args.tune + args.draws} iterations", flush=True)
    arrays = {name: np.asarray(values) for name, values in saved.items()}
    acceptance = {name: value / (args.tune + args.draws) for name, value in total_accept.items() if forgetting or name not in {"phi", "mean_phi", "kappa_phi"}}
    return arrays, acceptance


def _agent_table(samples, agent_ids, forgetting):
    result = {"agent_id": agent_ids}
    for parameter in (["alpha", "phi"] if forgetting else ["alpha"]):
        values = samples[parameter].reshape(-1, len(agent_ids))
        for label, function in (("mean", np.mean), ("median", np.median)):
            result[f"{parameter}_posterior_{label}"] = function(values, axis=0)
        result[f"{parameter}_posterior_q05"] = np.quantile(values, 0.05, axis=0)
        result[f"{parameter}_posterior_q95"] = np.quantile(values, 0.95, axis=0)
        result[f"{parameter}_rhat"] = _rhat(samples[parameter])
    return pd.DataFrame(result)


def _posterior_summary(samples, agent_ids, forgetting):
    rows = []
    globals_ = ["mu_alpha", "alpha_concentration", "beta", "bias"] + (["mu_phi", "phi_concentration"] if forgetting else [])
    for name in globals_:
        flat = samples[name].reshape(-1)
        rows.append({"variable": name, "mean": flat.mean(), "sd": flat.std(ddof=1), "q05": np.quantile(flat, .05), "q50": np.quantile(flat, .5), "q95": np.quantile(flat, .95), "r_hat": float(_rhat(samples[name]))})
    for parameter in (["alpha", "phi"] if forgetting else ["alpha"]):
        rhats = _rhat(samples[parameter])
        for index, agent in enumerate(agent_ids):
            flat = samples[parameter][:, :, index].reshape(-1)
            rows.append({"variable": f"{parameter}[{agent}]", "mean": flat.mean(), "sd": flat.std(ddof=1), "q05": np.quantile(flat, .05), "q50": np.quantile(flat, .5), "q95": np.quantile(flat, .95), "r_hat": rhats[index]})
    return pd.DataFrame(rows)


def _save_plot(samples, agent_table, outpath, forgetting):
    parameters = ["alpha", "phi"] if forgetting else ["alpha"]
    x = np.linspace(.001, .999, 600)
    fig, axes = plt.subplots(1, len(parameters), figsize=(7.2 * len(parameters), 5.2), squeeze=False)
    for axis, parameter in zip(axes[0], parameters):
        mu, kappa = samples[f"mu_{parameter}"].reshape(-1), samples[f"{parameter}_concentration"].reshape(-1)
        keep = np.linspace(0, len(mu) - 1, min(len(mu), 1000), dtype=int)
        density = np.mean([beta_distribution.pdf(x, mu[i] * kappa[i], (1 - mu[i]) * kappa[i]) for i in keep], axis=0)
        values = agent_table[f"{parameter}_posterior_mean"]
        axis.hist(values, bins=20, range=(0, 1), density=True, alpha=.35, label="Agent posterior means")
        axis.plot(x, density, linewidth=2.2, label="Posterior population density")
        axis.axvline(mu.mean(), linestyle="--", label=f"Population mean = {mu.mean():.3f}")
        axis.set(xlim=(0, 1), xlabel=parameter, ylabel="Density")
        axis.legend()
    fig.tight_layout()
    fig.savefig(outpath, dpi=220, bbox_inches="tight")
    plt.close(fig)


def run_hierarchical(args, *, forgetting: bool) -> None:
    if not 0 < args.p0 < 1 or args.chains < 2:
        raise ValueError("Require 0 < p0 < 1 and at least two chains")
    seed_everything(args.seed)
    trials = load_trials(args.data, id_cols=args.id_cols, environment_col=args.environment_col, encounter_col=args.encounter_col, choice_col=args.choice_col, outcome_col=args.outcome_col, global_trial_col=args.global_trial_col, filters=args.filter)
    if forgetting:
        trials = resolve_global_order(trials, mode=args.interleaving, seed=args.seed, scope=args.interleaving_scope)
    matrices = build_trial_matrices(trials, chronological=forgetting)
    outdir = prepare_output_directory(args.outdir)
    trials.frame.to_csv(outdir / "canonical_trials.csv", index=False)
    results, acceptance = [], []
    for chain in range(args.chains):
        print(f"Sampling chain {chain + 1}/{args.chains}", flush=True)
        result, rates = _run_chain(matrices, args, forgetting=forgetting, chain_seed=args.seed + 1009 * chain)
        results.append(result)
        acceptance.append(rates)
    samples = {name: np.stack([result[name] for result in results]) for name in results[0]}
    np.savez_compressed(outdir / "posterior_samples.npz", **samples)
    agents = _agent_table(samples, matrices.agent_ids, forgetting)
    agents.to_csv(outdir / "agent_posteriors.csv", index=False)
    _posterior_summary(samples, matrices.agent_ids, forgetting).to_csv(outdir / "posterior_summary.csv", index=False)
    population = {"model": "forgetting_hierarchical_bayesian" if forgetting else "base_hierarchical_bayesian", "sampler": "numpy_random_walk_metropolis", "n_agents": len(matrices.agent_ids), "n_environments": len(matrices.environment_ids), "acceptance_rates_by_chain": acceptance}
    for parameter in (["alpha", "phi"] if forgetting else ["alpha"]):
        mu = samples[f"mu_{parameter}"].reshape(-1)
        population.update({f"population_{parameter}_mean_posterior_mean": float(mu.mean()), f"population_{parameter}_mean_q05": float(np.quantile(mu, .05)), f"population_{parameter}_mean_q95": float(np.quantile(mu, .95)), f"max_{parameter}_rhat": float(np.nanmax(_rhat(samples[parameter])))})
    (outdir / "population_summary.json").write_text(json.dumps(population, indent=2, sort_keys=True), encoding="utf-8")
    _save_plot(samples, agents, outdir / "population_distributions.png", forgetting)
    write_run_metadata(outdir / "run_metadata.json", configuration=vars(args), data_path=args.data, source_columns=trials.source_columns, seed=args.seed, extra={"model": population["model"], "sampler": population["sampler"]})
    print(json.dumps(population, indent=2, sort_keys=True))
    print(f"Saved results to: {outdir.resolve()}")
