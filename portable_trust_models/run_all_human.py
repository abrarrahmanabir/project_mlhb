#!/usr/bin/env python3
# Run from portable_trust_models: $env:PYTHONHASHSEED='42'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'; python run_all_human.py --data ..\westhoff_trust_game_trial_level.csv --outdir outputs\human_all_numpy_seed42 --seed 42 --p0 0.5 --alpha-lower 0.0001 --alpha-upper 0.9999 --phi-lower 0.0001 --phi-upper 0.9999 --beta-lower 0.001 --beta-upper 20 --bias-bound 10 --maxiter 1000 --interleaving simulated --interleaving-scope shared --draws 2000 --tune 2000 --chains 4 --target-accept 0.44 --proposal-agent 0.35 --proposal-population-mean 0.15 --proposal-log-concentration 0.15 --proposal-log-beta 0.10 --proposal-bias 0.10 --adapt-interval 50 --prior-alpha-a 2 --prior-alpha-b 2 --prior-phi-a 2 --prior-phi-b 2 --prior-concentration-shape 2 --prior-concentration-rate 0.5 --prior-beta-sigma 5 --prior-bias-sigma 2.5
"""Run all four human trust models and create a publication-style comparison."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from trust_models.common import prepare_output_directory, sha256_file
from trust_models.publication import create_human_publication_outputs


def _command(script: str, data: Path, outdir: Path, arguments: list[str]) -> list[str]:
    return [sys.executable, script, "--data", str(data), "--outdir", str(outdir), *arguments]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--p0", type=float, required=True)
    parser.add_argument("--alpha-lower", type=float, required=True)
    parser.add_argument("--alpha-upper", type=float, required=True)
    parser.add_argument("--phi-lower", type=float, required=True)
    parser.add_argument("--phi-upper", type=float, required=True)
    parser.add_argument("--beta-lower", type=float, required=True)
    parser.add_argument("--beta-upper", type=float, required=True)
    parser.add_argument("--bias-bound", type=float, required=True)
    parser.add_argument("--maxiter", type=int, required=True)
    parser.add_argument("--interleaving", choices=("simulated",), required=True)
    parser.add_argument("--interleaving-scope", choices=("shared", "per-agent"), required=True)
    parser.add_argument("--draws", type=int, required=True)
    parser.add_argument("--tune", type=int, required=True)
    parser.add_argument("--chains", type=int, required=True)
    parser.add_argument("--target-accept", type=float, required=True)
    parser.add_argument("--proposal-agent", type=float, required=True)
    parser.add_argument("--proposal-population-mean", type=float, required=True)
    parser.add_argument("--proposal-log-concentration", type=float, required=True)
    parser.add_argument("--proposal-log-beta", type=float, required=True)
    parser.add_argument("--proposal-bias", type=float, required=True)
    parser.add_argument("--adapt-interval", type=int, required=True)
    parser.add_argument("--prior-alpha-a", type=float, required=True)
    parser.add_argument("--prior-alpha-b", type=float, required=True)
    parser.add_argument("--prior-phi-a", type=float, required=True)
    parser.add_argument("--prior-phi-b", type=float, required=True)
    parser.add_argument("--prior-concentration-shape", type=float, required=True)
    parser.add_argument("--prior-concentration-rate", type=float, required=True)
    parser.add_argument("--prior-beta-sigma", type=float, required=True)
    parser.add_argument("--prior-bias-sigma", type=float, required=True)
    args = parser.parse_args()

    project = Path(__file__).resolve().parent
    data = Path(args.data).resolve()
    if not data.exists():
        raise FileNotFoundError(f"Human dataset does not exist: {data}")
    root = prepare_output_directory(args.outdir).resolve()

    naive = [
        "--seed", str(args.seed), "--p0", str(args.p0),
        "--alpha-lower", str(args.alpha_lower), "--alpha-upper", str(args.alpha_upper),
        "--beta-lower", str(args.beta_lower), "--beta-upper", str(args.beta_upper),
        "--bias-bound", str(args.bias_bound), "--maxiter", str(args.maxiter),
    ]
    bayesian = [
        "--seed", str(args.seed), "--p0", str(args.p0),
        "--draws", str(args.draws), "--tune", str(args.tune),
        "--chains", str(args.chains), "--target-accept", str(args.target_accept),
        "--proposal-agent", str(args.proposal_agent),
        "--proposal-population-mean", str(args.proposal_population_mean),
        "--proposal-log-concentration", str(args.proposal_log_concentration),
        "--proposal-log-beta", str(args.proposal_log_beta),
        "--proposal-bias", str(args.proposal_bias),
        "--adapt-interval", str(args.adapt_interval),
        "--prior-alpha-a", str(args.prior_alpha_a), "--prior-alpha-b", str(args.prior_alpha_b),
        "--prior-concentration-shape", str(args.prior_concentration_shape),
        "--prior-concentration-rate", str(args.prior_concentration_rate),
        "--prior-beta-sigma", str(args.prior_beta_sigma), "--prior-bias-sigma", str(args.prior_bias_sigma),
    ]
    forgetting = ["--interleaving", args.interleaving, "--interleaving-scope", args.interleaving_scope]
    phi_priors = ["--prior-phi-a", str(args.prior_phi_a), "--prior-phi-b", str(args.prior_phi_b)]
    commands = [
        _command("fit_base_naive.py", data, root / "base_naive", naive),
        _command("fit_base_hierarchical_bayesian.py", data, root / "base_hierarchical_bayesian", bayesian),
        _command("fit_forgetting_naive.py", data, root / "forgetting_naive", [*naive, *forgetting, "--phi-lower", str(args.phi_lower), "--phi-upper", str(args.phi_upper)]),
        _command("fit_forgetting_hierarchical_bayesian.py", data, root / "forgetting_hierarchical_bayesian", [*bayesian, *forgetting, *phi_priors]),
    ]

    manifest = {
        "dataset": str(data),
        "dataset_sha256": sha256_file(data),
        "configuration": vars(args),
        "commands": commands,
        "execution_order": ["base_naive", "base_hierarchical_bayesian", "forgetting_naive", "forgetting_hierarchical_bayesian", "comparison_plot"],
    }
    (root / "run_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    for index, command in enumerate(commands, start=1):
        print(f"[{index}/4] Running {Path(command[1]).stem}", flush=True)
        subprocess.run(command, cwd=project, check=True)

    figure, summary = create_human_publication_outputs(root)
    print(f"Publication figure: {figure}")
    print(f"Consolidated summary: {summary}")
    print(f"All human outputs: {root}")


if __name__ == "__main__":
    main()
