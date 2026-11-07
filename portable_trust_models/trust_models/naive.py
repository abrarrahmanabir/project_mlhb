"""Independent participant/run-level maximum-likelihood fitting."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .common import (
    agent_negative_log_likelihood,
    load_trials,
    prepare_output_directory,
    resolve_global_order,
    seed_everything,
    write_run_metadata,
)


def add_common_arguments(parser, *, forgetting: bool) -> None:
    parser.add_argument("--data", required=True, help="Input trial-level CSV")
    parser.add_argument("--outdir", required=True, help="New or empty output directory")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--p0", type=float, default=0.5)
    parser.add_argument("--alpha-lower", type=float, default=0.0001)
    parser.add_argument("--alpha-upper", type=float, default=0.9999)
    parser.add_argument("--beta-lower", type=float, default=0.001)
    parser.add_argument("--beta-upper", type=float, default=20.0)
    parser.add_argument("--bias-bound", type=float, default=10.0)
    parser.add_argument("--maxiter", type=int, default=1000)
    parser.add_argument("--id-cols", default=None, help="Comma-separated columns forming a unique human/LLM run ID")
    parser.add_argument("--environment-col", default=None)
    parser.add_argument("--encounter-col", default=None)
    parser.add_argument("--choice-col", default=None)
    parser.add_argument("--outcome-col", default=None)
    parser.add_argument("--global-trial-col", default=None)
    parser.add_argument("--filter", action="append", default=[], metavar="COL=VALUE")
    if forgetting:
        parser.add_argument("--phi-lower", type=float, default=0.0001)
        parser.add_argument("--phi-upper", type=float, default=0.9999)
        parser.add_argument("--interleaving", choices=("observed", "simulated"), required=True)
        parser.add_argument("--interleaving-scope", choices=("shared", "per-agent"), default="shared")


def run_naive(args, *, forgetting: bool) -> None:
    if not 0.0 < args.p0 < 1.0:
        raise ValueError("--p0 must lie strictly between 0 and 1")
    seed_everything(args.seed)
    trials = load_trials(
        args.data,
        id_cols=args.id_cols,
        environment_col=args.environment_col,
        encounter_col=args.encounter_col,
        choice_col=args.choice_col,
        outcome_col=args.outcome_col,
        global_trial_col=args.global_trial_col,
        filters=args.filter,
    )
    if forgetting:
        trials = resolve_global_order(
            trials,
            mode=args.interleaving,
            seed=args.seed,
            scope=args.interleaving_scope,
        )
    outdir = prepare_output_directory(args.outdir)
    trials.frame.to_csv(outdir / "canonical_trials.csv", index=False)

    starts = [
        (0.10, 1.0, 0.0),
        (0.35, 2.0, 0.0),
        (0.70, 2.0, 0.0),
        (0.35, 5.0, 0.0),
        (0.35, 1.0, -1.0),
        (0.35, 1.0, 1.0),
    ]
    bounds = [
        (args.alpha_lower, args.alpha_upper),
        (args.beta_lower, args.beta_upper),
        (-args.bias_bound, args.bias_bound),
    ]
    if forgetting:
        starts = [tuple(start) + (phi,) for start in starts for phi in (0.05, 0.25, 0.60)]
        bounds.append((args.phi_lower, args.phi_upper))

    rows: list[dict[str, object]] = []
    for agent_id, frame in trials.frame.groupby("agent_id", sort=True):
        best = None
        for start in starts:
            result = minimize(
                lambda parameters: agent_negative_log_likelihood(parameters, frame, p0=args.p0, forgetting=forgetting),
                np.asarray(start, dtype=float),
                method="L-BFGS-B",
                bounds=bounds,
                options={"maxiter": args.maxiter, "ftol": 1e-12},
            )
            if best is None or result.fun < best.fun:
                best = result
        assert best is not None
        if not best.success:
            best = minimize(
                lambda parameters: agent_negative_log_likelihood(parameters, frame, p0=args.p0, forgetting=forgetting),
                best.x,
                method="Powell",
                bounds=bounds,
                options={"maxiter": args.maxiter, "xtol": 1e-9, "ftol": 1e-12},
            )
        record: dict[str, object] = {
            "agent_id": agent_id,
            "alpha_hat": float(best.x[0]),
            "beta_hat": float(best.x[1]),
            "bias_hat": float(best.x[2]),
            "negative_log_likelihood": float(best.fun),
            "optimizer_success": bool(best.success),
            "optimizer_message": str(best.message),
        }
        if forgetting:
            record["phi_hat"] = float(best.x[3])
        rows.append(record)

    fits = pd.DataFrame(rows)
    fits.to_csv(outdir / "individual_parameter_fits.csv", index=False)
    summary: dict[str, object] = {
        "model": "forgetting_naive" if forgetting else "base_naive",
        "n_agents": len(fits),
        "optimizer_failures": int((~fits["optimizer_success"]).sum()),
    }
    for parameter in (["alpha_hat", "phi_hat"] if forgetting else ["alpha_hat"]):
        values = fits[parameter]
        prefix = parameter.removesuffix("_hat")
        summary.update({
            f"{prefix}_mean": float(values.mean()),
            f"{prefix}_median": float(values.median()),
            f"{prefix}_sd": float(values.std(ddof=1)),
            f"{prefix}_q10": float(values.quantile(0.10)),
            f"{prefix}_q25": float(values.quantile(0.25)),
            f"{prefix}_q75": float(values.quantile(0.75)),
            f"{prefix}_q90": float(values.quantile(0.90)),
        })
    (outdir / "population_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")

    parameters = ["alpha_hat", "phi_hat"] if forgetting else ["alpha_hat"]
    fig, axes = plt.subplots(1, len(parameters), figsize=(7.2 * len(parameters), 5.0), squeeze=False)
    for axis, parameter in zip(axes[0], parameters):
        axis.hist(fits[parameter], bins=20, range=(0, 1), edgecolor="black")
        axis.axvline(fits[parameter].mean(), linestyle="--", label=f"Mean = {fits[parameter].mean():.3f}")
        symbol = r"$\alpha$" if parameter == "alpha_hat" else r"$\phi$"
        axis.set(xlim=(0, 1), xlabel=f"Individual estimate {symbol}", ylabel="Number of agents")
        axis.legend()
    fig.tight_layout()
    fig.savefig(outdir / "parameter_distributions.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    write_run_metadata(
        outdir / "run_metadata.json",
        configuration=vars(args),
        data_path=args.data,
        source_columns=trials.source_columns,
        seed=args.seed,
        extra={"model": summary["model"]},
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    print(f"Saved results to: {outdir.resolve()}")
