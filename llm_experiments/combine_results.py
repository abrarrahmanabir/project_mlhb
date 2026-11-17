"""Combine per-(model, condition) outputs into analysis-ready tables.

Writes to <data>/combined/:
  llm_trials_all.csv        every trial of every finished model x condition
  llm_probes_all.csv        every belief side-query
  llm_trials_fit_ready.csv  schema accepted by portable_trust_models loaders
                            (id = model_name,condition,llm_run_id; choice = choice actually applied)
  summary_by_condition.csv  invalid rates, trust rates per group, payoffs, P(Trust) summaries
  learning_curves.csv       trust rate by model x condition x group x encounter (+ human)
  belief_curves.csv         mean probed belief by model x condition x group x encounters observed
  status.csv                which model x condition outputs exist

Fit one condition, e.g. main for all models:
  python fit_base_hierarchical_bayesian.py --data llm_trials_fit_ready.csv \
     --id-cols model_name,condition,llm_run_id --filter condition=main --filter model_name=qwen2.5-3b ...
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
HUMAN_CSV = HERE.parent / "westhoff_trust_game_trial_level.csv"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(HERE / "data"))
    args = ap.parse_args()
    root = Path(args.data)
    out = root / "combined"
    out.mkdir(exist_ok=True)

    trials, probes, status = [], [], []
    for done in sorted(root.glob("*/*/DONE")):
        d = done.parent
        meta = json.loads((d / "metadata.json").read_text())
        trials.append(pd.read_csv(d / "trials.csv"))
        if (d / "probes.csv").exists():
            probes.append(pd.read_csv(d / "probes.csv"))
        status.append({"model_name": meta["model_name"], "condition": meta["condition"], "n_runs": meta["n_runs"],
                       "invalid_rate": meta["invalid_rate"], "elapsed_sec": round(meta["elapsed_sec"]),
                       "gpu": meta.get("gpu"), "finished_utc": meta["finished_utc"]})
    if not trials:
        print("no finished conditions found")
        return
    T = pd.concat(trials, ignore_index=True)
    T.to_csv(out / "llm_trials_all.csv", index=False)
    pd.DataFrame(status).to_csv(out / "status.csv", index=False)

    run_invalid = T.groupby(["model_name", "condition", "llm_run_id"]).choice_valid.apply(lambda s: int((s == 0).sum()))
    fit = T[["model_name", "model_family", "model_params_b", "condition", "llm_run_id", "yoked_participant_id",
             "persona_age", "interleaving_id", "global_trial", "environment_id", "environment_label",
             "environment_encounter", "partner_cooperated", "llm_payoff", "p_trust_first_token"]].copy()
    fit["trust_choice"] = (T["applied_choice"] == "Trust").astype(int)
    fit = fit.merge(run_invalid.rename("run_n_invalid").reset_index(), on=["model_name", "condition", "llm_run_id"])
    fit.to_csv(out / "llm_trials_fit_ready.csv", index=False)

    g = T.groupby(["model_name", "condition"])
    summ = g.agg(n_runs=("llm_run_id", "nunique"), n_trials=("global_trial", "size"),
                 invalid_rate=("choice_valid", lambda s: 1 - s.mean()),
                 reask_rate=("n_attempts", lambda s: (s > 1).mean()),
                 trust_rate=("trust_choice", "mean"), mean_payoff=("llm_payoff", "mean"),
                 mean_p_trust_tok=("p_trust_first_token", "mean")).reset_index()
    by_env = T.pivot_table(index=["model_name", "condition"], columns="environment_id", values="trust_choice",
                           aggfunc="mean").add_prefix("trust_rate_").reset_index()
    first_last = T[T.environment_encounter.isin([1, 15])].pivot_table(
        index=["model_name", "condition"], columns=["environment_id", "environment_encounter"],
        values="trust_choice", aggfunc="mean")
    first_last.columns = [f"trust_{e}_enc{k}" for e, k in first_last.columns]
    summ = summ.merge(by_env, on=["model_name", "condition"]).merge(first_last.reset_index(),
                                                                       on=["model_name", "condition"])
    summ["trust_gap_G1_minus_G2"] = summ.trust_rate_G1 - summ.trust_rate_G2
    run_frac = T.groupby(["model_name", "condition", "llm_run_id"]).trust_choice.mean()
    deg = run_frac.groupby(["model_name", "condition"]).agg(
        frac_runs_all_trust=lambda s: (s == 1).mean(), frac_runs_all_safe=lambda s: (s == 0).mean())
    summ = summ.merge(deg.reset_index(), on=["model_name", "condition"])
    summ.to_csv(out / "summary_by_condition.csv", index=False)

    curves = T.groupby(["model_name", "condition", "environment_id", "environment_encounter"]).agg(
        trust_rate=("trust_choice", "mean"), p_trust_tok=("p_trust_first_token", "mean"),
        n=("trust_choice", "count")).reset_index()
    H = pd.read_csv(HUMAN_CSV)
    hc = H.groupby(["environment_id", "environment_encounter"]).agg(
        trust_rate=("trust_choice", "mean"), n=("trust_choice", "count")).reset_index()
    hc["model_name"], hc["condition"] = "human", "westhoff2020"
    pd.concat([hc, curves], ignore_index=True).to_csv(out / "learning_curves.csv", index=False)

    if probes:
        P = pd.concat(probes, ignore_index=True)
        P.to_csv(out / "llm_probes_all.csv", index=False)
        bc = P.groupby(["model_name", "condition", "environment_id", "encounters_observed"]).agg(
            belief_mean=("belief", "mean"), belief_sd=("belief", "std"), n_valid=("belief", "count"),
            n=("belief_raw", "size")).reset_index()
        bc.to_csv(out / "belief_curves.csv", index=False)

    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_rows", 200):
        print(summ[["model_name", "condition", "n_runs", "invalid_rate", "trust_rate_G1", "trust_rate_G2",
                    "trust_G1_enc15", "trust_G2_enc15", "frac_runs_all_trust", "frac_runs_all_safe"]].round(3))


if __name__ == "__main__":
    main()
