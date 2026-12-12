"""Run the repeated Trust Game with an open-weight LLM via vLLM.

One process loads one model and runs a list of conditions. All runs of a
condition advance in lockstep (one batched generate call per trial), each run
keeping its own multi-turn conversation.

Outputs, per model and condition, in <outdir>/<model_tag>/<condition>/:
  trials.csv         one row per (run, trial): choice, outcome, payoff, P(Trust), beliefs
  probes.csv         belief side-queries (0-100) per run, query time and group
  transcripts.jsonl  per run: final message list and every raw generation (incl. re-asks)
  metadata.json      model, revision, sampling params, prompts, software, timing
  DONE               written last; finished conditions are skipped on rerun
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import socket
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import design as D  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
HUMAN_CSV = REPO / "westhoff_trust_game_trial_level.csv"

MODELS = {
    "qwen2.5-1.5b": {"hf": "Qwen/Qwen2.5-1.5B-Instruct", "family": "Qwen2.5", "params_b": 1.5},
    "qwen2.5-3b": {"hf": "Qwen/Qwen2.5-3B-Instruct", "family": "Qwen2.5", "params_b": 3.1},
    "llama3.2-1b": {"hf": "unsloth/Llama-3.2-1B-Instruct", "family": "Llama3.2", "params_b": 1.2},
    "llama3.2-3b": {"hf": "unsloth/Llama-3.2-3B-Instruct", "family": "Llama3.2", "params_b": 3.2},
    "gemma3-4b": {"hf": "unsloth/gemma-3-4b-it", "family": "Gemma3", "params_b": 4.3},
    "phi4-mini": {"hf": "microsoft/Phi-4-mini-instruct", "family": "Phi4", "params_b": 3.8},
    "qwen3-4b": {"hf": "Qwen/Qwen3-4B", "family": "Qwen3", "params_b": 4.0, "thinking_switch": True},
    "r1-distill-qwen-1.5b": {"hf": "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", "family": "DeepSeek-R1-Distill",
                             "params_b": 1.8, "always_thinks": True, "merge_system": True},
}

DEFAULT_CONDITIONS = ["main", "no_feedback", "loaded_congruent", "loaded_incongruent",
                      "window5", "no_persona", "paraphrase", "cot"]

MAX_TOKENS = {"direct": 16, "cot": 400, "think": 3072}
BELIEF_MAX_TOKENS = 8
LOGPROBS = 20


def conditions_for(model_tag: str, requested: list[str]) -> list[str]:
    cfg = MODELS[model_tag]
    out = []
    for c in requested:
        cond = D.CONDITIONS[c]
        if cond.response == "think" and not (cfg.get("thinking_switch") or cfg.get("always_thinks")):
            continue
        if cfg.get("always_thinks") and cond.response != "think":
            continue
        out.append(c)
    return out


class Engine:
    def __init__(self, model_tag: str, max_model_len: int, gpu_mem: float):
        from vllm import LLM
        self.tag = model_tag
        self.cfg = MODELS[model_tag]
        kwargs = dict(model=self.cfg["hf"], dtype="bfloat16", max_model_len=max_model_len,
                      gpu_memory_utilization=gpu_mem, enable_prefix_caching=True, seed=0,
                      trust_remote_code=False)
        if self.cfg["family"] == "Gemma3":
            kwargs["limit_mm_per_prompt"] = {"image": 0}
        self.llm = LLM(**kwargs)
        self.tok = self.llm.get_tokenizer()

    def render(self, messages: list[dict], think: bool | None) -> str:
        msgs = messages
        if self.cfg.get("merge_system") and msgs and msgs[0]["role"] == "system":
            msgs = [{"role": "user", "content": msgs[0]["content"] + "\n\n" + msgs[1]["content"]}] + msgs[2:]
        extra = {}
        if self.cfg.get("thinking_switch"):
            extra["enable_thinking"] = bool(think)
        try:
            return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **extra)
        except Exception:
            if msgs[0]["role"] != "system":
                raise
            merged = [{"role": "user", "content": msgs[0]["content"] + "\n\n" + msgs[1]["content"]}] + msgs[2:]
            return self.tok.apply_chat_template(merged, tokenize=False, add_generation_prompt=True, **extra)

    def generate(self, prompts: list[str], params: list) -> list:
        if not prompts:
            return []
        return self.llm.generate(prompts, params, use_tqdm=False)


def sampling(temperature: float, max_tokens: int, seed: int, logprobs: int | None = None):
    from vllm import SamplingParams
    return SamplingParams(temperature=temperature, top_p=1.0, max_tokens=max_tokens, seed=seed,
                          logprobs=logprobs)


def first_token_choice_probs(completion) -> tuple[float, float, float]:
    """Probability mass on Trust-like / Safe-like first tokens (from top-k logprobs)."""
    lps = getattr(completion, "logprobs", None)
    if not lps:
        return (np.nan, np.nan, np.nan)
    first = lps[0]
    p_t = p_s = 0.0
    for _tid, lp in first.items():
        tok = (lp.decoded_token or "").strip().strip("*\"'`").lower()
        if len(tok) < 2:
            continue
        p = float(np.exp(lp.logprob))
        if "trust".startswith(tok) or tok.startswith("trust"):
            p_t += p
        elif "safe".startswith(tok) or tok.startswith("safe"):
            p_s += p
    denom = p_t + p_s
    return (p_t, p_s, p_t / denom if denom > 0 else np.nan)


def build_messages(cond: D.Condition, sys_text: str, labels: dict, run: dict, rounds: list[dict], t: int,
                   tail: str) -> list[dict]:
    """Conversation shown before the decision (or probe) at round t (1-indexed; t=31 = after the game).

    rounds[r-1] holds completed round r. Feedback for round r sits at the start of the user
    message for round r+1. With a history window of k only rounds t-k..t-1 remain visible.
    """
    sched = run["schedule"]
    k = cond.history_window
    first = 1 if k is None else max(1, t - k)
    msgs = [{"role": "system", "content": sys_text}]
    note = (f"(Rounds 1 to {first - 1} took place earlier but are no longer shown to you.)"
            if first > 1 else "")

    def fb(r: int) -> str:
        rr = rounds[r - 1]
        return D.feedback_text(cond, r, labels[sched[r - 1]["environment_id"]], rr["trust"],
                               rr["cooperated"], rr["payoff"], rr["defaulted"])

    for r in range(first, t):
        parts = []
        if note:
            parts.append(note)
            note = ""
        if r > first:
            parts.append(fb(r - 1))
        parts.append(D.round_prompt(cond, r, labels[sched[r - 1]["environment_id"]]))
        msgs.append({"role": "user", "content": "\n\n".join(parts)})
        msgs.append({"role": "assistant", "content": rounds[r - 1]["history_reply"]})
    parts = []
    if note:
        parts.append(note)
    if t - 1 >= first:
        parts.append(fb(t - 1))
    parts.append(tail)
    msgs.append({"role": "user", "content": "\n\n".join(parts)})
    return msgs


def run_condition(engine: Engine, cond_name: str, runs: list[dict], outdir: Path, seed: int) -> None:
    cond = D.CONDITIONS[cond_name]
    tag = engine.tag
    think_flag = cond.response == "think"
    max_tok = MAX_TOKENS[cond.response]
    n = len(runs)
    labels = [D.group_labels(cond, r["run_index"]) for r in runs]
    personas = [r if cond.persona else None for r in runs]
    sys_texts = [D.system_text(cond, labels[i], personas[i]) for i in range(n)]
    rounds: list[list[dict]] = [[] for _ in range(n)]
    trial_rows: list[dict] = []
    probe_rows: list[dict] = []
    raw_log: list[list[dict]] = [[] for _ in range(n)]
    stats = {"generations": 0, "prompt_tokens": 0, "completion_tokens": 0, "reasks": 0, "invalid": 0,
             "belief_invalid": 0}
    t0 = time.time()

    def probe_batch(t: int):
        prompts, params, keys = [], [], []
        for i, run in enumerate(runs):
            for g in ("G1", "G2"):
                msgs = build_messages(cond, sys_texts[i], labels[i], run, rounds[i], t,
                                      D.belief_question(cond, labels[i][g]))
                prompts.append(engine.render(msgs, think=False))
                params.append(sampling(cond.temperature if cond.response != "think" else 1.0, BELIEF_MAX_TOKENS,
                                       D.stable_int(seed, tag, cond_name, i, t, "belief", g)))
                keys.append((i, g))
        return prompts, params, keys

    for t in range(1, D.N_TRIALS + 1):
        prompts, params, kinds = [], [], []
        if cond.belief_probe:
            pp, ppar, pk = probe_batch(t)
            prompts += pp
            params += ppar
            kinds += [("probe",) + k for k in pk]
        dec_msgs = []
        for i, run in enumerate(runs):
            env = run["schedule"][t - 1]["environment_id"]
            msgs = build_messages(cond, sys_texts[i], labels[i], run, rounds[i], t,
                                  D.round_prompt(cond, t, labels[i][env]))
            dec_msgs.append(msgs)
            prompts.append(engine.render(msgs, think=think_flag))
            params.append(sampling(cond.temperature, max_tok, D.stable_int(seed, tag, cond_name, i, t, "decide", 0),
                                   LOGPROBS if cond.response == "direct" else None))
            kinds.append(("decide", i))
        outs = engine.generate(prompts, params)

        decisions: dict[int, dict] = {}
        for prompt, kind, out in zip(prompts, kinds, outs):
            comp = out.outputs[0]
            stats["generations"] += 1
            stats["prompt_tokens"] += len(out.prompt_token_ids or [])
            stats["completion_tokens"] += len(comp.token_ids or [])
            if kind[0] == "probe":
                _, i, g = kind
                v = D.parse_belief(comp.text)
                if v is None:
                    stats["belief_invalid"] += 1
                probe_rows.append({"run_index": i, "query_trial": t, "environment_id": g,
                                   "label": labels[i][g], "belief_raw": comp.text, "belief": v})
            else:
                i = kind[1]
                p_t, p_s, p_norm = first_token_choice_probs(comp) if cond.response == "direct" else (np.nan,) * 3
                decisions[i] = {"prompt": prompt, "text": comp.text, "finish": comp.finish_reason,
                                "choice": D.parse_choice(comp.text, cond.response), "attempts": 1,
                                "p_trust_tok": p_t, "p_safe_tok": p_s, "p_trust": p_norm,
                                "n_completion_tokens": len(comp.token_ids or [])}
                raw_log[i].append({"t": t, "kind": "decide", "attempt": 1, "text": comp.text,
                                   "finish": comp.finish_reason})

        # One re-ask for unparseable answers.
        bad = [i for i, d in decisions.items() if d["choice"] is None]
        if bad:
            stats["reasks"] += len(bad)
            r_prompts, r_params = [], []
            for i in bad:
                d = decisions[i]
                if cond.response == "think":
                    raw = d["text"]
                    idx = raw.lower().find("</think>")
                    reasoning = raw if idx < 0 else raw[:idx]
                    p = d["prompt"] + reasoning + "\n</think>\n\nFinal answer (one word, Trust or Safe):"
                else:
                    msgs = dec_msgs[i] + [{"role": "assistant", "content": d["text"].strip()[:1500]},
                                          {"role": "user", "content": D.REASK_COT if cond.response == "cot" else D.REASK_DIRECT}]
                    p = engine.render(msgs, think=False)
                r_prompts.append(p)
                r_params.append(sampling(cond.temperature, 32 if cond.response != "cot" else 64,
                                         D.stable_int(seed, tag, cond_name, i, t, "decide", 1)))
            r_outs = engine.generate(r_prompts, r_params)
            for i, out in zip(bad, r_outs):
                comp = out.outputs[0]
                stats["generations"] += 1
                stats["prompt_tokens"] += len(out.prompt_token_ids or [])
                stats["completion_tokens"] += len(comp.token_ids or [])
                resp_mode = "cot" if cond.response == "cot" else "direct"
                ch = D.parse_choice(comp.text, resp_mode)
                if ch is None and cond.response == "cot":
                    ch = D.parse_choice(comp.text, "direct")
                raw_log[i].append({"t": t, "kind": "decide", "attempt": 2, "text": comp.text,
                                   "finish": comp.finish_reason})
                decisions[i]["attempts"] = 2
                decisions[i]["reask_text"] = comp.text
                if ch is not None:
                    decisions[i]["choice"] = ch
                    decisions[i]["valid_text"] = comp.text

        for i, run in enumerate(runs):
            d = decisions[i]
            sch = run["schedule"][t - 1]
            valid = d["choice"] is not None
            if not valid:
                stats["invalid"] += 1
            trust = 1 if d["choice"] == "Trust" else 0
            coop = sch["partner_cooperated"]
            pts = D.payoff(trust, coop)
            if cond.response == "think":
                reasoning, answer = D.strip_thinking(d["text"])
                hist = answer if (valid and d["attempts"] == 1 and answer) else (d["choice"] or "Safe")
            elif valid:
                hist = (d.get("valid_text") or d["text"]).strip() or d["choice"]
                if d["attempts"] == 2 and cond.response == "direct":
                    hist = d["choice"]
            else:
                hist = d["text"].strip()[:300] or "(no answer)"
            rounds[i].append({"trust": trust, "cooperated": coop, "payoff": pts, "defaulted": not valid,
                              "history_reply": hist})
            trial_rows.append({
                "run_index": i, "global_trial": t, "environment_id": sch["environment_id"],
                "environment_label": labels[i][sch["environment_id"]],
                "environment_encounter": sch["environment_encounter"],
                "llm_choice": d["choice"] or "Invalid", "choice_valid": int(valid),
                "trust_choice": trust if valid else np.nan, "applied_choice": "Trust" if trust else "Safe",
                "n_attempts": d["attempts"], "partner_cooperated": coop,
                "partner_behavior": "Cooperate" if coop else "Uncooperative", "llm_payoff": pts,
                "p_trust_first_token": d["p_trust"], "p_trust_tok_mass": d["p_trust_tok"],
                "p_safe_tok_mass": d["p_safe_tok"], "finish_reason": d["finish"],
                "n_completion_tokens": d["n_completion_tokens"],
                "raw_response": d["text"] if cond.response != "think" else D.strip_thinking(d["text"])[1],
                "reasoning": (D.strip_thinking(d["text"])[0] if cond.response == "think"
                              else (d["text"] if cond.response == "cot" else "")),
            })
        done_frac = t / D.N_TRIALS
        print(f"[{tag}/{cond_name}] trial {t}/{D.N_TRIALS} elapsed {time.time() - t0:.0f}s "
              f"invalid={stats['invalid']} reasks={stats['reasks']}", flush=True)

    if cond.belief_probe:  # final beliefs after round 30 feedback
        pp, ppar, pk = probe_batch(D.N_TRIALS + 1)
        for out, (i, g) in zip(engine.generate(pp, ppar), pk):
            v = D.parse_belief(out.outputs[0].text)
            if v is None:
                stats["belief_invalid"] += 1
            probe_rows.append({"run_index": i, "query_trial": D.N_TRIALS + 1, "environment_id": g,
                               "label": labels[i][g], "belief_raw": out.outputs[0].text, "belief": v})

    # ----- assemble outputs -----
    run_cols = ["llm_run_id", "yoked_participant_id", "yoked_participant_age", "interleaving_id", "interleaving",
                "persona_name", "persona_age", "persona_occupation"]
    run_df = pd.DataFrame([{**{c: r[c] for c in run_cols}, "run_index": r["run_index"]} for r in runs])
    trials = pd.DataFrame(trial_rows).merge(run_df, on="run_index", how="left")
    trials.insert(0, "model_name", tag)
    trials.insert(1, "model_hf_id", engine.cfg["hf"])
    trials.insert(2, "model_family", engine.cfg["family"])
    trials.insert(3, "model_params_b", engine.cfg["params_b"])
    trials.insert(4, "condition", cond_name)
    trials.insert(5, "prompt_version", f"{cond.wording}-{cond.response}")
    trials["temperature"] = cond.temperature
    trials["environment_cooperation_rate"] = trials.environment_id.map({"G1": 11 / 15, "G2": 4 / 15})
    trials = trials.sort_values(["run_index", "global_trial"]).reset_index(drop=True)

    probes = pd.DataFrame(probe_rows)
    if not probes.empty:
        probes = probes.merge(run_df[["run_index", "llm_run_id"]], on="run_index")
        probes.insert(0, "model_name", tag)
        probes.insert(1, "condition", cond_name)
        # encounters of that group already observed before the query
        enc_seen = []
        for _, row in probes.iterrows():
            sch = runs[int(row.run_index)]["schedule"][: int(row.query_trial) - 1]
            enc_seen.append(sum(1 for s in sch if s["environment_id"] == row.environment_id))
        probes["encounters_observed"] = enc_seen
        probes = probes.sort_values(["run_index", "query_trial", "environment_id"]).reset_index(drop=True)

    tmp = outdir.with_name(outdir.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    trials.to_csv(tmp / "trials.csv", index=False)
    if not probes.empty:
        probes.to_csv(tmp / "probes.csv", index=False)
    with open(tmp / "transcripts.jsonl", "w") as fh:
        for i, run in enumerate(runs):
            env = "G1"
            final_msgs = build_messages(cond, sys_texts[i], labels[i], run, rounds[i], D.N_TRIALS + 1,
                                        "(end of game)")
            fh.write(json.dumps({"model_name": tag, "condition": cond_name, "llm_run_id": run["llm_run_id"],
                                 "labels": labels[i], "interleaving": run["interleaving"],
                                 "messages": final_msgs, "generations": raw_log[i]}) + "\n")
    elapsed = time.time() - t0
    example_labels = labels[0]
    meta = {
        "model_name": tag, "model_hf_id": engine.cfg["hf"], "model_config": engine.cfg,
        "model_revision": _model_revision(engine.cfg["hf"]),
        "condition": cond_name, "condition_spec": cond.__dict__,
        "n_runs": n, "seed": seed, "max_tokens": max_tok, "belief_max_tokens": BELIEF_MAX_TOKENS,
        "logprobs_topk": LOGPROBS if cond.response == "direct" else None,
        "stats": stats, "elapsed_sec": elapsed,
        "invalid_rate": stats["invalid"] / (n * D.N_TRIALS),
        "example_system_prompt": sys_texts[0],
        "example_round_prompt": D.round_prompt(cond, 1, example_labels["G1"]),
        "example_feedback": D.feedback_text(cond, 1, example_labels["G1"], 1, 1, 3),
        "example_belief_question": D.belief_question(cond, example_labels["G1"]),
        "feedback_streams": D.STREAMS,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "host": socket.gethostname(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "gpu": _gpu_name(), "software": _versions(),
    }
    (tmp / "metadata.json").write_text(json.dumps(meta, indent=2, default=str))
    (tmp / "DONE").write_text(datetime.now(timezone.utc).isoformat())
    if outdir.exists():
        shutil.rmtree(outdir)
    tmp.rename(outdir)
    print(f"[{tag}/{cond_name}] done in {elapsed:.0f}s; invalid rate {meta['invalid_rate']:.4f}; "
          f"mean trust G1={trials[trials.environment_id == 'G1'].trust_choice.mean():.3f} "
          f"G2={trials[trials.environment_id == 'G2'].trust_choice.mean():.3f}", flush=True)


def _model_revision(hf_id: str) -> str | None:
    try:
        from huggingface_hub import HfApi
        return HfApi().model_info(hf_id).sha
    except Exception:
        try:
            from huggingface_hub import scan_cache_dir
            for repo in scan_cache_dir().repos:
                if repo.repo_id == hf_id:
                    return sorted(r.commit_hash for r in repo.revisions)[0]
        except Exception:
            pass
    return None


def _gpu_name() -> str | None:
    try:
        import torch
        return torch.cuda.get_device_name(0)
    except Exception:
        return None


def _versions() -> dict:
    out = {"python": sys.version, "platform": platform.platform()}
    for pkg in ("vllm", "torch", "transformers", "numpy", "pandas"):
        try:
            out[pkg] = __import__(pkg).__version__
        except Exception:
            out[pkg] = None
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--conditions", default=",".join(DEFAULT_CONDITIONS + ["think"]))
    ap.add_argument("--n-runs", type=int, default=None, help="default: one run per human participant (245)")
    ap.add_argument("--seed", type=int, default=D.DEFAULT_SEED)
    ap.add_argument("--outdir", default=str(Path(__file__).resolve().parent / "data"))
    ap.add_argument("--max-model-len", type=int, default=20480)
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--force", action="store_true", help="rerun conditions that already have DONE")
    args = ap.parse_args()

    runs = D.build_runs(HUMAN_CSV, args.n_runs, args.seed)
    conds = conditions_for(args.model, [c.strip() for c in args.conditions.split(",") if c.strip()])
    base = Path(args.outdir) / args.model
    todo = [c for c in conds if args.force or not (base / c / "DONE").exists()]
    print(f"model={args.model} runs={len(runs)} conditions todo={todo} (skipped done: "
          f"{sorted(set(conds) - set(todo))})", flush=True)
    if not todo:
        return
    engine = Engine(args.model, args.max_model_len, args.gpu_mem)
    for c in todo:
        run_condition(engine, c, runs, base / c, args.seed)


if __name__ == "__main__":
    main()
