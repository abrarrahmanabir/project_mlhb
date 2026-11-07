"""Shared data validation, likelihoods, provenance, and output helpers."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd


ID_CANDIDATES = ("agent_id", "participant_id", "llm_run_id", "run_id", "subject_id", "Subject")
ENV_CANDIDATES = ("environment_id", "group_id", "group", "Group")
ENCOUNTER_CANDIDATES = ("environment_encounter", "within_group_trial", "encounter", "Trial")
CHOICE_CANDIDATES = ("trust_choice", "llm_choice", "participant_choice", "choice")
OUTCOME_CANDIDATES = ("partner_cooperated", "partner_outcome", "partner_behavior", "outcome")
GLOBAL_CANDIDATES = ("global_trial", "trial_index", "trial_order")


@dataclass(frozen=True)
class CanonicalTrials:
    frame: pd.DataFrame
    source_columns: dict[str, object]


@dataclass(frozen=True)
class TrialMatrices:
    agent_ids: list[str]
    environment_ids: list[str]
    group: np.ndarray
    choice: np.ndarray
    outcome: np.ndarray
    mask: np.ndarray


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def prepare_output_directory(path: str | Path) -> Path:
    out = Path(path)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(
            f"Output directory is not empty and will not be overwritten: {out.resolve()}"
        )
    out.mkdir(parents=True, exist_ok=True)
    return out


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _resolve_column(columns: Iterable[str], requested: str | None, candidates: Sequence[str], role: str) -> str | None:
    available = set(columns)
    if requested:
        if requested not in available:
            raise ValueError(f"Requested {role} column {requested!r} is absent. Available columns: {sorted(available)}")
        return requested
    for candidate in candidates:
        if candidate in available:
            return candidate
    return None


def _normalize_token(value: object) -> str:
    return "".join(character for character in str(value).strip().lower() if character.isalnum())


def _map_binary(series: pd.Series, role: str) -> pd.Series:
    if role == "choice":
        positive = {"1", "true", "trust", "a"}
        negative = {"0", "false", "safe", "nottrust", "donottrust", "b"}
    elif role == "outcome":
        positive = {"1", "true", "x", "cooperate", "cooperative", "cooperated"}
        negative = {"0", "false", "2", "y", "uncooperative", "notcooperate", "defect", "defected"}
    else:
        raise ValueError(f"Unknown binary role: {role}")

    mapped: list[int] = []
    unknown: set[str] = set()
    for value in series:
        token = _normalize_token(value)
        if token in positive:
            mapped.append(1)
        elif token in negative:
            mapped.append(0)
        else:
            unknown.add(str(value))
            mapped.append(-1)
    if unknown:
        raise ValueError(f"Unrecognized {role} values: {sorted(unknown)}")
    return pd.Series(mapped, index=series.index, dtype=np.int8)


def _apply_filters(frame: pd.DataFrame, filters: Sequence[str]) -> pd.DataFrame:
    filtered = frame
    for expression in filters:
        if "=" not in expression:
            raise ValueError(f"Filter must have COL=VALUE form: {expression!r}")
        column, value = expression.split("=", 1)
        if column not in filtered.columns:
            raise ValueError(f"Filter column {column!r} does not exist")
        filtered = filtered[filtered[column].astype(str) == value]
    if filtered.empty:
        raise ValueError("No rows remain after applying filters")
    return filtered.copy()


def load_trials(
    path: str | Path,
    *,
    id_cols: str | None = None,
    environment_col: str | None = None,
    encounter_col: str | None = None,
    choice_col: str | None = None,
    outcome_col: str | None = None,
    global_trial_col: str | None = None,
    filters: Sequence[str] = (),
) -> CanonicalTrials:
    source = pd.read_csv(path)
    source = _apply_filters(source, filters)

    if id_cols:
        resolved_ids = [item.strip() for item in id_cols.split(",") if item.strip()]
        missing = [column for column in resolved_ids if column not in source.columns]
        if missing:
            raise ValueError(f"ID columns do not exist: {missing}")
    else:
        id_column = _resolve_column(source.columns, None, ID_CANDIDATES, "agent ID")
        if id_column is None:
            raise ValueError(f"Could not infer an agent ID column from: {list(source.columns)}")
        resolved_ids = [id_column]
        if id_column == "llm_run_id" and "model_name" in source.columns:
            resolved_ids = ["model_name", "llm_run_id"]

    env = _resolve_column(source.columns, environment_col, ENV_CANDIDATES, "environment")
    encounter = _resolve_column(source.columns, encounter_col, ENCOUNTER_CANDIDATES, "encounter")
    choice = _resolve_column(source.columns, choice_col, CHOICE_CANDIDATES, "choice")
    outcome = _resolve_column(source.columns, outcome_col, OUTCOME_CANDIDATES, "outcome")
    global_trial = _resolve_column(source.columns, global_trial_col, GLOBAL_CANDIDATES, "global trial")
    missing_roles = [name for name, value in (("environment", env), ("encounter", encounter), ("choice", choice), ("outcome", outcome)) if value is None]
    if missing_roles:
        raise ValueError(f"Could not infer required columns for: {missing_roles}. Available columns: {list(source.columns)}")

    if source[resolved_ids + [env, encounter, choice, outcome]].isna().any().any():
        raise ValueError("Required input columns contain missing values")

    canonical = pd.DataFrame(index=source.index)
    canonical["agent_id"] = source[resolved_ids].astype(str).agg("::".join, axis=1)
    canonical["environment_id"] = source[env].astype(str)
    canonical["environment_encounter"] = pd.to_numeric(source[encounter], errors="raise").astype(int)
    canonical["choice"] = _map_binary(source[choice], "choice")
    canonical["outcome"] = _map_binary(source[outcome], "outcome")
    canonical["source_row"] = source.index.astype(int)
    if global_trial is not None:
        if source[global_trial].isna().any():
            raise ValueError("The global-trial column contains missing values")
        canonical["global_trial"] = pd.to_numeric(source[global_trial], errors="raise").astype(int)

    duplicates = canonical.duplicated(["agent_id", "environment_id", "environment_encounter"], keep=False)
    if duplicates.any():
        examples = canonical.loc[duplicates, ["agent_id", "environment_id", "environment_encounter"]].head().to_dict("records")
        raise ValueError(f"Duplicate agent/environment/encounter keys; examples: {examples}")
    if (canonical["environment_encounter"] < 1).any():
        raise ValueError("Environment encounters must be positive integers starting at 1")

    for (agent, environment), part in canonical.groupby(["agent_id", "environment_id"], sort=False):
        observed = sorted(part["environment_encounter"].tolist())
        expected = list(range(1, len(observed) + 1))
        if observed != expected:
            raise ValueError(f"Nonconsecutive encounters for agent={agent!r}, environment={environment!r}: {observed}")

    if "global_trial" in canonical:
        duplicates = canonical.duplicated(["agent_id", "global_trial"], keep=False)
        if duplicates.any():
            raise ValueError("Global-trial values must be unique within each agent")

    canonical = canonical.reset_index(drop=True)
    source_columns: dict[str, object] = {
        "id_cols": resolved_ids,
        "environment_col": env,
        "encounter_col": encounter,
        "choice_col": choice,
        "outcome_col": outcome,
        "global_trial_col": global_trial,
        "filters": list(filters),
    }
    return CanonicalTrials(canonical, source_columns)


def resolve_global_order(trials: CanonicalTrials, *, mode: str, seed: int, scope: str) -> CanonicalTrials:
    frame = trials.frame.copy()
    if mode == "observed":
        if "global_trial" not in frame:
            raise ValueError("Observed interleaving requested, but no global-trial column was found. Use --interleaving simulated or provide --global-trial-col.")
        ordered = frame.sort_values(["agent_id", "global_trial"]).reset_index(drop=True)
        return CanonicalTrials(ordered, {**trials.source_columns, "interleaving_mode": mode, "interleaving_scope": "observed"})
    if mode != "simulated":
        raise ValueError(f"Unknown interleaving mode: {mode}")
    if scope not in {"shared", "per-agent"}:
        raise ValueError("Interleaving scope must be 'shared' or 'per-agent'")

    agents = sorted(frame["agent_id"].unique())
    counts_by_agent = {
        agent: frame[frame["agent_id"] == agent].groupby("environment_id").size().sort_index().to_dict()
        for agent in agents
    }
    if scope == "shared" and any(counts_by_agent[agent] != counts_by_agent[agents[0]] for agent in agents[1:]):
        raise ValueError("A shared simulated interleaving requires identical environment counts for all agents")

    pieces: list[pd.DataFrame] = []
    shared_sequence: list[str] | None = None
    for index, agent in enumerate(agents):
        part = frame[frame["agent_id"] == agent].copy()
        if scope == "shared" and shared_sequence is not None:
            sequence = shared_sequence
        else:
            labels = [environment for environment, count in sorted(counts_by_agent[agent].items()) for _ in range(count)]
            rng = np.random.default_rng(seed if scope == "shared" else seed + index)
            sequence = list(np.asarray(labels, dtype=object)[rng.permutation(len(labels))])
            if scope == "shared":
                shared_sequence = sequence

        lookup = {
            environment: iter(
                part[part["environment_id"] == environment]
                .sort_values("environment_encounter")
                .index.tolist()
            )
            for environment in sorted(part["environment_id"].unique())
        }
        ordered_indices = [next(lookup[environment]) for environment in sequence]
        ordered = part.loc[ordered_indices].copy()
        ordered["global_trial"] = np.arange(1, len(ordered) + 1, dtype=int)
        pieces.append(ordered)

    resolved = pd.concat(pieces, ignore_index=True).sort_values(["agent_id", "global_trial"]).reset_index(drop=True)
    columns = {**trials.source_columns, "interleaving_mode": mode, "interleaving_scope": scope, "interleaving_seed": seed}
    return CanonicalTrials(resolved, columns)


def build_trial_matrices(trials: CanonicalTrials, *, chronological: bool) -> TrialMatrices:
    frame = trials.frame
    agents = sorted(frame["agent_id"].unique())
    environments = sorted(frame["environment_id"].unique())
    agent_index = {agent: index for index, agent in enumerate(agents)}
    environment_index = {environment: index for index, environment in enumerate(environments)}
    lengths = frame.groupby("agent_id").size()
    max_trials = int(lengths.max())
    n_agents = len(agents)

    group = np.zeros((n_agents, max_trials), dtype=np.int32)
    choice = np.zeros((n_agents, max_trials), dtype=np.int8)
    outcome = np.zeros((n_agents, max_trials), dtype=np.float64)
    mask = np.zeros((n_agents, max_trials), dtype=bool)
    for agent, part in frame.groupby("agent_id"):
        if chronological:
            if "global_trial" not in part:
                raise ValueError("Chronological matrices require resolved global_trial values")
            part = part.sort_values("global_trial")
        else:
            part = part.sort_values(["environment_id", "environment_encounter"])
        i = agent_index[agent]
        for t, row in enumerate(part.itertuples(index=False)):
            group[i, t] = environment_index[row.environment_id]
            choice[i, t] = row.choice
            outcome[i, t] = row.outcome
            mask[i, t] = True
    return TrialMatrices(agents, environments, group, choice, outcome, mask)


def agent_negative_log_likelihood(params: np.ndarray, frame: pd.DataFrame, *, p0: float, forgetting: bool) -> float:
    alpha, beta, bias = params[:3]
    phi = params[3] if forgetting else 0.0
    beliefs = {environment: p0 for environment in sorted(frame["environment_id"].unique())}
    nll = 0.0
    sort_columns = ["global_trial"] if forgetting else ["environment_id", "environment_encounter"]
    for row in frame.sort_values(sort_columns).itertuples(index=False):
        environment = row.environment_id
        eta = beta * (2.0 * beliefs[environment] - 1.0) + bias
        nll += np.logaddexp(0.0, eta) - row.choice * eta
        previous = beliefs[environment]
        if forgetting:
            for other in beliefs:
                if other != environment:
                    beliefs[other] += phi * (p0 - beliefs[other])
        beliefs[environment] = previous + alpha * (row.outcome - previous)
    return float(nll)


def write_run_metadata(
    path: str | Path,
    *,
    configuration: dict[str, object],
    data_path: str | Path,
    source_columns: dict[str, object],
    seed: int,
    extra: dict[str, object] | None = None,
) -> None:
    packages = ("numpy", "pandas", "scipy", "matplotlib")
    versions: dict[str, str] = {"python": sys.version}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not installed"
    metadata: dict[str, object] = {
        "resolved_configuration": configuration,
        "seed": seed,
        "dataset": str(Path(data_path).resolve()),
        "dataset_sha256": sha256_file(data_path),
        "source_columns": source_columns,
        "split_indices": None,
        "split_overlap_check": "not applicable: no train/validation/test split is used",
        "software_versions": versions,
        "hardware": {
            "machine": platform.machine(),
            "processor": platform.processor(),
            "platform": platform.platform(),
        },
        "environment": {key: os.environ.get(key) for key in ("PYTHONHASHSEED", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
        "determinism": "Fixed seed, CPU execution, one process/core, deterministic preprocessing; Bayesian sampling is reproducible for the recorded software stack.",
    }
    if extra:
        metadata.update(extra)
    Path(path).write_text(json.dumps(metadata, indent=2, sort_keys=True, default=str), encoding="utf-8")
