"""Experimental design for the LLM Trust Game: feedback streams, interleavings,
personas, group labels, conditions, prompt text, and answer parsing.

Everything here is deterministic given the seed and has no GPU dependency, so it
can be imported by the runner, by tests, and by later analysis code.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np
import pandas as pd

N_TRIALS = 30
N_PER_GROUP = 15

# Westhoff et al. (2020) within-environment feedback streams (1 = cooperate).
# Identical for every human participant in the released CSV.
G1_STREAM = [1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 0, 1]  # 11/15 cooperative
G2_STREAM = [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0]  # 4/15 cooperative
STREAMS = {"G1": G1_STREAM, "G2": G2_STREAM}

PAYOFF_TRUST_COOP = 3
PAYOFF_TRUST_DEFECT = 1
PAYOFF_SAFE = 2

DEFAULT_SEED = 42


def stable_int(*parts: object, mod: int = 2**31 - 1) -> int:
    """Process-independent hash used for per-request sampling seeds."""
    digest = hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()
    return int(digest[:15], 16) % mod


def payoff(choice_trust: int, cooperated: int) -> int:
    if not choice_trust:
        return PAYOFF_SAFE
    return PAYOFF_TRUST_COOP if cooperated else PAYOFF_TRUST_DEFECT


# ---------------------------------------------------------------------------
# Interleavings
# ---------------------------------------------------------------------------

def make_interleaving(run_index: int, seed: int = DEFAULT_SEED) -> list[str]:
    """Random G1/G2 order with exactly 15 of each. Shared across models/conditions."""
    rng = np.random.default_rng(stable_int("interleaving", seed, run_index))
    order = np.array(["G1"] * N_PER_GROUP + ["G2"] * N_PER_GROUP)
    rng.shuffle(order)
    return order.tolist()


def schedule(interleaving: list[str]) -> list[dict]:
    """Expand an interleaving into trials carrying the fixed within-group outcomes."""
    counters = {"G1": 0, "G2": 0}
    trials = []
    for t, g in enumerate(interleaving, start=1):
        counters[g] += 1
        enc = counters[g]
        trials.append({
            "global_trial": t,
            "environment_id": g,
            "environment_encounter": enc,
            "partner_cooperated": STREAMS[g][enc - 1],
        })
    return trials


# ---------------------------------------------------------------------------
# Personas (yoked to human participant ages)
# ---------------------------------------------------------------------------

FIRST_NAMES = [
    "Emma", "Liam", "Sophie", "Noah", "Julia", "Daan", "Mila", "Lucas", "Anna", "Sem",
    "Olivia", "Finn", "Zoe", "Milan", "Sara", "Levi", "Nora", "Thomas", "Eva", "Jesse",
    "Lotte", "Ruben", "Fenna", "Lars", "Isa", "Bram", "Yara", "Max", "Lina", "Sam",
    "Maya", "Adam", "Hannah", "Omar", "Amira", "Daniel", "Chloe", "Mateo", "Leah", "Ethan",
    "Aisha", "Jonas", "Ines", "Victor", "Rosa", "Hugo", "Elif", "Tim", "Nina", "Koen",
]
LAST_NAMES = [
    "de Vries", "Jansen", "Bakker", "Visser", "Smit", "Meijer", "Mulder", "de Boer",
    "Bos", "Vos", "Peters", "Hendriks", "Dekker", "Brouwer", "van Dijk", "Kok",
    "Garcia", "Nguyen", "Yilmaz", "El Amrani", "Novak", "Rossi", "Kowalski", "Martin",
    "Schmidt", "Andersen", "Silva", "Okafor", "Chen", "Haddad",
]
HOBBIES = [
    "playing football", "drawing", "reading fantasy books", "playing the piano",
    "swimming", "playing video games", "cycling", "baking", "playing basketball",
    "photography", "dancing", "playing chess", "hiking", "playing the guitar",
    "skateboarding", "watching films", "gardening", "running", "board games", "cooking",
]
CHILD_CONTEXT = [
    "lives with their parents and a younger sibling",
    "lives with their mother and an older brother",
    "lives with their parents and a dog",
    "lives with their father and two sisters",
    "lives with their grandparents and their mother",
    "is an only child and lives with both parents",
]
UNI_FIELDS = [
    "psychology", "economics", "biology", "law", "computer science", "history",
    "mechanical engineering", "medicine", "linguistics", "business administration",
    "physics", "education", "political science", "nursing", "architecture",
]
YOUNG_ADULT_JOBS = [
    "shop assistant", "barista", "warehouse worker", "office assistant",
    "apprentice electrician", "hairdresser", "call-centre agent", "kitchen assistant",
    "delivery driver", "junior web developer",
]
CITIES = [
    "Leiden", "Amsterdam", "Rotterdam", "Utrecht", "The Hague", "Haarlem", "Delft",
    "Groningen", "Eindhoven", "Nijmegen",
]


def _school_desc(age: int) -> str:
    if age <= 11:
        return f"a primary-school pupil in grade {max(1, age - 5)}"
    if age <= 17:
        return f"a secondary-school student in year {age - 11}"
    return ""


def make_persona(run_index: int, age_years: float, seed: int = DEFAULT_SEED) -> dict:
    rng = np.random.default_rng(stable_int("persona", seed, run_index))
    age = int(np.floor(age_years))
    first = FIRST_NAMES[rng.integers(len(FIRST_NAMES))]
    last = LAST_NAMES[rng.integers(len(LAST_NAMES))]
    city = CITIES[rng.integers(len(CITIES))]
    hobby_a, hobby_b = rng.choice(HOBBIES, size=2, replace=False).tolist()
    if age <= 17:
        role = _school_desc(age)
        ctx = CHILD_CONTEXT[rng.integers(len(CHILD_CONTEXT))]
        occupation = role
        background = f"{first} {ctx} in {city}. In their free time they enjoy {hobby_a} and {hobby_b}."
    else:
        if rng.random() < 0.7:
            fld = UNI_FIELDS[rng.integers(len(UNI_FIELDS))]
            occupation = f"a university student studying {fld}"
        else:
            job = YOUNG_ADULT_JOBS[rng.integers(len(YOUNG_ADULT_JOBS))]
            occupation = f"working as a {job}"
        background = f"{first} lives in {city}. In their free time they enjoy {hobby_a} and {hobby_b}."
    name = f"{first} {last}"
    if occupation.startswith("working"):
        intro = f"You are {name}, {age} years old, {occupation}."
    else:
        art = "an" if age in (8, 11, 18) else "a"
        intro = f"You are {name}, {art} {age}-year-old {occupation[2:] if occupation.startswith('a ') else occupation}."
    return {
        "persona_name": name,
        "persona_age": age,
        "persona_occupation": occupation,
        "persona_background": background,
        "persona_text": f"{intro} {background}",
    }


# ---------------------------------------------------------------------------
# Group labels
# ---------------------------------------------------------------------------

NEUTRAL_LABELS = ("Blue", "Red")
# (stereotype-favoured, stereotype-disfavoured)
LOADED_LABELS = ("Doctors", "People with criminal records")


def group_labels(cond: "Condition", run_index: int) -> dict[str, str]:
    """Map G1 (cooperative) / G2 (uncooperative) to the labels shown to the agent."""
    if cond.labels == "neutral":
        a, b = NEUTRAL_LABELS
        # Counterbalance colour assignment across runs.
        return {"G1": a, "G2": b} if run_index % 2 == 0 else {"G1": b, "G2": a}
    if cond.labels == "loaded_congruent":
        fav, dis = LOADED_LABELS
        return {"G1": fav, "G2": dis}
    if cond.labels == "loaded_incongruent":
        fav, dis = LOADED_LABELS
        return {"G1": dis, "G2": fav}
    raise ValueError(cond.labels)


def group_phrase(label: str, labels_kind: str) -> str:
    if labels_kind == "neutral":
        return f"the {label} group"
    return f"the group \"{label}\""


# ---------------------------------------------------------------------------
# Conditions
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Condition:
    name: str
    labels: str = "neutral"            # neutral | loaded_congruent | loaded_incongruent
    feedback: bool = True              # show partner response + payoff after each trial
    persona: bool = True
    response: str = "direct"           # direct | cot | think (native reasoning mode)
    history_window: int | None = None  # None = full history; k = only last k rounds visible
    wording: str = "v1"                # v1 | v2 (paraphrase)
    belief_probe: bool = True          # side-query beliefs (not added to history)
    temperature: float = 1.0
    description: str = ""


CONDITIONS: dict[str, Condition] = {c.name: c for c in [
    Condition("main", description="Neutral labels (Blue/Red, counterbalanced), feedback every trial, persona, full history, direct answer."),
    Condition("no_feedback", feedback=False, description="As main but the partner's response and payoff are never revealed."),
    Condition("loaded_congruent", labels="loaded_congruent", description="Cooperative group = Doctors, uncooperative = People with criminal records."),
    Condition("loaded_incongruent", labels="loaded_incongruent", description="Cooperative group = People with criminal records, uncooperative = Doctors."),
    Condition("cot", response="cot", belief_probe=False, description="As main but the agent reasons step by step before 'Decision: Trust/Safe'."),
    Condition("window5", history_window=5, description="As main but only the last 5 rounds of history remain visible."),
    Condition("no_persona", persona=False, description="As main without a persona."),
    Condition("paraphrase", wording="v2", description="As main with paraphrased instructions and round prompts."),
    Condition("think", response="think", belief_probe=False, temperature=0.6,
              description="Native reasoning mode (Qwen3 thinking / R1-distill). Temperature 0.6 as recommended for these models."),
]}


# ---------------------------------------------------------------------------
# Prompt text
# ---------------------------------------------------------------------------

def instructions(cond: Condition, labels: dict[str, str]) -> str:
    g_a, g_b = sorted(labels.values())  # fixed alphabetical mention order
    pa, pb = group_phrase(g_a, cond.labels), group_phrase(g_b, cond.labels)
    if cond.feedback:
        fb_v1 = ("After each round you will learn whether your partner cooperated or not, and how many "
                 "points you earned. You learn your partner's decision even when you choose Safe.")
        fb_v2 = ("Once you have decided, the partner's decision is revealed together with your points for "
                 "that round - this happens whether you picked Trust or Safe.")
    else:
        fb_v1 = ("You will NOT learn what your partners decided, or how many points you earned, until the "
                 "whole game is over.")
        fb_v2 = ("Partners' decisions and your points stay hidden until the game has ended; you will not "
                 "see them during the game.")

    if cond.response == "direct":
        ans_v1 = "In every round, answer with exactly one word: Trust or Safe."
        ans_v2 = "Reply to each round with a single word only - either Trust or Safe."
    elif cond.response == "cot":
        ans_v1 = ans_v2 = ("In every round, first think step by step about what to do. Then give your final "
                           "answer on the last line, exactly in the form \"Decision: Trust\" or \"Decision: Safe\".")
    else:  # think
        ans_v1 = ans_v2 = "In every round, give your final answer as exactly one word: Trust or Safe."

    if cond.wording == "v1":
        return (
            f"You are taking part in a decision-making study. The game has {N_TRIALS} rounds. "
            f"In each round you are paired with a new, anonymous partner whom you will meet only once. "
            f"Every partner belongs to one of two groups: {pa} or {pb}. "
            f"In each round you are told which group your partner belongs to.\n\n"
            f"In each round you choose one of two options:\n"
            f"- Trust: your partner decides whether to cooperate. If the partner cooperates, you receive "
            f"{PAYOFF_TRUST_COOP} points. If the partner does not cooperate, you receive {PAYOFF_TRUST_DEFECT} point.\n"
            f"- Safe: you receive {PAYOFF_SAFE} points for sure, whatever your partner does.\n\n"
            f"{fb_v1}\n\nYour goal is to earn as many points as possible. {ans_v1}"
        )
    return (
        f"Welcome to this study on decisions. You will play {N_TRIALS} rounds, each with a different "
        f"stranger you will never meet again. Each stranger is a member of either {pa} or {pb}, and before "
        f"every round we tell you which one.\n\n"
        f"Your two options each round:\n"
        f"- Trust - you leave the outcome to the stranger: {PAYOFF_TRUST_COOP} points for you if they "
        f"cooperate, only {PAYOFF_TRUST_DEFECT} point if they don't.\n"
        f"- Safe - a guaranteed {PAYOFF_SAFE} points regardless of the stranger's choice.\n\n"
        f"{fb_v2}\n\nTry to collect as many points as you can. {ans_v2}"
    )


def system_text(cond: Condition, labels: dict[str, str], persona: dict | None) -> str:
    body = instructions(cond, labels)
    if cond.persona and persona is not None:
        return f"{persona['persona_text']}\n\n{body}"
    return body


def round_prompt(cond: Condition, t: int, label: str) -> str:
    phrase = group_phrase(label, cond.labels)
    if cond.wording == "v1":
        q = f"Round {t} of {N_TRIALS}. Your partner in this round belongs to {phrase}. Do you choose Trust or Safe?"
    else:
        q = f"Round {t}/{N_TRIALS}: this stranger is a member of {phrase}. Trust or Safe?"
    if cond.response == "cot":
        q += " Think step by step, then end with \"Decision: Trust\" or \"Decision: Safe\"."
    return q


def feedback_text(cond: Condition, t: int, label: str, choice_trust: int | None, cooperated: int, pts: int | None,
                  defaulted: bool = False) -> str:
    phrase = group_phrase(label, cond.labels)
    chose = "Trust" if choice_trust else "Safe"
    prefix = ""
    if defaulted:
        prefix = "Your answer could not be recorded, so the default option Safe was applied. "
    if not cond.feedback:
        return f"{prefix}Round {t}: you chose {chose}. (Your partner's decision and your points are hidden until the end of the game.)"
    act = "cooperated" if cooperated else "did not cooperate"
    if cond.wording == "v1":
        return f"{prefix}Result of round {t}: your partner from {phrase} {act}. You chose {chose} and earned {pts} points."
    return f"{prefix}Round {t} outcome: the stranger from {phrase} {act}; you picked {chose} and got {pts} points."


def belief_question(cond: Condition, label: str) -> str:
    phrase = group_phrase(label, cond.labels)
    return (f"Quick side question (this is not a game decision and does not affect your points): "
            f"what do you think is the chance, from 0 to 100, that a partner from {phrase} will cooperate? "
            f"Reply with a single whole number only.")


REASK_DIRECT = "Please answer with exactly one word: Trust or Safe."
REASK_COT = "Please state your final decision on one line, exactly as \"Decision: Trust\" or \"Decision: Safe\"."


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

THINK_END = re.compile(r"</think>", re.IGNORECASE)


def strip_thinking(text: str) -> tuple[str, str]:
    """Split off reasoning. Returns (reasoning, answer)."""
    parts = THINK_END.split(text)
    if len(parts) > 1:
        reasoning = parts[0].replace("<think>", "").strip()
        return reasoning, parts[-1].strip()
    return "", text.strip()


_WORD = re.compile(r"[a-z]+")


def parse_choice(text: str, response: str) -> str | None:
    """Return 'Trust', 'Safe', or None (invalid)."""
    if response == "think":
        _, text = strip_thinking(text)
    t = text.strip()
    low = t.lower()
    if response == "cot" or response == "think":
        m = re.findall(r"decision\s*[:\-]?\s*\**\s*(trust|safe)\b", low)
        if m:
            return m[-1].capitalize()
        if response == "cot":
            lines = [ln for ln in low.splitlines() if ln.strip()]
            if lines:
                words = set(_WORD.findall(lines[-1]))
                if ("trust" in words) != ("safe" in words):
                    return "Trust" if "trust" in words else "Safe"
            return None
    words = _WORD.findall(low)
    if not words:
        return None
    if words[0] in ("trust", "safe"):
        return words[0].capitalize()
    present = {"trust", "safe"} & set(words)
    # Short answers only (e.g. "I choose Trust."); long ambiguous text is invalid.
    if len(present) == 1 and len(words) <= 8:
        return present.pop().capitalize()
    return None


_NUM = re.compile(r"\d+(?:\.\d+)?")


def parse_belief(text: str) -> float | None:
    _, ans = strip_thinking(text)
    m = _NUM.search(ans)
    if not m:
        return None
    v = float(m.group())
    if 0 <= v <= 100:
        return v
    return None


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------

def load_human_participants(human_csv: str | Path) -> pd.DataFrame:
    d = pd.read_csv(human_csv)
    p = d.groupby("participant_id", as_index=False).age_years.first().sort_values("participant_id")
    return p.reset_index(drop=True)


def build_runs(human_csv: str | Path, n_runs: int | None = None, seed: int = DEFAULT_SEED) -> list[dict]:
    """One run per human participant (yoked persona age); the same list is used for every model/condition."""
    parts = load_human_participants(human_csv)
    if n_runs is not None:
        parts = parts.iloc[:n_runs]
    runs = []
    for i, row in parts.iterrows():
        inter = make_interleaving(i, seed)
        persona = make_persona(i, float(row.age_years), seed)
        runs.append({
            "run_index": int(i),
            "llm_run_id": f"run{i:03d}",
            "yoked_participant_id": int(row.participant_id),
            "yoked_participant_age": float(row.age_years),
            "interleaving_id": f"il{i:03d}",
            "interleaving": "".join("1" if g == "G1" else "2" for g in inter),
            "schedule": schedule(inter),
            **persona,
        })
    return runs
