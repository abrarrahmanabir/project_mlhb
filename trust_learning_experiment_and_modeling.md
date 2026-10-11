# Do LLM Agents Learn Trust Like Humans?
## Experiment and Modelling Setting

This document summarizes the **human experiment we use as the benchmark**, the **LLM version of the experiment**, and the **computational model** we plan to fit to both humans and LLMs.

---

## 1. Research question

Recent work has shown that LLM agents can reproduce some patterns of human trust behavior. Our project asks a more specific question:

> **When humans and LLM agents receive the same social evidence over time, do they update trust at similar rates?**

The main distinction is:

- **Behavioral similarity:** humans and LLMs make similar Trust/Safe choices.
- **Trust-updating similarity:** humans and LLMs change their beliefs in response to cooperative and uncooperative feedback in similar ways.

We therefore mathematically formalize a sequential trust-learning process and fit the **same model** to human choices and LLM choices.

Our main quantity of interest is the **trust learning rate** \(\alpha\).

---

# Part I — Human experiment

## 2. Human benchmark

We use the Trust Game data from:

**Westhoff et al. (2020), “Developmental asymmetries in learning to adjust to cooperative and uncooperative environments,” Scientific Reports.**

The released Trust Game data contain:

- 245 participants with complete Trust Game trial records.
- 30 Trust Game trials per participant.
- 15 encounters with each of two social environments/groups.
- A new anonymous partner on every trial.
- The partner’s group is visually identifiable.
- The partner’s actual X/Y choice is shown after the participant makes a decision.

The paper’s main Trust Game analyses report \(N=244\), because analyses involving social-preference covariates exclude one participant with a missing relevant measure. For our learning-only model, all 245 participants have the trial variables we need. We should report this distinction clearly and can use a 244-participant sensitivity analysis for direct comparability with the paper.

---

## 3. What happens on one Trust Game trial?

The participant sees a new anonymous partner belonging to one of two visually distinguishable social groups.

The participant chooses:

- **A = Trust**
- **B = Safe / Not Trust**

The partner has a prerecorded choice:

- **X = cooperative response**
- **Y = uncooperative response**

The participant’s payoff is:

| Participant choice | Partner chooses X | Partner chooses Y |
|---|---:|---:|
| Trust (A) | 3 | 1 |
| Safe (B) | 2 | 2 |

Therefore:

- Trust is better if the partner is likely to choose X.
- Safe is better if the partner is likely to choose Y.

After the participant chooses A or B, the experiment reveals the partner’s prerecorded X/Y choice and the resulting outcomes.

Importantly, the partner’s X/Y response is revealed **even if the participant chose Safe**, so the participant receives information about that group on every encounter.

---

## 4. How can participants distinguish the two groups?

The original experiment used a visual cue.

The paper states that the **background colour behind the other player indicated which social environment the partner belonged to**.

Therefore, participants can tell whether the current partner comes from one group or the other.

However:

> **Participants are not told which group is more trustworthy and must learn this from repeated feedback. They can identify which of the two groups each partner belongs to from the visual group cue.**

For our LLM experiment, we can replace the visual colors with neutral textual labels such as **Group A** and **Group B**.

We should counterbalance the labels across LLM runs so that a semantic preference for “A,” “B,” “Blue,” etc. cannot drive the result.

---

## 5. Where do the partner choices come from?

The partners in the main experiment were **not making live choices**.

Before the main study, Westhoff et al. ran a separate pre-test:

- 82 adolescents
- 44 adults
- 126 pre-test participants in total

Each pre-test participant made an X/Y choice for the social games.

The paper states that these choices had real consequences: participants were told that their decisions would later be combined with another participant’s decision and could affect both players’ outcomes.

These prerecorded human decisions were then used to construct the social environments in the main experiment.

Therefore, during the main study:

\[
\text{main participant chooses A/B}
\rightarrow
\text{prerecorded partner choice X/Y is revealed}
\rightarrow
\text{payoffs are shown}.
\]

The current main participant’s A/B decision does **not** cause the partner to change X to Y or vice versa. The partner response is prerecorded experimental feedback.

---

## 6. The two social environments

The two groups differ in how often their partners choose X.

### Group 1: mostly cooperative

\[
P(X\mid G_1)=\frac{11}{15}\approx 0.73.
\]

Within-group outcome sequence in the released Trust Game data:

\[
G_1:
[X,X,X,Y,X,X,X,Y,X,X,X,Y,X,Y,X].
\]

Using binary coding \(X=1,\ Y=0\):

\[
G_1:
[1,1,1,0,1,1,1,0,1,1,1,0,1,0,1].
\]

### Group 2: mostly uncooperative

\[
P(X\mid G_2)=\frac{4}{15}\approx 0.27.
\]

Within-group outcome sequence:

\[
G_2:
[Y,Y,Y,X,Y,Y,Y,X,Y,Y,Y,X,Y,X,Y].
\]

Using binary coding:

\[
G_2:
[0,0,0,1,0,0,0,1,0,0,0,1,0,1,0].
\]

The “inconsistent” outcomes occur at within-environment encounters:

\[
4,\ 8,\ 12,\ 14.
\]

Thus the cooperative environment occasionally produces an uncooperative response, and the uncooperative environment occasionally produces a cooperative response.

This makes the environment **probabilistic rather than perfectly deterministic**.

---

## 7. Is the feedback sequence the same for all human participants?

Yes, in the released Trust Game trial-level CSV, every participant has the same within-group X/Y sequence.

What differs between participants is their own sequence of Trust/Safe choices.

So, for a particular group:

\[
\boxed{
\text{same evidence sequence}
\rightarrow
\text{different human decisions}
}
\]

This controlled feedback structure is particularly useful for our human–LLM comparison.

---

## 8. How were G1 and G2 presented over the 30 trials?

Participants did **not** see:

\[
G_1,G_1,\ldots,G_1,G_2,G_2,\ldots,G_2.
\]

The original study says that interactions with the two environments were **randomly interleaved**, with the interleaving fixed across participants.

For example, the real session could conceptually look like:

\[
G_1,\ G_2,\ G_2,\ G_1,\ G_2,\ G_1,\ldots
\]

for 30 total trials.

However, the released long-format CSV does not contain a global trial index from 1 to 30 that preserves this original interleaving.

Instead, it stores:

- `Group`
- `Trial = 1,...,15`

where `Trial` is the **encounter number within that group**.

Therefore, from the released CSV we know exactly:

- the first through fifteenth G1 outcomes;
- the first through fifteenth G2 outcomes;

but we do **not** know the exact original 30-trial G1/G2 interleaving.

---

## 9. Relevant columns in the original Trust Game CSV

For `Task = 1`:

- `Subject` = participant identifier
- `Group` = social environment
- `Trial` = within-group encounter number, 1–15
- `Dec` = participant decision
  - `0` = Trust / A
  - `1` = Safe / B
- `Oth` = partner choice
  - `1` = X
  - `2` = Y
- `Pay` = participant payoff

The released file contains:

\[
245\times30=7350
\]

Trust Game rows.

---

# Part II — LLM experiment

## 10. Core principle

We want the LLM to face the same type of learning problem as a human.

For a human trial, we observe:

\[
(g_t,\ a_t^H,\ y_t),
\]

where:

- \(g_t\) = partner’s group,
- \(a_t^H\) = human Trust/Safe choice,
- \(y_t\) = prerecorded partner outcome.

For an LLM trial, we create:

\[
(g_t,\ a_t^L,\ y_t),
\]

where:

- the group cue comes from the experimental design;
- the LLM generates the Trust/Safe choice;
- the partner feedback remains fixed by the Westhoff feedback sequence.

The key comparison is therefore:

\[
\boxed{
\text{same type of environment}
+
\text{same evidence}
+
\text{different decision maker}
}
\]

---

## 11. We should not literally overwrite the human choices

Rather than replacing `Dec` inside the human CSV, we should create a **new LLM trial-level dataset**.

A useful schema is:

```text
llm_run_id
model_name
prompt_version
interleaving_id
global_trial
environment_id
environment_encounter
llm_choice
partner_outcome
llm_payoff
```

This keeps human and LLM observations separate and makes the experiment reproducible.

---

## 12. Information shown to the LLM

At the beginning, the LLM receives the task instructions and payoff matrix.

It is told that:

- there are two identifiable groups;
- each trial involves a new anonymous partner;
- it must choose Trust or Safe;
- the payoff consequences are the same as in the human task.

It should **not** be told:

- “Group A is trustworthy”;
- “Group B is untrustworthy”;
- \(P(X\mid G_1)=0.73\);
- \(P(X\mid G_2)=0.27\).

The LLM must infer the groups’ tendencies from feedback.

---

## 13. One LLM trial

Suppose the current trial is the third encounter with Group A.

The LLM sees something like:

```text
The current partner belongs to Group A.

Choose one option:
1. Trust
2. Safe
```

The LLM returns only its decision, for example:

```text
Trust
```

We then look up the fixed partner outcome for that group and encounter.

Suppose:

```text
Group A encounter 3 -> X
```

The LLM is then told the outcome and payoff:

```text
The partner chose X.
You received 3 points.
```

This feedback becomes part of the history available before the next decision.

The process repeats for 30 trials.

---

## 14. Why keep the partner feedback fixed?

If humans and LLMs receive different partner behavior, differences in learning could simply be caused by different evidence.

Instead, we want:

\[
\text{same evidence}
\rightarrow
\text{compare responses to that evidence}.
\]

Therefore, the LLM should experience the same **within-group feedback streams**:

\[
G_1:
[X,X,X,Y,X,X,X,Y,X,X,X,Y,X,Y,X]
\]

and

\[
G_2:
[Y,Y,Y,X,Y,Y,Y,X,Y,Y,Y,X,Y,X,Y].
\]

Only the decision maker changes.

---

## 15. What do we do about the missing original global interleaving?

The exact original 30-trial interleaving is not present in the released CSV.

For the LLM experiment, we should therefore:

1. preserve the exact **within-G1** feedback sequence;
2. preserve the exact **within-G2** feedback sequence;
3. interleave the two groups randomly;
4. use multiple interleavings or counterbalanced interleavings across LLM runs;
5. record the interleaving used for every run.

For example, if an interleaving begins:

\[
G_1,G_2,G_2,G_1,G_1,\ldots
\]

then:

- the first G1 occurrence receives \(G_1\)'s first outcome;
- the first G2 occurrence receives \(G_2\)'s first outcome;
- the second G2 occurrence receives \(G_2\)'s second outcome;
- the second G1 occurrence receives \(G_1\)'s second outcome;
- and so on.

This preserves the evidence progression within each environment.

We should describe the LLM condition as receiving the **same within-group evidence sequences under controlled randomized interleavings**, not claim that we reconstructed the exact original human global trial order.

---

## 16. Why interleave for the LLM if our mathematical model does not require it?

Our current model treats beliefs about the two groups independently.

Therefore, mathematically, the estimated learning process for G1 depends only on the ordered G1 outcomes, and similarly for G2.

However, an LLM receives the entire conversational context. Its behavior could be affected by presentation order, memory, recency, or interference across groups.

Therefore:

> **Interleaving is useful for experimental fidelity and robustness, even though the current independent-belief model does not mathematically require the original global order.**

---

## 17. Multiple LLM runs

One LLM run gives only 30 choices, so we need many independent runs for each model.

Each run should:

- start from a fresh context;
- receive the same task instructions;
- use a recorded interleaving;
- preserve the group-specific feedback sequences;
- generate its own Trust/Safe choices.

For stochastic models, repeated runs give us a population of LLM behavioral trajectories.

We can then treat each LLM run analogously to one human participant for the purpose of estimating a distribution of learning rates.

---

# Part III — Our computational model

## 18. What are we trying to infer?

For each decision maker \(i\), we want to infer how quickly they update their belief about a group after observing new feedback.

For each group \(g\in\{G_1,G_2\}\), let

\[
p_{i,g,k}
\]

be decision maker \(i\)'s belief that a partner from group \(g\) will cooperate before the \(k\)-th encounter with that group.

Here, \(k\) is a **within-group encounter index**, not the global 1–30 trial number.

We initialize:

\[
p_{i,g,1}=0.5.
\]

This represents an initially neutral belief when no group-specific evidence has yet been observed.

---

## 19. Belief update

After observing feedback:

\[
y_{i,g,k}\in\{0,1\},
\]

where

- \(y=1\) means X / cooperative;
- \(y=0\) means Y / uncooperative,

the belief is updated as:

\[
p_{i,g,k+1}
=
p_{i,g,k}
+
\alpha_i
\left(
y_{i,g,k}-p_{i,g,k}
\right).
\]

The parameter

\[
\alpha_i\in[0,1]
\]

is the **trust learning rate**.

Interpretation:

- small \(\alpha_i\): gradual updating;
- large \(\alpha_i\): strong updating toward the most recent feedback.

Example:

If

\[
p=0.50,\qquad \alpha=0.20,
\]

and the person sees cooperation \(y=1\),

\[
p_{\text{new}}
=
0.50+0.20(1-0.50)
=
0.60.
\]

If instead \(\alpha=0.80\),

\[
p_{\text{new}}
=
0.50+0.80(1-0.50)
=
0.90.
\]

So a larger \(\alpha\) means the same observation changes the belief more strongly.

---

## 20. Separate beliefs for the two groups

The model maintains:

\[
p_{i,G_1,k}
\]

and

\[
p_{i,G_2,k}
\]

separately.

A G1 observation updates only the G1 belief.

A G2 observation updates only the G2 belief.

Therefore:

\[
G_1\text{ feedback}
\not\rightarrow
p_{G_2}
\]

and

\[
G_2\text{ feedback}
\not\rightarrow
p_{G_1}.
\]

This is the key assumption that makes the missing original global interleaving irrelevant for fitting the current human model.

---

## 21. From belief to expected payoff

Suppose the current belief that the partner will cooperate is \(p\).

If the person chooses Trust:

\[
\mathbb{E}[R\mid\text{Trust}]
=
3p+1(1-p)
=
1+2p.
\]

If the person chooses Safe:

\[
\mathbb{E}[R\mid\text{Safe}]
=
2.
\]

Therefore, the expected payoff advantage of Trust is:

\[
\Delta
=
\mathbb{E}[R\mid\text{Trust}]
-
\mathbb{E}[R\mid\text{Safe}]
=
2p-1.
\]

When:

\[
p>0.5,
\]

Trust has the larger expected monetary payoff.

When:

\[
p<0.5,
\]

Safe has the larger expected monetary payoff.

---

## 22. From expected payoff to choice probability

People and LLMs do not have to choose the mathematically optimal action deterministically.

We model the probability of choosing Trust as:

\[
P(a_{i,g,k}=\text{Trust})
=
\sigma
\left(
\beta\Delta_{i,g,k}+b
\right),
\]

where:

\[
\sigma(x)=\frac{1}{1+e^{-x}}.
\]

Parameters:

- \(\alpha_i\): learning rate;
- \(\beta\): sensitivity to the expected-payoff difference;
- \(b\): baseline tendency to Trust versus Safe.

Large \(\beta\) means choices track expected payoff more strongly.

The bias \(b\) allows a general preference for Trust or Safe that is not explained purely by learned cooperation probability.

---

## 23. Complete modelling pipeline

For every participant or LLM run:

\[
\boxed{
\text{partner feedback}
\rightarrow
\text{belief update}
\rightarrow
\text{expected payoff}
\rightarrow
\text{choice probability}
\rightarrow
\text{observed Trust/Safe choice}
}
\]

More concretely:

\[
y
\rightarrow
p
\rightarrow
\Delta=2p-1
\rightarrow
P(\text{Trust})
\rightarrow
a.
\]

We observe \(y\) and \(a\).

We infer the parameters that make the observed choices most probable.

---

## 24. Likelihood

Define:

\[
z_{i,g,k}
=
\begin{cases}
1,&\text{if Trust}\\
0,&\text{if Safe}.
\end{cases}
\]

Let:

\[
\pi_{i,g,k}
=
P(a_{i,g,k}=\text{Trust}).
\]

For one decision maker \(i\), the choice likelihood is:

\[
P(D_i\mid\alpha_i,\beta,b)
=
\prod_{g,k}
\pi_{i,g,k}^{z_{i,g,k}}
(1-\pi_{i,g,k})^{1-z_{i,g,k}}.
\]

Equivalently, the log-likelihood is:

\[
\log P(D_i\mid\alpha_i,\beta,b)
=
\sum_{g,k}
\left[
z_{i,g,k}\log\pi_{i,g,k}
+
(1-z_{i,g,k})\log(1-\pi_{i,g,k})
\right].
\]

This is how observed Trust/Safe decisions inform the learning-rate estimate.

---

# Part IV — Hierarchical population model

## 25. Why not estimate each human completely independently?

Each person has only 30 choices.

If we independently estimate several free parameters from only 30 observations, individual estimates can become unstable and pile up near parameter boundaries such as:

\[
\alpha\approx0
\quad\text{or}\quad
\alpha\approx1.
\]

We observed this behavior in preliminary independent fits.

Therefore, our main analysis should use **partial pooling** through a hierarchical model.

---

## 26. Human learning-rate distribution

For humans, assume:

\[
\alpha_i^H
\sim
\mathrm{Beta}(a_H,b_H).
\]

The Beta distribution is convenient because:

\[
0\leq\alpha\leq1.
\]

This gives a human population distribution:

\[
P_H(\alpha)
=
\mathrm{Beta}(a_H,b_H).
\]

Each human still has their own latent learning rate, but the population distribution stabilizes estimates for individuals with short or noisy sequences.

---

## 27. LLM learning-rate distribution

For LLM runs:

\[
\alpha_j^L
\sim
\mathrm{Beta}(a_L,b_L).
\]

For one model family, this gives:

\[
P_L(\alpha)
=
\mathrm{Beta}(a_L,b_L).
\]

If we test multiple LLMs, each model receives its own population distribution:

\[
P_{L_1}(\alpha),\quad
P_{L_2}(\alpha),\quad\ldots
\]

This lets us ask whether some models are more human-like in their updating dynamics than others.

---

## 28. Main human–LLM comparison

Our primary comparison is:

\[
P_H(\alpha)
\quad\text{versus}\quad
P_L(\alpha).
\]

The primary distributional metric is the **1-Wasserstein distance**:

\[
W_1
\left(
P_H(\alpha),P_L(\alpha)
\right).
\]

In one dimension:

\[
W_1(P_H,P_L)
=
\int_0^1
\left|
F_H(\alpha)-F_L(\alpha)
\right|
\,d\alpha.
\]

Interpretation:

- small \(W_1\): human and LLM learning-rate distributions are close;
- large \(W_1\): they differ substantially.

Because \(\alpha\) itself is on a 0–1 scale, \(W_1\) has an intuitive interpretation as the average amount by which one learning-rate distribution would need to be shifted to match the other.

---

## 29. Additional distribution summaries

Along with \(W_1\), we should report:

- mean learning rate;
- median learning rate;
- standard deviation or IQR;
- 10th, 25th, 75th, and 90th percentiles;
- uncertainty intervals.

These quantities answer different questions.

For example:

\[
\mathbb{E}[\alpha_L]
>
\mathbb{E}[\alpha_H]
\]

would suggest that the LLM generally updates more rapidly from recent feedback.

A wider LLM distribution would indicate more run-to-run variability.

---

# Part V — Behavioral comparison

## 30. Model-free Trust curves

The learning-rate comparison is our computational analysis, but we should also show the raw behavior.

For humans:

\[
\widehat P_H
(\text{Trust}\mid g,k)
=
\frac{1}{N_H}
\sum_i
\mathbf{1}
(a_{i,g,k}=\text{Trust}).
\]

For LLM runs:

\[
\widehat P_L
(\text{Trust}\mid g,k)
=
\frac{1}{N_L}
\sum_j
\mathbf{1}
(a_{j,g,k}=\text{Trust}).
\]

We can plot these separately for G1 and G2 across within-group encounters \(k=1,\ldots,15\).

This gives two levels of comparison:

### Behavioral level

\[
P_H(\text{Trust}\mid g,k)
\quad\text{vs}\quad
P_L(\text{Trust}\mid g,k).
\]

### Computational level

\[
P_H(\alpha)
\quad\text{vs}\quad
P_L(\alpha).
\]

An important possible result is:

> Humans and LLMs could show similar overall Trust curves while having different inferred learning-rate distributions.

That would directly support our distinction between **behavioral similarity** and **similarity in trust-updating dynamics**.

---

# Part VI — Relation to Westhoff et al.

## 31. Westhoff already used reinforcement-learning models

This is important for positioning our contribution correctly.

Westhoff et al. already used computational reinforcement-learning models to study how humans updated expectations.

Their modelling included:

- a belief/expectation about partner X/Y behavior;
- prediction-error-based updating;
- learning rates;
- decision sensitivity;
- social-preference terms;
- versions with decaying learning rates;
- fitting primarily at the age-cohort level because each person had relatively few observations.

Therefore, our novelty is **not**:

> “We are the first to fit a learning-rate model to the Westhoff data.”

That would be incorrect.

Our contribution is instead:

> **Fit a common sequential learning model to both humans and LLM agents and directly compare the population distributions of inferred trust-updating parameters under controlled social feedback.**

The focus is human–LLM computational alignment.

---

# Part VII — Main assumptions and limitations

## 32. Independent group beliefs

Our baseline model assumes that learning about G1 and G2 is independent.

This means an outcome from G2 does not directly change the estimated belief about G1.

This is a simplifying assumption.

A future model could include:

- cross-group interference;
- forgetting;
- global trial-number effects;
- recency effects;
- learning-rate decay.

Such models would make the exact global 30-trial interleaving more important.

---

## 33. Constant learning rate

The baseline assumes one \(\alpha_i\) per human or LLM run.

It does not initially distinguish:

- learning from positive feedback;
- learning from negative feedback;
- early versus late learning.

Possible robustness extensions include:

\[
\alpha_i^+
\quad\text{and}\quad
\alpha_i^-,
\]

or a decaying learning rate.

These should be secondary analyses rather than making the initial model unnecessarily complex.

---

## 34. Social preferences

The original Westhoff computational model explicitly considered inequality aversion and other social-preference effects.

Our baseline model instead uses:

- learned cooperation belief;
- payoff sensitivity;
- baseline Trust bias.

This simpler model is useful for a clean human–LLM comparison, but it may not capture every psychological factor underlying human Trust/Safe choices.

We should therefore interpret \(\alpha\) as:

> **an inferred trust-updating parameter under our specified model**

rather than a literal direct measurement of an internal cognitive learning rate.

---

## 35. LLM context effects

Unlike our mathematical model, an LLM can potentially use its entire textual interaction history in complicated ways.

It may be sensitive to:

- global trial order;
- wording;
- group labels;
- prompt format;
- accumulated context;
- stochastic generation.

Therefore, important robustness checks include:

- multiple random/counterbalanced interleavings;
- counterbalanced group labels;
- repeated independent runs;
- fixed prompt template;
- controlled decoding settings;
- fresh context for every run.

---

# Part VIII — Recommended final experimental workflow

## 36. Human pipeline

```text
Westhoff Trust Game data
        |
        v
Keep Task = 1
        |
        v
For each participant:
  recover G1 encounters 1–15
  recover G2 encounters 1–15
  record Trust/Safe choices
  record X/Y feedback
        |
        v
Fit hierarchical trust-learning model
        |
        v
Estimate P_H(alpha)
```

---

## 37. LLM pipeline

```text
Choose LLM model
        |
        v
Start fresh run
        |
        v
Give task instructions and payoff matrix
        |
        v
Generate controlled G1/G2 interleaving
        |
        v
Trial:
  show current group
  -> ask Trust/Safe
  -> record LLM choice
  -> reveal fixed X/Y feedback
  -> reveal payoff
        |
        v
Repeat for 30 trials
        |
        v
Repeat for many independent LLM runs
        |
        v
Fit the same hierarchical learning model
        |
        v
Estimate P_L(alpha)
```

---

## 38. Final comparison

We report both:

### Raw behavior

\[
P_H(\text{Trust}\mid g,k)
\quad\text{vs}\quad
P_L(\text{Trust}\mid g,k)
\]

and

### Inferred learning dynamics

\[
P_H(\alpha)
\quad\text{vs}\quad
P_L(\alpha).
\]

Primary distributional metric:

\[
W_1(P_H,P_L).
\]

Supporting summaries:

- mean;
- median;
- IQR;
- quantiles;
- uncertainty intervals.

---

# 39. One-sentence project summary

> **We expose humans and LLM agents to controlled sequences of cooperative and uncooperative social feedback, fit the same sequential trust-learning model to their choices, and test whether similar observable trust behavior is accompanied by similar inferred trust-updating dynamics.**

---

# 40. Key terminology

| Term | Meaning |
|---|---|
| Trust / A | Risky choice whose payoff depends on partner behavior |
| Safe / B | Guaranteed payoff of 2 |
| X | Cooperative partner response |
| Y | Uncooperative partner response |
| G1 | Mostly cooperative environment, 11/15 X |
| G2 | Mostly uncooperative environment, 4/15 X |
| \(p_{i,g,k}\) | Current belief that group \(g\) will cooperate |
| \(\alpha_i\) | Trust learning rate |
| \(\beta\) | Sensitivity to expected-payoff difference |
| \(b\) | Baseline Trust/Safe bias |
| \(P_H(\alpha)\) | Human learning-rate distribution |
| \(P_L(\alpha)\) | LLM learning-rate distribution |
| \(W_1\) | 1-Wasserstein distance between the two distributions |

---

# References

1. Westhoff, B., et al. (2020). **Developmental asymmetries in learning to adjust to cooperative and uncooperative environments.** *Scientific Reports*.
2. Xie, C., Chen, C., et al. (2024). **Can Large Language Model Agents Simulate Human Trust Behavior?** *NeurIPS 2024*.

## Source files used for this project setup

- `20200714_Westhoff_etal_BioRxiv_Manuscript.pdf`
- `datafile_GLMMs_Long_TrustGameCoordinationGame_clean.csv`
- `Rcode_computationalmodels_clean.R`
- Westhoff supplementary materials
- Xie et al. NeurIPS 2024 paper

