# Bibliography notes (custom.bib)

All 47 entries were checked on 2026-12-12 against an authoritative source: Crossref/DOI metadata, the ACL Anthology, the NeurIPS/ICLR/PMLR proceedings pages, the arXiv API, or OpenLibrary/publisher records. Author lists with more than about 20 names are cut to the first ten authors plus "and others", which renders as "et al.". Titles in the "Models and tooling" section are arXiv technical reports unless a DOI is given.

## Human data and trust games
- `westhoff2020developmental`: Westhoff, Molleman, Viding, van den Bos, van Duijvenvoorde (2020), *Scientific Reports* 10:21761. This is our human dataset. Children, adolescents and young adults (ages 8.6 to 23.4 in the released CSV; 245 participants have trial data, and the paper's main trust analyses use N=244) played repeated trust and coordination games against a cooperative environment (11/15, about 73% reciprocation) and an uncooperative one (4/15, about 27%). The ability to adjust to uncooperative partners stayed flat across age, while adjustment to cooperative ones improved through adolescence. RL models attribute the age differences to inequality aversion and to belief updating.
- `berg1995trust`: Introduces the investment/trust game. Senders transfer money that is tripled, and receivers often return some of it, so both trust and reciprocity exceed the subgame-perfect prediction.
- `chang2010seeing`: In a repeated trust game, implicit initial trustworthiness (from faces) and experienced reciprocation both shape investment. RL models suggest trustworthiness is a belief about reciprocation probability that starts from implicit priors and is then updated by experience. This is a close human precedent for our delta-rule trust model.
- `xie2024trust`: Xie et al., NeurIPS 2024. Across trust-game variants, LLM agents (especially GPT-4) show high "behavioral alignment" with human trust behavior. Agent trust is biased by partner demographics, favors humans over agents, is easier to undermine than to enhance, and shifts with reasoning strategies such as chain-of-thought.

## Learning models and modeling methodology
- `rescorla1972theory`: The Rescorla–Wagner delta rule, in which associative strength changes in proportion to the prediction error.
- `sutton2018reinforcement`: The standard RL textbook (2nd ed.), covering TD learning and the delta-rule update.
- `lefebvre2017behavioural`: Humans learn more from positive than negative prediction errors ("optimistic" asymmetric RL), with matching striatal signals. This supports alpha+ and alpha−.
- `palminteri2022computational`: A review of positivity and confirmation biases in RL (asymmetric learning rates that depend on valence and on choice), with their computational roots and possible normative explanations.
- `collins2012much`: The RL+working-memory model, where capacity-limited and decaying working memory contributes to instrumental learning alongside RL. This motivates the forgetting term phi.
- `wilson2019ten`: Practical rules for computational modeling of behavior, including simulation, parameter recovery, model recovery and posterior predictive checks.
- `daw2011trial`: A tutorial on fitting RL models to trial-by-trial choices: maximum likelihood, hierarchical/population models and model comparison.
- `gelman2013bayesian`: *Bayesian Data Analysis*, 3rd ed. A general reference for hierarchical Bayesian modeling and MCMC diagnostics.
- `gelman1992inference`: The original potential scale reduction factor (R-hat), which diagnoses convergence across multiple chains.
- `vehtari2021rank`: An improved rank-normalized, folded split-R-hat (plus bulk/tail ESS). It recommends R-hat < 1.01.
- `carpenter2017stan`: The Stan probabilistic programming language (HMC/NUTS). Cite it only if Stan, or a comparison to it, is mentioned. Our fits use custom NumPy Metropolis.
- `panaretos2019statistical`: A review of Wasserstein distances in statistics. In 1D, W1 equals the L1 distance between CDFs (or quantile functions), which supports using W1 to compare learning-rate distributions.

## LLMs as experimental subjects / human simulators
- `binz2023using`: Applies cognitive-psychology vignettes and tasks to GPT-3. It does well on many decision tasks and on model-based RL, but fails at directed exploration and causal reasoning.
- `binz2025foundation`: Centaur, Llama 3.1 70B fine-tuned on Psych-101 (160 experiments, about 60k participants, about 10M choices). It predicts held-out human behavior better than domain-specific cognitive models and generalizes to new tasks.
- `aher2023using`: "Turing Experiments": LLMs simulating many participants replicate the ultimatum game, garden-path, and Milgram findings. The wisdom-of-crowds study shows a "hyper-accuracy distortion".
- `argyle2023out`: "Algorithmic fidelity": GPT-3 conditioned on demographic backstories reproduces the response distributions of human subgroups ("silicon samples").
- `horton2023large`: "Homo silicus": LLM agents placed in classic behavioral-economics experiments qualitatively reproduce human findings. NOTE: the current NBER record lists Horton, Filippas and Manning. The original April 2023 version (cited in the proposal as Horton, 2023) listed Horton alone.
- `dillion2023can`: Argues that LLMs can approximate human judgments in some domains (e.g., GPT-3.5 moral judgments correlate highly with human ones) but should not replace participants without validation.
- `hagendorff2023machine`: "Machine psychology", a research program and methodological guidance for studying LLM behavior with psychology experiments. The arXiv entry is cited with its current 8-author version. v1 (2023) was by Hagendorff alone and had a longer title.
- `akata2025playing`: LLMs playing finitely repeated 2x2 games (*Nat. Hum. Behav.* 2025; arXiv 2023). GPT-4 does well in self-interested games such as the Prisoner's Dilemma but is unforgiving after a single defection and poor at coordination. "Social chain-of-thought" prompting helps.
- `codaforno2023meta`: LLMs' in-context learning improves across tasks presented in context ("meta-in-context learning"), which adapts priors and learning strategies on regression and bandit tasks.
- `schubert2024incontext`: In bandit tasks, LLMs learning in context update more from better-than-expected outcomes (optimism bias / asymmetric learning rates, as in humans). The asymmetry reverses or disappears with counterfactual feedback or when choices are not the agent's own. This is the most direct precedent for fitting asymmetric RL to LLMs.
- `park2023generative`: Generative agents with a memory stream, reflection and planning produce believable individual and emergent social behavior in a sandbox town.
- `wang2025large`: LLMs used to replace human participants misportray demographic groups (they look more like out-group imitations) and flatten within-group diversity. A key limitation of persona-based simulation.
- `santurkar2023whose`: OpinionQA shows LM opinion distributions are substantially misaligned with US demographic groups, and RLHF tuning shifts them toward particular groups.
- `gallegos2024bias`: A survey of social bias and fairness in LLMs, covering metrics, datasets and mitigation. Context for the loaded-group-name ablation.

## LLM behavior: sycophancy, faithfulness, reasoning, calibration, context
- `sharma2024towards`: Five state-of-the-art RLHF assistants are consistently sycophantic, and both human and preference-model judgments sometimes prefer sycophantic over correct answers.
- `turpin2023language`: CoT explanations can systematically misrepresent the real reason for a prediction, for example when a biasing feature such as "the answer is always (A)" is present.
- `lanham2023measuring`: Interventions on CoT (truncation, added mistakes, paraphrasing, filler tokens) show that how much models rely on their stated reasoning varies by task, and larger models are often less faithful.
- `wei2022chain`: Few-shot chain-of-thought exemplars greatly improve multi-step reasoning in large models.
- `kojima2022large`: Zero-shot CoT. Appending "Let's think step by step" elicits reasoning without exemplars.
- `brown2020language`: GPT-3 (175B) shows that LMs can perform tasks through in-context (few-shot) learning without gradient updates.
- `xiong2024can`: LLMs' verbalized confidence tends to be overconfident. Sampling-consistency and hybrid elicitation strategies improve calibration and failure prediction.
- `tian2023just`: For RLHF-tuned LMs, verbalized confidence is often better calibrated than the model's conditional token probabilities.
- `kadavath2022language`: Large LMs are well calibrated on multiple-choice formats and can be trained to predict whether they know an answer (P(True), P(IK)).
- `liu2024lost`: LM performance on long-context retrieval and QA is U-shaped in the position of relevant information and worst in the middle. Relevant for 30-trial in-context histories.

## Models and tooling
- `qwen2024qwen25`: Qwen2.5 technical report (we use Qwen2.5-1.5B/3B-Instruct). Cites as "Qwen et al. (2024)" because arXiv lists the group name "Qwen" first.
- `yang2025qwen3`: Qwen3 technical report (Qwen3-4B), with hybrid thinking and non-thinking modes.
- `grattafiori2024llama`: The Llama 3 herd of models (we use Llama 3.2 1B/3B; Llama 3.2 has no separate report).
- `gemma2025gemma3`: Gemma 3 technical report (Gemma-3-4B-it). Cites as "Gemma Team et al. (2025)".
- `abouelenin2025phi4mini`: Phi-4-mini (3.8B) technical report. arXiv lists "Microsoft" before the individual authors; the entry starts at Abouelenin.
- `guo2025deepseek`: DeepSeek-R1. Reasoning is incentivized by large-scale RL (*Nature* 2025), and the report also releases the distilled Qwen/Llama models (we use DeepSeek-R1-Distill-Qwen-1.5B).
- `kwon2023efficient`: vLLM / PagedAttention, efficient KV-cache memory management for high-throughput LLM serving (our inference engine).

## Things not verified or deliberately left out
- Every key above was verified, and the guessed Westhoff venues and authors were corrected. The proposal's dataset paper is *Scientific Reports* 2020 (not *Nature Communications* or *DCN*). Its authors are Westhoff, Molleman, Viding, van den Bos and van Duijvenvoorde. Blankenstein, Schreuders and Crone are NOT authors of this paper. A bioRxiv preprint also exists (doi 10.1101/2020.07.29.226332); cite the published version.
- Rescorla & Wagner (1972) has no DOI. The chapter title, editors (Black & Prokasy), pages 64–99 and publisher were confirmed through multiple secondary bibliographic records (BibSonomy, OrDB, OpenLibrary for the book), not the physical book.
- Villani's *Optimal Transport* was left out because Panaretos & Zemel covers the W1 citation. The Kozlowski et al. persona paper was not added; Wang et al. 2025 (*Nat. Mach. Intell.*) covers persona-simulation limits.
- Small author-name variants between sources were resolved to the proceedings or arXiv form, for example "Samuel R. Bowman" vs. "Sam Bowman" and "Philip H. S. Torr" vs. "Philip Torr".
- Not in the bib but cited in the proposal: none. All proposal references are included (Aher, Akata, Argyle, Berg, Binz & Schulz, Carpenter, Collins & Frank, Daw, Dillion, Gallegos, Horton, Kojima, Lefebvre, Park, Rescorla & Wagner, Sutton & Barto, Wei, Westhoff, Wilson & Collins, Xie). Akata is upgraded from arXiv 2023 to *Nat. Hum. Behav.* 2025.
