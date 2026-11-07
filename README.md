# Human–LLM Trust-Learning Models

## Reproduce the current human analysis

Run from `portable_trust_models` after installing its `requirements.txt`:

```powershell
$env:PYTHONHASHSEED='42'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'; python run_all_human.py --data ..\westhoff_trust_game_trial_level.csv --outdir outputs\human_all_numpy_seed42 --seed 42 --p0 0.5 --alpha-lower 0.0001 --alpha-upper 0.9999 --phi-lower 0.0001 --phi-upper 0.9999 --beta-lower 0.001 --beta-upper 20 --bias-bound 10 --maxiter 1000 --interleaving simulated --interleaving-scope shared --draws 2000 --tune 2000 --chains 4 --target-accept 0.44 --proposal-agent 0.35 --proposal-population-mean 0.15 --proposal-log-concentration 0.15 --proposal-log-beta 0.10 --proposal-bias 0.10 --adapt-interval 50 --prior-alpha-a 2 --prior-alpha-b 2 --prior-phi-a 2 --prior-phi-b 2 --prior-concentration-shape 2 --prior-concentration-rate 0.5 --prior-beta-sigma 5 --prior-bias-sigma 2.5
```

The output directory must be new or empty. The command uses seed 42, CPU execution, one numerical thread, four Bayesian chains, 2,000 tuning iterations, and 2,000 retained draws per chain.

Generate the participant-level \(\alpha\)–\(\phi\) and age–\(\alpha\) figures from the saved fits without refitting:

```powershell
$env:PYTHONHASHSEED='42'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'; python plot_human_relationships.py --data ..\westhoff_trust_game_trial_level.csv --results-root outputs\human_all_numpy_seed42 --outdir outputs\human_all_numpy_seed42\relationships --seed 42 --overwrite
```

## Research question

The project asks whether humans and LLM agents update trust similarly when they observe the same sequences of cooperative and uncooperative social feedback. The primary parameter is the learning rate \(\alpha\), interpreted as the strength of belief updating after new evidence.

The current repository contains the completed human benchmark. LLM simulations will use the same model code and will be added as a separate population rather than mixed with human observations.

## Human experiment and data

The human data are the Westhoff Trust Game trial records:

- 245 participants;
- 30 decisions per participant;
- 15 encounters with each of two social environments;
- G1 cooperation stream: `111011101110101` (11/15 cooperative);
- G2 cooperation stream: `000100010001010` (4/15 cooperative);
- 7,350 unique participant–environment–encounter observations.

Participants choose Trust or Safe. Trust returns 3 after cooperation and 1 after an uncooperative outcome; Safe always returns 2. Partner feedback is revealed on every trial.

## Mathematical model

For participant \(i\), environment \(g\), and encounter \(t\), the cooperation belief begins at \(p_0=0.5\) and updates as

\[
p_{i,g,t+1}=p_{i,g,t}+\alpha_i(y_{g,t}-p_{i,g,t}).
\]

The expected-payoff advantage of Trust is \(2p-1\), producing

\[
P(\mathrm{Trust})=\operatorname{logit}^{-1}\left(\beta(2p-1)+b\right).
\]

The forgetting extension moves every environment not encountered on global trial \(t\) toward the neutral prior:

\[
p_{i,g',t+1}=p_{i,g',t}+\phi_i(p_0-p_{i,g',t}),\qquad g'\ne g.
\]

Because the released human CSV does not preserve the historical 30-trial global order, forgetting fits use a seeded shared simulated interleaving while preserving both within-environment evidence streams exactly. These forgetting estimates are sensitivity analyses under an assumed presentation order.

## Four fitted versions

| Belief model | Estimation | Parameters of interest |
|---|---|---|
| Base | Independent maximum likelihood | Individual \(\hat\alpha_i\) |
| Base | Hierarchical Bayesian | Population and individual \(\alpha_i\) |
| Forgetting | Independent maximum likelihood | Individual \(\hat\alpha_i,\hat\phi_i\) |
| Forgetting | Hierarchical Bayesian | Population and individual \(\alpha_i,\phi_i\) |

The hierarchical implementation uses adaptive random-walk Metropolis sampling written directly in NumPy/SciPy. It does not import PyMC, PyTensor, JAX, or require a compiler.

## Human results

| Model | Parameter | Estimate | Additional summary |
|---|---|---:|---|
| Base naïve | \(\alpha\) | mean 0.235 | median 0.065 |
| Base hierarchical | population mean \(\alpha\) | 0.0336 | 90% interval [0.0259, 0.0417] |
| Forgetting naïve | \(\alpha\) | mean 0.221 | median 0.052 |
| Forgetting naïve | \(\phi\) | mean 0.321 | median 0.042 |
| Forgetting hierarchical | population mean \(\alpha\) | 0.0320 | 90% interval [0.0246, 0.0409] |
| Forgetting hierarchical | population mean \(\phi\) | 0.0526 | 90% interval [0.0251, 0.0947] |

The hierarchical models imply slow evidence-based trust updating. Adding forgetting leaves the inferred population learning rate essentially unchanged. The broad, boundary-heavy naïve distributions are consistent with unstable independent fits from only 30 choices per person and should be treated as descriptive sensitivity analyses rather than the primary population estimates.

![Human trust-learning parameter comparison](portable_trust_models/outputs/human_all_numpy_seed42/comparison/human_trust_model_comparison.png)

## Convergence and interpretation limits

The base hierarchical learning-rate fit has acceptable recorded convergence: maximum individual \(\hat R=1.023\).

The forgetting population is not yet sufficiently converged:

- \(\hat R_{\mu_\phi}=1.219\);
- \(\hat R_{\kappa_\phi}=1.072\).

Consequently, the forgetting population estimate is provisional. A positive \(\phi\) interval is not by itself evidence that forgetting is necessary because the Beta population model has support only inside \((0,1)\). Predictive model comparison or a model with explicit probability mass at \(\phi=0\) is required to establish whether forgetting improves the explanation of behavior.

The comparison plot overlays different summaries: naïve curves use individual maximum-likelihood estimates, whereas hierarchical curves use individual posterior means. Their means should not be interpreted as interchangeable estimators.

## Exploratory participant relationships

Within the hierarchical forgetting fit, participant posterior mean \(\alpha\) and \(\phi\) are strongly negatively associated: Pearson \(r=-0.679\), \(p=1.87\times10^{-34}\); Spearman \(\rho=-0.569\), \(p=1.99\times10^{-22}\). Participants assigned higher learning rates tend to be assigned lower forgetting rates. This association is exploratory and may partly reflect model trade-off between \(\alpha\) and \(\phi\); it should not be interpreted causally, especially while the population forgetting parameters remain insufficiently converged.

![Participant alpha–phi relationship](portable_trust_models/outputs/human_all_numpy_seed42/relationships/human_alpha_phi_relationship.png)

Base-hierarchical participant posterior mean \(\alpha\) has a small positive association with age: Pearson \(r=0.252\), \(p=6.45\times10^{-5}\); Spearman \(\rho=0.228\), \(p=3.15\times10^{-4}\). Older participants therefore tend to have slightly higher fitted learning rates, but this is a cross-sectional exploratory analysis of posterior means rather than a hierarchical age-effect model.

![Learning rate across age](portable_trust_models/outputs/human_all_numpy_seed42/relationships/human_alpha_age_relationship.png)

## Repository layout

- `fit_human_alpha_distribution.py`: original independent human model. (old version, not needed)
- `fit_hierarchical_human_alpha.py`: original empirical-Bayes human model. (old version, not needed)
- `portable_trust_models/`: current portable human/LLM implementation.
- `portable_trust_models/fit_base_naive.py`: base independent MLE.
- `portable_trust_models/fit_base_hierarchical_bayesian.py`: base hierarchical Bayesian model.
- `portable_trust_models/fit_forgetting_naive.py`: forgetting independent MLE.
- `portable_trust_models/fit_forgetting_hierarchical_bayesian.py`: forgetting hierarchical Bayesian model.
- `portable_trust_models/run_all_human.py`: reproducible four-model human workflow and final comparison plot.
- `portable_trust_models/plot_human_relationships.py`: participant \(\alpha\)–\(\phi\) and age–\(\alpha\) figures from saved fits.
- `portable_trust_models/tests/`: preprocessing, likelihood, interleaving, output, and plotting tests.

The portable loader supports both the current human schema and future LLM trial files. For LLM experiments, each fresh model run is treated analogously to one human participant, and the recorded `global_trial` order is used directly in forgetting models.

## Reproducibility and retained artifacts

Each run records the resolved configuration, seed, source-column mapping, dataset SHA-256 checksum, software versions, hardware information, and environment variables. No train/validation/test split is used. Plots are PNG only.

The repository retains the final comparison figure and compact result summaries. Large posterior arrays, duplicated canonical trial files, caches, and participant-level intermediate outputs are reproducible artifacts and are excluded from Git.

