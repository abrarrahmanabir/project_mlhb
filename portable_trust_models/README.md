# Portable human–LLM trust-learning models

This directory contains only the new portable implementation. It does not modify or depend on the two older fitting scripts in the parent directory.

## Commands

Run every command below from `C:\Users\abrar\Desktop\project_mlhb\portable_trust_models`. Execute installation once, then run any fitting command independently. The four model fits do not depend on one another.

1. Create and activate an isolated environment. Python 3.11 is recommended:

```powershell
py -3.11 -m venv .venv
```

```powershell
.\.venv\Scripts\Activate.ps1
```

```powershell
python -m pip install --upgrade pip
```

2. Install the dependencies into that activated environment:

```powershell
python -m pip install -r requirements.txt
```

3. Verify dependency consistency and the shared preprocessing and likelihood implementation:

```powershell
python -m pip check
```

The implementation uses NumPy and SciPy for Bayesian sampling. It does not import or require PyMC, PyTensor, JAX, a C/C++ compiler, or a graphical plotting backend.

```powershell
$env:PYTHONHASHSEED='42'; python -m unittest discover -s tests -v
```

### Recommended one-command human workflow

This command runs all four human models in the required order and then creates the publication-style comparison figure and consolidated parameter table. It uses the same seed and same shared simulated interleaving for both forgetting fits.

```powershell
$env:PYTHONHASHSEED='42'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'; python run_all_human.py --data ..\westhoff_trust_game_trial_level.csv --outdir outputs\human_all_numpy_seed42 --seed 42 --p0 0.5 --alpha-lower 0.0001 --alpha-upper 0.9999 --phi-lower 0.0001 --phi-upper 0.9999 --beta-lower 0.001 --beta-upper 20 --bias-bound 10 --maxiter 1000 --interleaving simulated --interleaving-scope shared --draws 2000 --tune 2000 --chains 4 --target-accept 0.44 --proposal-agent 0.35 --proposal-population-mean 0.15 --proposal-log-concentration 0.15 --proposal-log-beta 0.10 --proposal-bias 0.10 --adapt-interval 50 --prior-alpha-a 2 --prior-alpha-b 2 --prior-phi-a 2 --prior-phi-b 2 --prior-concentration-shape 2 --prior-concentration-rate 0.5 --prior-beta-sigma 5 --prior-bias-sigma 2.5
```

After the four fits finish, generate the participant \(\alpha\)–\(\phi\) and age–\(\alpha\) figures without refitting:

```powershell
$env:PYTHONHASHSEED='42'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'; python plot_human_relationships.py --data ..\westhoff_trust_game_trial_level.csv --results-root outputs\human_all_numpy_seed42 --outdir outputs\human_all_numpy_seed42\relationships --seed 42 --overwrite
```

The dedicated output root is `outputs\human_all_numpy_seed42`. Its layout is:

```text
outputs/human_all_numpy_seed42/
├── run_manifest.json
├── base_naive/
├── base_hierarchical_bayesian/
├── forgetting_naive/
├── forgetting_hierarchical_bayesian/
├── comparison/
    ├── human_trust_model_comparison.png
    └── human_model_parameter_summary.csv
└── relationships/
    ├── human_alpha_phi_relationship.png
    ├── human_alpha_age_relationship.png
    ├── human_relationship_statistics.csv
    ├── human_relationship_statistics.json
    └── run_metadata.json
```

`human_trust_model_comparison.png` is a 300-DPI, colorblind-friendly two-panel figure. Panel A compares the four human (\alpha) distributions; Panel B compares the two (\phi) distributions. The legend reports model type and mean. Naïve curves use individual maximum-likelihood estimates, while hierarchical curves use individual posterior means. The consolidated CSV reports sample size, mean, median, standard deviation, and quantiles for each displayed distribution.

The relationship figures use participant posterior means. The \(\alpha\)–\(\phi\) figure uses the hierarchical forgetting fit and includes marginal densities plus Pearson and Spearman correlations. The age figure uses \(\alpha\) from the primary base hierarchical model, adds a linear trend with a 95% confidence band, and reports Pearson and Spearman correlations.

For `plot_human_relationships.py`, `--data` supplies participant ages, `--results-root` locates the completed four-model run, `--outdir` selects the derived-output directory, and `--seed 42` records the reproducibility seed. `--overwrite` permits rerendering and replaces only the five files produced by this plotting command; without it, a non-empty output directory is refused. The command reads saved participant posterior summaries and does not refit any model.

The orchestration command requires a new or empty `--outdir`. If any model fails, the partially populated directory is retained for diagnosis and cannot be reused; rerun with a new output directory after correcting the problem.

The hierarchical fits use adaptive random-walk Metropolis sampling implemented directly in NumPy/SciPy. Proposal scales and the 0.44 target acceptance rate are explicit command arguments and are recorded in metadata.

4. Human base model, naïve individual maximum likelihood:

```powershell
$env:PYTHONHASHSEED='42'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'; python fit_base_naive.py --data ..\westhoff_trust_game_trial_level.csv --outdir outputs\human_base_naive --seed 42 --p0 0.5 --alpha-lower 0.0001 --alpha-upper 0.9999 --beta-lower 0.001 --beta-upper 20 --bias-bound 10 --maxiter 1000
```

5. Human base model, hierarchical Bayesian:

```powershell
$env:PYTHONHASHSEED='42'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'; python fit_base_hierarchical_bayesian.py --data ..\westhoff_trust_game_trial_level.csv --outdir outputs\human_base_hierarchical --seed 42 --p0 0.5 --draws 2000 --tune 2000 --chains 4 --target-accept 0.44 --proposal-agent 0.35 --proposal-population-mean 0.15 --proposal-log-concentration 0.15 --proposal-log-beta 0.10 --proposal-bias 0.10 --adapt-interval 50 --prior-alpha-a 2 --prior-alpha-b 2 --prior-concentration-shape 2 --prior-concentration-rate 0.5 --prior-beta-sigma 5 --prior-bias-sigma 2.5
```

6. Human forgetting model, naïve individual maximum likelihood, using one shared seeded simulated interleaving:

```powershell
$env:PYTHONHASHSEED='42'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'; python fit_forgetting_naive.py --data ..\westhoff_trust_game_trial_level.csv --outdir outputs\human_forgetting_naive --interleaving simulated --interleaving-scope shared --seed 42 --p0 0.5 --alpha-lower 0.0001 --alpha-upper 0.9999 --phi-lower 0.0001 --phi-upper 0.9999 --beta-lower 0.001 --beta-upper 20 --bias-bound 10 --maxiter 1000
```

7. Human forgetting model, hierarchical Bayesian, using the same shared seeded simulated interleaving:

```powershell
$env:PYTHONHASHSEED='42'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'; python fit_forgetting_hierarchical_bayesian.py --data ..\westhoff_trust_game_trial_level.csv --outdir outputs\human_forgetting_hierarchical --interleaving simulated --interleaving-scope shared --seed 42 --p0 0.5 --draws 2000 --tune 2000 --chains 4 --target-accept 0.44 --proposal-agent 0.35 --proposal-population-mean 0.15 --proposal-log-concentration 0.15 --proposal-log-beta 0.10 --proposal-bias 0.10 --adapt-interval 50 --prior-alpha-a 2 --prior-alpha-b 2 --prior-phi-a 2 --prior-phi-b 2 --prior-concentration-shape 2 --prior-concentration-rate 0.5 --prior-beta-sigma 5 --prior-bias-sigma 2.5
```

For LLM data with the recommended columns and a recorded global trial order, use these corresponding commands. Replace `llm_trials.csv` with the actual path. `model_name,llm_run_id` jointly define one unique agent trajectory.

```powershell
$env:PYTHONHASHSEED='42'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'; python fit_base_naive.py --data llm_trials.csv --outdir outputs\llm_base_naive --id-cols model_name,llm_run_id --seed 42 --p0 0.5 --alpha-lower 0.0001 --alpha-upper 0.9999 --beta-lower 0.001 --beta-upper 20 --bias-bound 10 --maxiter 1000
```

```powershell
$env:PYTHONHASHSEED='42'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'; python fit_base_hierarchical_bayesian.py --data llm_trials.csv --outdir outputs\llm_base_hierarchical --id-cols model_name,llm_run_id --seed 42 --p0 0.5 --draws 2000 --tune 2000 --chains 4 --target-accept 0.44 --proposal-agent 0.35 --proposal-population-mean 0.15 --proposal-log-concentration 0.15 --proposal-log-beta 0.10 --proposal-bias 0.10 --adapt-interval 50 --prior-alpha-a 2 --prior-alpha-b 2 --prior-concentration-shape 2 --prior-concentration-rate 0.5 --prior-beta-sigma 5 --prior-bias-sigma 2.5
```

```powershell
$env:PYTHONHASHSEED='42'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'; python fit_forgetting_naive.py --data llm_trials.csv --outdir outputs\llm_forgetting_naive --id-cols model_name,llm_run_id --interleaving observed --global-trial-col global_trial --seed 42 --p0 0.5 --alpha-lower 0.0001 --alpha-upper 0.9999 --phi-lower 0.0001 --phi-upper 0.9999 --beta-lower 0.001 --beta-upper 20 --bias-bound 10 --maxiter 1000
```

```powershell
$env:PYTHONHASHSEED='42'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'; python fit_forgetting_hierarchical_bayesian.py --data llm_trials.csv --outdir outputs\llm_forgetting_hierarchical --id-cols model_name,llm_run_id --interleaving observed --global-trial-col global_trial --seed 42 --p0 0.5 --draws 2000 --tune 2000 --chains 4 --target-accept 0.44 --proposal-agent 0.35 --proposal-population-mean 0.15 --proposal-log-concentration 0.15 --proposal-log-beta 0.10 --proposal-bias 0.10 --adapt-interval 50 --prior-alpha-a 2 --prior-alpha-b 2 --prior-phi-a 2 --prior-phi-b 2 --prior-concentration-shape 2 --prior-concentration-rate 0.5 --prior-beta-sigma 5 --prior-bias-sigma 2.5
```

**Output safety:** every runner refuses to use a nonempty output directory. Choose a new directory for every run; existing results are never silently overwritten.

## The four versions

All versions initialize each environment-specific cooperation belief at `p0`, normally (0.5). On an encounter with environment (g), the belief is updated after observing outcome (y\in\{0,1\}):

\[
p_{i,g,t+1}=p_{i,g,t}+\alpha_i(y_{i,g,t}-p_{i,g,t}).
\]

The expected-payoff advantage of Trust is (\Delta=2p-1), and the choice model is

\[
P(\mathrm{Trust})=\operatorname{logit}^{-1}\!\left(\beta(2p-1)+b\right).
\]

The base models leave beliefs about every unobserved environment unchanged. The forgetting models instead move every environment not encountered on global trial (t) toward the prior:

\[
p_{i,g',t+1}=p_{i,g',t}+\phi_i(p_0-p_{i,g',t}),\qquad g'\ne g.
\]

The two naïve runners estimate ((\alpha_i,\beta_i,b_i)), and additionally (\phi_i) for forgetting, independently for each human participant or LLM run by bounded maximum likelihood. Their population summaries are descriptive distributions of individual point estimates.

The hierarchical Bayesian base runner uses

\[
\mu_\alpha\sim\mathrm{Beta}(2,2),\quad \kappa_\alpha\sim\mathrm{Gamma}(2,0.5),\quad \alpha_i\sim\mathrm{Beta}(\mu_\alpha\kappa_\alpha,(1-\mu_\alpha)\kappa_\alpha),
\]

with shared (\beta\sim\mathrm{HalfNormal}(5)) and (b\sim\mathrm{Normal}(0,2.5)). The forgetting hierarchical runner gives (\phi_i) an analogous population distribution. Priors are command-line parameters and are recorded in metadata.

## Accepted data

The current human CSV is detected automatically:

| Meaning | Human column |
|---|---|
| Agent ID | `participant_id` |
| Environment | `environment_id` |
| Within-environment encounter | `environment_encounter` |
| Trust choice | `trust_choice` |
| Partner outcome | `partner_cooperated` |

Recommended LLM schema:

| Column | Required content |
|---|---|
| `model_name` | Model identifier; combine with run ID when multiple models are present |
| `llm_run_id` | Fresh-context replicate identifier |
| `global_trial` | Chronological trial number; required by observed-order forgetting fits |
| `environment_id` | Neutral group identifier such as `G1`/`G2` or `A`/`B` |
| `environment_encounter` | Consecutive encounter number within that environment, starting at 1 |
| `llm_choice` | `Trust`/`Safe` or binary 1/0 |
| `partner_outcome` | `X`/`Y`, cooperative/uncooperative, or binary 1/0 |

Alternative column names can be supplied with `--id-cols`, `--environment-col`, `--encounter-col`, `--choice-col`, `--outcome-col`, and `--global-trial-col`. Use repeated `--filter COL=VALUE` arguments to fit a particular LLM, prompt version, or experimental condition. Each input to a hierarchical run should represent one population whose learning-rate distribution is scientifically meaningful.

The loader rejects missing required values, duplicate agent/environment/encounter keys, nonconsecutive within-environment encounters, unknown binary labels, and duplicate global trials. It does not create train, validation, or test splits.

## Interleavings and forgetting

`--interleaving observed` uses the input `global_trial` order and is the correct setting for recorded LLM experiments. `--interleaving simulated --interleaving-scope shared` generates one seeded G1/G2 schedule shared by every human while preserving the exact within-environment choice and outcome ordering. `per-agent` generates a separate seeded schedule per agent.

Simulation never edits the source CSV. The exact resolved order is saved as `canonical_trials.csv`. Because the released human data do not identify the historical global order, human forgetting results from simulated schedules must be described as sensitivity analyses under assumed interleavings. Repeat them with different seeds and new output directories to assess robustness.

## Outputs

Every run writes `canonical_trials.csv`, `population_summary.json`, `run_metadata.json`, and one PNG plot. Naïve runs additionally write `individual_parameter_fits.csv`. Bayesian runs write compressed `posterior_samples.npz`, `posterior_summary.csv`, and `agent_posteriors.csv`. `run_metadata.json` records the resolved arguments, seed, input SHA-256 checksum, column mapping, software versions, hardware, and relevant environment variables.

Inspect Bayesian diagnostics before interpreting results. R-hat should be close to 1.00 (preferably at most 1.05), and acceptance rates should not be near zero or one. Increase `--tune` and `--draws`, or adjust proposal scales, using a new output directory if diagnostics are poor.

## Reproducibility and interpretation

Commands fix `PYTHONHASHSEED`, numerical thread counts, model seed, priors, proposal scales, adaptation interval, sampling length, and chain count. Sampling is sequential on CPU. Exact reproducibility still depends on retaining the recorded package versions and platform from `run_metadata.json`.

The main quantity remains the population distribution of (\alpha). In the forgetting models, (\alpha) measures response to new evidence after accounting for decay (\phi). These parameters can be correlated and weakly identified with only 30 trials, so compare posterior uncertainty and conduct interleaving- and prior-sensitivity analyses rather than comparing posterior means alone.
