# Human Trust-Learning Analysis

## Run commands

Run all commands from `C:\Users\abrar\Desktop\project_mlhb` in PowerShell, in this order. Every command is one physical line.

1. Create an isolated Python environment:

```powershell
python -m venv .venv
```

2. Activate the environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

3. Install dependencies:

```powershell
python -m pip install --upgrade pip
```

```powershell
python -m pip install -r requirements.txt
```

4. Fit one model per participant:

```powershell
$env:PYTHONHASHSEED='42'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'; python fit_human_alpha_distribution.py --data westhoff_trust_game_trial_level.csv --outdir results --seed 42
```

5. Fit the hierarchical empirical-Bayes model:

```powershell
$env:PYTHONHASHSEED='42'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'; python fit_hierarchical_human_alpha.py --data westhoff_trust_game_trial_level.csv --outdir hierarchical_alpha_results --quadrature 200 --seed 42
```

## Parameters

- `--data` is the trial-level input CSV. It must contain participant, environment, choice, outcome, and encounter columns in the format used by `westhoff_trust_game_trial_level.csv`.
- `--outdir` selects the output directory. Existing files with the same names are overwritten; unrelated files in the directory are preserved.
- `--seed 42` explicitly seeds Python and NumPy. The optimizers use fixed starting points and CPU execution.
- `--quadrature 200` uses 200 Gauss-Legendre nodes for numerical integration in the hierarchical model. Larger values increase compute time and numerical resolution.
- Thread environment variables are fixed to `1` to reduce nondeterminism in numerical libraries.

The models do not use train, validation, or test splits, mini-batches, data-loader workers, stochastic sampling, PCA, UMAP, GPU/CUDA, latent dimensions, or a user-supplied beta hyperparameter. Those settings are therefore not applicable.

## Inputs and outputs

The input is `westhoff_trust_game_trial_level.csv`.

The individual-fit command writes:

- `results/human_individual_parameter_fits.csv`
- `results/human_alpha_summary.txt`
- `results/human_alpha_distribution.png`
- `results/run_metadata.json`

The hierarchical command writes:

- `hierarchical_alpha_results/hierarchical_alpha_participant_posteriors.csv`
- `hierarchical_alpha_results/hierarchical_alpha_summary.txt`
- `hierarchical_alpha_results/hierarchical_human_alpha_distribution.png`
- `hierarchical_alpha_results/run_metadata.json`

There are no intermediate checkpoints. Each run records its resolved arguments, input checksum, software versions, hardware information, determinism settings, and relevant environment variables in `run_metadata.json`. Plots are generated only as PNG files.

## Data privacy

The input and result files contain participant identifiers and ages. Keep the GitHub repository private unless the dataset's consent terms and license explicitly permit public redistribution.
