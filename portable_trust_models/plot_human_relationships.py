#!/usr/bin/env python3
# Run from portable_trust_models: $env:PYTHONHASHSEED='42'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'; python plot_human_relationships.py --data ..\westhoff_trust_game_trial_level.csv --results-root outputs\human_all_numpy_seed42 --outdir outputs\human_all_numpy_seed42\relationships --seed 42 --overwrite
"""Create participant alpha–phi and age–alpha relationship figures without refitting."""

import argparse

from trust_models.relationships import create_relationship_outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--results-root", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--overwrite", action="store_true", help="Replace only this script's derived files in an existing output directory")
    create_relationship_outputs(parser.parse_args())


if __name__ == "__main__":
    main()
