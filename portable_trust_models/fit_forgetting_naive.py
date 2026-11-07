#!/usr/bin/env python3
# Run from portable_trust_models: $env:PYTHONHASHSEED='42'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'; python fit_forgetting_naive.py --data ..\westhoff_trust_game_trial_level.csv --outdir outputs\human_forgetting_naive --interleaving simulated --interleaving-scope shared --seed 42 --p0 0.5 --alpha-lower 0.0001 --alpha-upper 0.9999 --phi-lower 0.0001 --phi-upper 0.9999 --beta-lower 0.001 --beta-upper 20 --bias-bound 10 --maxiter 1000
"""Fit independent forgetting-model parameters to each human participant or LLM run."""

import argparse

from trust_models.naive import add_common_arguments, run_naive


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser, forgetting=True)
    run_naive(parser.parse_args(), forgetting=True)


if __name__ == "__main__":
    main()
