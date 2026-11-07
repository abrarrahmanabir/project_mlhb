#!/usr/bin/env python3
# Run from portable_trust_models: $env:PYTHONHASHSEED='42'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'; python fit_forgetting_hierarchical_bayesian.py --data ..\westhoff_trust_game_trial_level.csv --outdir outputs\human_forgetting_hierarchical --interleaving simulated --interleaving-scope shared --seed 42 --p0 0.5 --draws 2000 --tune 2000 --chains 4 --target-accept 0.44 --proposal-agent 0.35 --proposal-population-mean 0.15 --proposal-log-concentration 0.15 --proposal-log-beta 0.10 --proposal-bias 0.10 --adapt-interval 50 --prior-alpha-a 2 --prior-alpha-b 2 --prior-phi-a 2 --prior-phi-b 2 --prior-concentration-shape 2 --prior-concentration-rate 0.5 --prior-beta-sigma 5 --prior-bias-sigma 2.5
"""Fit the forgetting model with hierarchical Bayesian alpha and phi populations."""

import argparse

from trust_models.bayesian import add_common_arguments, run_hierarchical


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser, forgetting=True)
    run_hierarchical(parser.parse_args(), forgetting=True)


if __name__ == "__main__":
    main()
