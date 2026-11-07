# Run from portable_trust_models: $env:PYTHONHASHSEED='42'; python -m unittest discover -s tests -v

import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import numpy as np
import pandas as pd

from trust_models.common import (
    agent_negative_log_likelihood,
    load_trials,
    resolve_global_order,
)
from trust_models.naive import run_naive
from trust_models.publication import create_human_publication_outputs
from trust_models.relationships import create_relationship_outputs


class PortableTrustModelTests(unittest.TestCase):
    def make_csv(self, directory: Path) -> Path:
        rows = []
        for agent in ("a", "b"):
            for environment, outcomes in (("G1", (1, 1, 0)), ("G2", (0, 0, 1))):
                for encounter, outcome in enumerate(outcomes, start=1):
                    rows.append({
                        "llm_run_id": agent,
                        "environment_id": environment,
                        "environment_encounter": encounter,
                        "llm_choice": "Trust" if outcome else "Safe",
                        "partner_outcome": "X" if outcome else "Y",
                    })
        path = directory / "trials.csv"
        pd.DataFrame(rows).to_csv(path, index=False)
        return path

    def test_llm_schema_is_canonicalized(self):
        with tempfile.TemporaryDirectory() as temporary:
            trials = load_trials(self.make_csv(Path(temporary)))
        self.assertEqual(set(trials.frame["choice"]), {0, 1})
        self.assertEqual(set(trials.frame["outcome"]), {0, 1})
        self.assertEqual(trials.frame["agent_id"].nunique(), 2)

    def test_simulated_order_preserves_within_environment_streams(self):
        with tempfile.TemporaryDirectory() as temporary:
            trials = load_trials(self.make_csv(Path(temporary)))
        resolved = resolve_global_order(trials, mode="simulated", seed=42, scope="shared")
        for (_, environment), frame in resolved.frame.groupby(["agent_id", "environment_id"]):
            expected = [1, 1, 0] if environment == "G1" else [0, 0, 1]
            observed = frame.sort_values("environment_encounter")["outcome"].tolist()
            self.assertEqual(observed, expected)
        schedules = resolved.frame.sort_values(["agent_id", "global_trial"]).groupby("agent_id")["environment_id"].apply(list)
        self.assertEqual(schedules.iloc[0], schedules.iloc[1])

    def test_phi_zero_matches_base_for_chronological_rows(self):
        with tempfile.TemporaryDirectory() as temporary:
            trials = load_trials(self.make_csv(Path(temporary)))
        resolved = resolve_global_order(trials, mode="simulated", seed=42, scope="shared")
        frame = resolved.frame[resolved.frame["agent_id"] == "a"]
        base = agent_negative_log_likelihood(np.array([0.3, 2.0, -0.2]), frame, p0=0.5, forgetting=False)
        forgetting = agent_negative_log_likelihood(np.array([0.3, 2.0, -0.2, 0.0]), frame, p0=0.5, forgetting=True)
        self.assertAlmostEqual(base, forgetting, places=12)

    def test_base_naive_end_to_end_writes_expected_artifacts(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            arguments = Namespace(
                data=str(self.make_csv(root)),
                outdir=str(root / "output"),
                seed=42,
                p0=0.5,
                alpha_lower=0.0001,
                alpha_upper=0.9999,
                beta_lower=0.001,
                beta_upper=20.0,
                bias_bound=10.0,
                maxiter=100,
                id_cols=None,
                environment_col=None,
                encounter_col=None,
                choice_col=None,
                outcome_col=None,
                global_trial_col=None,
                filter=[],
            )
            run_naive(arguments, forgetting=False)
            output = root / "output"
            expected = {
                "canonical_trials.csv",
                "individual_parameter_fits.csv",
                "population_summary.json",
                "parameter_distributions.png",
                "run_metadata.json",
            }
            self.assertEqual({path.name for path in output.iterdir()}, expected)

    def test_publication_comparison_outputs_png_and_summary(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            values = np.linspace(0.05, 0.95, 20)
            for directory in ("base_naive", "forgetting_naive"):
                target = root / directory
                target.mkdir()
                frame = pd.DataFrame({"alpha_hat": values})
                if directory == "forgetting_naive":
                    frame["phi_hat"] = values[::-1]
                frame.to_csv(target / "individual_parameter_fits.csv", index=False)
            for directory in ("base_hierarchical_bayesian", "forgetting_hierarchical_bayesian"):
                target = root / directory
                target.mkdir()
                frame = pd.DataFrame({"alpha_posterior_mean": values})
                if directory == "forgetting_hierarchical_bayesian":
                    frame["phi_posterior_mean"] = values[::-1]
                frame.to_csv(target / "agent_posteriors.csv", index=False)
            figure, summary = create_human_publication_outputs(root)
            self.assertTrue(figure.exists())
            self.assertEqual(figure.suffix, ".png")
            self.assertTrue(summary.exists())
            self.assertEqual(len(pd.read_csv(summary)), 6)

    def test_relationship_outputs_use_saved_fits_without_refitting(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            results = root / "results"
            base = results / "base_hierarchical_bayesian"
            forgetting = results / "forgetting_hierarchical_bayesian"
            base.mkdir(parents=True)
            forgetting.mkdir(parents=True)
            ids = [str(value) for value in range(100, 120)]
            ages = np.linspace(9.0, 23.0, len(ids))
            alpha = np.linspace(0.01, 0.18, len(ids)) + 0.005 * np.sin(ages)
            phi = 0.09 - 0.35 * alpha + 0.003 * np.cos(ages)
            pd.DataFrame({"agent_id": ids, "alpha_posterior_mean": alpha}).to_csv(base / "agent_posteriors.csv", index=False)
            pd.DataFrame({"agent_id": ids, "alpha_posterior_mean": alpha, "phi_posterior_mean": phi}).to_csv(forgetting / "agent_posteriors.csv", index=False)
            data_path = root / "human.csv"
            pd.DataFrame({"participant_id": ids, "age_years": ages}).to_csv(data_path, index=False)
            arguments = Namespace(data=str(data_path), results_root=str(results), outdir=str(root / "relationships"), seed=42, overwrite=False)
            create_relationship_outputs(arguments)
            output = root / "relationships"
            self.assertTrue((output / "human_alpha_phi_relationship.png").exists())
            self.assertTrue((output / "human_alpha_age_relationship.png").exists())
            self.assertEqual(len(pd.read_csv(output / "human_relationship_statistics.csv")), 2)


if __name__ == "__main__":
    unittest.main()
