"""Test del comando che orchestra i benchmark isolati."""

from __future__ import annotations

import sys
import unittest
from unittest.mock import patch

import run_benchmark


class BenchmarkOrchestratorTests(unittest.TestCase):
    """Verifica default e rifiuto dei parametri ambigui."""

    def test_zero_candidate_k_is_rejected(self) -> None:
        arguments = [
            "run_benchmark.py",
            "evaluate",
            "--run-name",
            "unit_zero",
            "--candidate-k",
            "0",
        ]
        with patch.object(sys, "argv", arguments):
            with self.assertRaisesRegex(SystemExit, "candidate-k"):
                run_benchmark.main()

    def test_missing_candidate_k_uses_profile_default(self) -> None:
        arguments = [
            "run_benchmark.py",
            "evaluate",
            "--profile",
            "smoke",
            "--run-name",
            "unit_default",
        ]
        with patch.object(sys, "argv", arguments), patch.object(
            run_benchmark,
            "run",
        ) as mocked_run:
            run_benchmark.main()

        command = mocked_run.call_args.args[0]
        candidate_position = command.index("--candidate-k") + 1
        self.assertEqual(command[candidate_position], "50")


if __name__ == "__main__":
    unittest.main()
