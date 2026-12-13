"""Model-free checks for the public trauma vision layout and core decisions."""

import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INFER = ROOT / "finalised_pipeline"
EXTRACT = ROOT / "frame_extraction_final"


class PublicLayoutTest(unittest.TestCase):
    def test_entry_points_show_help(self):
        for script in (INFER / "run_trauma.py",
                       EXTRACT / "frame_extractor.py", EXTRACT / "rover_trigger.py"):
            with self.subTest(script=script.name):
                result = subprocess.run([sys.executable, str(script), "--help"],
                                        cwd=script.parent, text=True, capture_output=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("usage:", result.stdout.lower())
                if script.name == "frame_extractor.py":
                    self.assertIn("--fcb-driver", result.stdout)
                    self.assertIn("--flip", result.stdout)

    def test_prompt_and_verdict_without_weights(self):
        sys.path.insert(0, str(INFER))
        try:
            from prompts import parse_injury
            from verdict import aggregate, reported_injury
            from vocab import NOT_ASSESSABLE

            self.assertEqual(parse_injury('{"injury": "Burn"}'), "Burn")
            self.assertEqual(parse_injury("no injury field"), None)
            frames = [
                {"regions": {"Head": {"injury": "None", "visibility": "visible"}}},
                {"regions": {"Head": {"injury": "Open", "visibility": "visible"}}},
            ]
            self.assertEqual(aggregate(frames, none_weight=0.6)["Head"]["injury"], "Open")
            self.assertEqual(reported_injury(NOT_ASSESSABLE), "None")
        finally:
            sys.path.remove(str(INFER))

    def test_model_defaults_are_repo_relative(self):
        for directory in (INFER, EXTRACT):
            with self.subTest(directory=directory.name):
                result = subprocess.run(
                    [sys.executable, "-c",
                     "from config import ROOT, WEIGHTS, HOLDOUT; "
                     "print(ROOT, WEIGHTS, HOLDOUT, sep='\\n')"],
                    cwd=directory, text=True, capture_output=True, check=True,
                )
                self.assertEqual(result.stdout.splitlines(),
                                 [str(ROOT), str(ROOT / "weights"), str(ROOT / "data")])


if __name__ == "__main__":
    unittest.main()
