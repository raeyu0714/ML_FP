"""CLI regression for issue #1. No Ray or CUDA allocation required."""
import subprocess
import sys
import unittest
from pathlib import Path

CLI = Path(__file__).resolve().parent / "run_hybrid_shared_windows.py"

class ResumeCLI(unittest.TestCase):
    def invoke(self, *args):
        return subprocess.run([sys.executable, str(CLI), *args],
                              capture_output=True, text=True)

    def test_qualified_resume_reaches_required_input_validation(self):
        result = self.invoke("--mode", "qualified-original", "--resume")
        self.assertEqual(result.returncode, 2)
        self.assertIn("qualified-original mode requires explicit values", result.stderr)
        self.assertNotIn("resume is not implemented", result.stderr)

    def test_fixture_resume_stays_rejected(self):
        result = self.invoke("--mode", "fixture", "--resume")
        self.assertEqual(result.returncode, 2)
        self.assertIn("--resume requires --mode qualified-original", result.stderr)

if __name__ == "__main__":
    unittest.main()
