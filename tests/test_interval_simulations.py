"""D-046's simulation acceptance criteria, run as a regression check. Invented data only.

These are engineering checks: their ranges were informed by earlier simulations, so passing them
is not independent evidence that the intervals are valid for real forecasts.
"""

import subprocess
import sys

from pla import paths

SCRIPT = paths.REPO_ROOT / "scripts" / "interval_simulations.py"


def test_acceptance_and_stress_criteria():
    done = subprocess.run(
        [sys.executable, str(SCRIPT), "acceptance"], capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert "All requirements met." in done.stdout
    rows = [line for line in done.stdout.splitlines() if line.startswith(("| a ", "| b ", "| c "))]
    assert len(rows) == 4 + 3 + 9
    assert sum("reported only" in row for row in rows) == 2
