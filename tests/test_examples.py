"""The two scripts the README names run to the end, also where stdout cannot encode the bot's messages."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize(("script", "last_line"), [
    ("offline_llm_failure.py", "[Jira writes: 1, issues in Jira: ['TT-1']]"),
    ("offline_dedup_partial.py", "Jira writes: [('comment', 'TT-1')]"),
])
def test_example_runs_when_the_output_is_a_windows_pipe(script, last_line):
    # cp1251 is the encoding of a pipe on a Russian Windows; it has no emoji.
    env = {**os.environ, "PYTHONIOENCODING": "cp1251"}
    run = subprocess.run([sys.executable, ROOT / "examples" / script], env=env, capture_output=True, timeout=120)

    assert run.returncode == 0, run.stderr.decode("utf-8", "replace")
    assert run.stdout.decode("utf-8").split("\n")[-2].strip() == last_line
