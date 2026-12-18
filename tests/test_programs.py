"""Every example program runs from start to finish."""

import os
import pathlib
import subprocess
import sys

import pytest

FOLDER = pathlib.Path(__file__).parent.parent / "programs"
SOURCE = pathlib.Path(__file__).parent.parent / "src"
# Python on Windows cannot start without SYSTEMROOT
WINDOWS = {key: os.environ[key] for key in ("SYSTEMROOT",) if key in os.environ}


@pytest.mark.parametrize("program", sorted(FOLDER.glob("*.py")), ids=lambda path: path.name)
def test_program_runs(program, tmp_path):
    result = subprocess.run(
        [sys.executable, str(program)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=600,
        encoding="utf-8",
        env={**WINDOWS, "PYTHONPATH": str(SOURCE), "PATH": "", "PYTHONIOENCODING": "utf-8"},
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip()
