import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


import os
import subprocess

import pytest


@pytest.fixture(scope="session")
def tiny_model_path(tmp_path_factory):
    """Train a tiny Stage 4 verifier (main variant, 4 steps) into a pytest tmp dir."""
    root = Path(__file__).resolve().parent.parent
    out = tmp_path_factory.mktemp("tiny_model")
    env = {**os.environ, "STAGE4_TINY": "200"}
    p = subprocess.run(
        [sys.executable, str(root / "stage4_train.py"), "--variant", "main",
         "--max-steps", "4", "--out", str(out)],
        cwd=root, env=env, capture_output=True, text=True,
    )
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    return str(out / "main" / "final")
