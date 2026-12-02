import os
import subprocess
import sys
from pathlib import Path

from sentence_transformers import CrossEncoder

ROOT = Path(__file__).resolve().parent.parent


def _run(out, max_steps):
    env = {**os.environ, "STAGE4_TINY": "200"}
    p = subprocess.run(
        [sys.executable, str(ROOT / "stage4_train.py"), "--variant", "main",
         "--max-steps", str(max_steps), "--out", str(out)],
        cwd=ROOT, env=env, capture_output=True, text=True,
    )
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    return p.stdout + p.stderr


def test_train_resumes(tmp_path):
    _run(tmp_path, 4)
    final = tmp_path / "main" / "final"
    assert final.is_dir()
    score = CrossEncoder(str(final)).predict([("a", "b")])
    assert isinstance(float(score[0]), float)

    import shutil
    shutil.rmtree(final)
    log = _run(tmp_path, 6)
    assert "Resuming from" in log
    assert "checkpoint-" in log.split("Resuming from", 1)[1].splitlines()[0]
    assert final.is_dir()
    import json
    assert (tmp_path / "main" / "checkpoint-6").is_dir()
    state = json.loads((tmp_path / "main" / "checkpoint-6" / "trainer_state.json").read_text())
    assert state["global_step"] == 6
