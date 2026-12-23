"""[B123 d4, row B166; s434a refit, owner 2026-12-19 2:24 PM] The M10 test.

s428a's mutant M10 (`create_new_trial` left out of `OPTUNA_STORAGE_WRITE_METHODS`) survived every
shipped suite: after a lost lock, Optuna's trial row of a NEW trial would be written with no
check, and only the next guarded write (`set_trial_param`) would stop the run, so one trial row
would land. The guard exists (utils/checkpoint_folder_lock.py, `_LockGuardedStorage`); this test
pins it.

Each case runs a real Optuna 4.x study on a SQLite file in a child process. The child takes the
checkpoint-folder lock, puts the production guard round the study's storage
(`guard_optuna_storage`, as window_optimizer_bayesian.py does), finishes one trial through the
guard, then loses the lock (a new file renamed over `checkpoint.lock`, the one loss an OFD lock
has while its holder lives) right before `create_new_trial`, three ways:

* `direct`: the storage's `create_new_trial` is called itself;
* `ask`: `study.ask()` (whose first storage write is `create_new_trial`; no WAITING trial);
* `optimize`: a `study.optimize` callback loses the lock after trial 0 is told, so the next
  write is the loop's `create_new_trial` for trial 1.

Asserted: rc 1, one REFUSED line naming `Optuna storage create_new_trial`, nothing printed after
the loss, and the study has exactly the one trial it had before the loss (counted with sqlite3,
which writes nothing).

CPU only, synthetic. Nothing here measures hit rate.
"""
import os
import sqlite3
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
L = pytest.importorskip("utils.checkpoint_folder_lock")
pytest.importorskip("optuna")

CHILD = textwrap.dedent(f"""
    import os, sys
    sys.path.insert(0, {str(ROOT)!r})
    import optuna
    from utils import checkpoint_folder_lock as L
    d, url, mode = sys.argv[1], sys.argv[2], sys.argv[3]
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    L.take_checkpoint_folder_lock(d, run_id='m10', role='fresh')
    study = optuna.create_study(storage=url, study_name='m10', direction='maximize')
    L.guard_optuna_storage(study, d)

    def lose():
        lock = os.path.join(d, 'checkpoint.lock')
        tmp = lock + '.new'
        open(tmp, 'w').close()
        os.rename(tmp, lock)
        print('LOST', flush=True)

    def objective(trial):
        return float(trial.suggest_int('x', 0, 9))

    if mode == 'optimize':
        def cb(study, frozen):
            if frozen.number == 0:
                lose()
        study.optimize(objective, n_trials=2, callbacks=[cb])
    else:
        t = study.ask()
        study.tell(t, objective(t))
        lose()
        if mode == 'direct':
            study._storage.create_new_trial(study._study_id)
        else:
            study.ask()
    print('WROTE', flush=True)
""")


def _trials(db):
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        return con.execute("SELECT number, state FROM trials ORDER BY number").fetchall()
    finally:
        con.close()


@pytest.mark.parametrize("mode", ["direct", "ask", "optimize"])
def test_m10_a_loss_right_before_create_new_trial_leaves_no_new_trial_row(tmp_path, mode):
    d = tmp_path / ".s172_checkpoint" / ("step1_" + "b" * 32)
    db = tmp_path / "study.db"
    r = subprocess.run([sys.executable, "-c", CHILD, str(d), f"sqlite:///{db}", mode],
                       capture_output=True, text=True, timeout=120)
    assert "LOST" in r.stdout, (r.stdout, r.stderr[-2000:])
    refused = [ln for ln in r.stderr.splitlines() if "REFUSED" in ln]
    assert r.returncode == L.LOCK_LOST_EXIT_CODE, (r.returncode, r.stdout, r.stderr[-2000:])
    assert len(refused) == 1, r.stderr[-2000:]
    assert "Optuna storage create_new_trial" in refused[0], refused[0]
    assert "WROTE" not in r.stdout
    rows = _trials(db)
    assert len(rows) == 1, f"a new trial row landed after the loss: {rows}"
    assert rows[0][0] == 0
