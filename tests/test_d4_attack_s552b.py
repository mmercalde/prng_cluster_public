"""[s552b] Attack on the B166 (d4) fix round s550a: Beta round 5's Q3, Q4, Q5 counterexamples
rebuilt from the review text (driver: tests/s552b_driver.py, which replaces
s550a's injection hooks with its own), plus the next write after each new check.

Each run case is a real Step 1 run process (the B123 harness: only the coordinator and the
sieve are stubbed). At the loss the lock file is replaced by rename and a real second process
takes the folder and keeps it. Judged two ways: the sha256 of every file under the run folder
and the checkpoint root before and after (as s418a/s550a), AND the tracer's own write events
after the loss (open for writing, rename, mkdir, SQL INSERT/CREATE/COMMIT, ...), which also
see a write that leaves the bytes equal.

Wrong behaviour that is not this attack's to fix: xfail(strict=True). CPU only, no network,
synthetic data only. Nothing here measures hit rate.
"""
import hashlib
import json
import os
import signal
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
DRV = str(HERE / "s552b_driver.py")
LOST = "B148_CAUSE=checkpoint_folder_lock_lost"


def run(tmp_path, *args):
    d = tmp_path
    r = subprocess.run([sys.executable, DRV, "run", "--tree", str(REPO), "--tmp", str(d / "t"),
                        "--ckpt-root", str(d / "ck"), "--log", str(d / "log.jsonl"),
                        "--loss-report", str(d / "loss.json"), *map(str, args)],
                       capture_output=True, text=True, timeout=600, cwd=str(d))
    res = {"rc": r.returncode, "out": r.stdout + r.stderr}
    res["refused"] = [ln for ln in res["out"].splitlines() if "REFUSED B148_CAUSE" in ln]
    log = [json.loads(x) for x in open(d / "log.jsonl")] if (d / "log.jsonl").exists() else []
    res["log"] = log
    res["injected"] = [e for e in log if e["kind"] == "INJECT"]
    res["after_loss"] = [e for e in log if e["kind"] == "EVENT" and e["after_loss"]]
    lp = d / "loss.json"
    if lp.exists():
        loss = json.loads(lp.read_text())
        after = {}
        for top in (d / "t", d / "ck"):
            for q in sorted(top.rglob("*")):
                if q.is_file() and q.name != "checkpoint.lock":
                    after[str(q)] = hashlib.sha256(q.read_bytes()).hexdigest()
        before = loss["snapshot"]
        res["changed"] = sorted(os.path.relpath(k, d) for k in set(before) | set(after)
                                if before.get(k) != after.get(k))
        res["x_line"] = loss["x_line"]
        try:
            os.kill(loss["x_pid"], 0)
            res["x_alive"] = True
            os.kill(loss["x_pid"], signal.SIGKILL)
        except OSError:
            res["x_alive"] = False
    return res


def uncredited(tmp_path):
    db = tmp_path / "t" / "prng_analysis.db"
    if not db.exists():
        return []
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        return [r[0] for r in con.execute("select reason_code from step1_uncredited_attempt")]
    except sqlite3.OperationalError:
        return []
    finally:
        con.close()


def _targets(events):
    out = []
    for e in events:
        t = e["target"]
        out.append(f"{e['what']} {t if isinstance(t, str) else t}")
    return out


# ================================================================== Q3 rebuilt (three failures)
Q3_CASES = [
    ("path-rename-eio", "trial-end optimal_window_config.json", []),
    ("open-enospc", "trial-end optimal_window_config.json", []),
    ("surv-rename-eio", "trial-end bidirectional_survivors.json", ["--survivors"]),
]


@pytest.mark.parametrize("search", [True, False], ids=["search", "no-search"])
@pytest.mark.parametrize("q3, where, extra", Q3_CASES, ids=[c[0] for c in Q3_CASES])
def test_q3_failure_after_takeover_writes_no_ledger_row_and_no_sql(tmp_path, q3, where, extra,
                                                                    search):
    """Beta R5 Q3, rebuilt: the check passes, the lock is lost (second process TAKEN), then the
    callback's next file operation fails. Required: rc 1, exactly one REFUSED line with the lost
    cause, printed by the record_uncredited entry check; no step1_uncredited_attempt row; and
    the tracer sees NO SQL write and no write outside the callback's own .tmp after the loss
    (stronger than a file-hash compare: an idempotent CREATE ... IF NOT EXISTS is seen too)."""
    r = run(tmp_path, "--two-trials", "--lose-after-where", where, "--q3", q3, *extra,
            *(["--search"] if search else []))
    assert r["injected"], r["out"][-1500:]
    assert r["x_line"] == "TAKEN" and r["x_alive"]
    assert r["rc"] == 1 and len(r["refused"]) == 1, (r["rc"], r["refused"], r["out"][-1500:])
    assert r["refused"][0].startswith(
        f"[B123-D4-LOCK] search ledger non-certifying record: REFUSED {LOST}"), r["refused"]
    assert uncredited(tmp_path) == []
    sql = [e for e in r["after_loss"] if e["what"] == "sql"]
    assert sql == [], _targets(sql)
    other = [e for e in r["after_loss"] if e["what"] != "sql"
             and not str(e["target"]).endswith(".tmp")
             and not (isinstance(e["target"], list) and str(e["target"][0]).endswith(".tmp"))]
    assert other == [], _targets(other)
    assert [c for c in r["changed"] if not c.endswith(".tmp")] == [], r["changed"]


@pytest.mark.parametrize("search", [True, False], ids=["search", "no-search"])
@pytest.mark.parametrize("q3, where, extra", Q3_CASES, ids=[c[0] for c in Q3_CASES])
def test_q3_control_intact_lock_records_search_raised(tmp_path, q3, where, extra, search):
    """The intact-lock control for each failure: no loss, the same failure; the search raised,
    so the non-certifying `search_raised` row is written; no REFUSED line; non-zero exit."""
    r = run(tmp_path, "--two-trials", "--q3", q3, "--q3-always", *extra,
            *(["--search"] if search else []))
    assert r["injected"], r["out"][-1500:]
    assert "changed" not in r
    assert r["refused"] == [], r["refused"]
    assert r["rc"] != 0
    assert uncredited(tmp_path) == ["search_raised"]


# ================================================================== Q4 rebuilt
def test_q4_loss_at_finalizer_return_no_pair_no_event(tmp_path):
    """Beta R5 Q4, rebuilt: the real finalizer publishes and returns, then the loss. Required: rc
    1, one REFUSED line from the settings-pair check; no step1_published_trials* file; the tracer
    sees no write event at all after the loss; the current generation is intact."""
    r = run(tmp_path, "--two-trials", "--survivors", "--search", "--q4", "finalizer-return")
    assert r["x_line"] == "TAKEN" and r["x_alive"]
    assert r["rc"] == 1 and len(r["refused"]) == 1, (r["rc"], r["refused"], r["out"][-1500:])
    assert r["refused"][0].startswith(
        f"[B123-D4-LOCK] published-trial settings file: REFUSED {LOST}"), r["refused"]
    acc = tmp_path / "t" / ".s172_accumulator"
    assert sorted(acc.glob("step1_published_trials*/*")) == []
    assert r["after_loss"] == [], _targets(r["after_loss"])
    assert r["changed"] == []
    from utils.run_finalizer import CURRENT_POINTER_NAME
    cur = (acc / CURRENT_POINTER_NAME).resolve()
    assert cur.is_dir() and any(cur.iterdir())


def test_q4_loss_inside_the_study_snapshot_stops_at_the_pair_check(tmp_path):
    """s552b GAP-3 (fixed in s557a, owner 2026-12-22 3:24 PM item 1). The WOIF check sits before
    `_b123_record_published_trials`, whose first act is `read_study_snapshot`: a full copy of the
    run's study file and its side files into a temporary folder and an Optuna load of the copy
    (33-133 ms traced by s552b). A loss inside that read used to let the pair land, the coverage
    check then stopping the run. s557a adds a second check right before the pair loop in
    `write_published_trials_record`: the run now stops there and no file of the pair lands."""
    r = run(tmp_path, "--two-trials", "--survivors", "--search", "--q4", "in-snapshot")
    assert r["x_line"] == "TAKEN" and r["x_alive"]
    assert r["rc"] == 1 and len(r["refused"]) == 1, (r["rc"], r["refused"], r["out"][-1500:])
    assert r["refused"][0].startswith(
        f"[B123-D4-LOCK] published-trial settings file: REFUSED {LOST}"), r["refused"]
    pair = [c for c in r["changed"] if "/step1_published_trials" in c]
    assert pair == [], r["changed"]


# ================================================================== Q5 rebuilt
def test_q5_loss_before_auto_resume_candidate_untouched(tmp_path):
    """Beta R5 Q5, rebuilt: automatic resume, an empty candidate, loss right after the run names
    its folder. Required: rc 1, one REFUSED line from the candidate-open check; the candidate is
    still 0 bytes; no SQL event after the loss."""
    r = run(tmp_path, "--two-trials", "--s552b-auto-resume", "--candidates", "window_opt_123",
            "--q5", "after-set-run-folder")
    assert r["x_line"] == "TAKEN" and r["x_alive"]
    assert r["rc"] == 1 and len(r["refused"]) == 1, (r["rc"], r["refused"], r["out"][-1500:])
    assert r["refused"][0].startswith(
        f"[B123-D4-LOCK] Optuna resume candidate open: REFUSED {LOST}"), r["refused"]
    assert (tmp_path / "t" / "optuna_studies" / "window_opt_123.db").stat().st_size == 0
    assert [e for e in r["after_loss"] if e["what"] == "sql"] == []
    assert r["changed"] == []


def test_q5_second_candidate_protected_when_loss_follows_the_first_check(tmp_path):
    """The next write after the new Q5 check: two empty candidates (A newest, then B). The loss
    comes right after A's check passed, so A's open lands (the check-then-write window: Optuna
    writes its schema into A); B's own check must then stop the run before B is opened. Kills a
    check placed once before the candidate loop, which s550a's single-candidate test cannot."""
    r = run(tmp_path, "--two-trials", "--s552b-auto-resume",
            "--candidates", "window_opt_900,window_opt_800",
            "--lose-after-where", "Optuna resume candidate open")
    assert r["x_line"] == "TAKEN" and r["x_alive"]
    assert r["rc"] == 1 and len(r["refused"]) == 1, (r["rc"], r["refused"], r["out"][-1500:])
    assert r["refused"][0].startswith(
        f"[B123-D4-LOCK] Optuna resume candidate open: REFUSED {LOST}"), r["refused"]
    studies = tmp_path / "t" / "optuna_studies"
    assert (studies / "window_opt_800.db").stat().st_size == 0
    assert [c for c in r["changed"] if "window_opt_800" in c] == []
