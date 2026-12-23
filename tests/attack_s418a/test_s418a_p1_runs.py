"""[s418a attack, d4 round 2 of 2; row B166] P1 judged by outcome (owner 2026-12-19 08:49), with
this attack's own harness (`tests/attack_s418a/s418a_writes.py`: an audit-hook and SQLite-trace
write tracer; the loss is injected right before a chosen write, right after a chosen check, or in
a chosen trial's sieve). Each case is a real Step 1 run process (the B123 harness: only the
coordinator and the sieve are stubbed), a real second process takes the folder at the loss and
keeps it, and the sha256 of every file under the run's working folder and the checkpoint root
(checkpoint.lock excepted) at the loss is compared with the same files after the run has ended.

Wrong behaviour: `xfail(strict=True, raises=AssertionError)`. MEASUREMENT: a plain test pinning
what was measured. CPU only, no network. Nothing here measures hit rate.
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
REPO = HERE.parent.parent
DRV = str(HERE / "s418a_writes.py")
PY = sys.executable


def _run(tmp_path, *args):
    d = tmp_path
    r = subprocess.run([PY, DRV, "run", "--tree", str(REPO), "--tmp", str(d / "t"),
                        "--ckpt-root", str(d / "ck"), "--log", str(d / "log.jsonl"),
                        "--loss-report", str(d / "loss.json"), *map(str, args)],
                       capture_output=True, text=True, timeout=600, cwd=str(d))
    res = {"rc": r.returncode, "out": r.stdout + r.stderr}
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
        res["folder"] = os.path.relpath(loss["folder"], d)
    res["refused"] = [ln for ln in res["out"].splitlines() if "REFUSED B148_CAUSE" in ln]
    return res


def _ledger(tmp_path):
    con = sqlite3.connect(f"file:{tmp_path / 't' / 'prng_analysis.db'}?mode=ro", uri=True)
    q = lambda s: con.execute(s).fetchall()                      # noqa: E731
    return {"uncredited": q("select reason_code from step1_uncredited_attempt"),
            "link": q("select count(*) from step1_chunk_link")[0][0],
            "pending": q("select count(*) from step1_link_pending")[0][0]}


#: [s424a] (the check a loss comes right after, the guard that stops the run next, the files that
#: may change: the one write cluster of that check). Measured on s424a; the s418a BREAK (no check
#: after the publication: rc 0, no REFUSED line, eight more writes) is closed down to these.
#: [s550a, Beta R5 Q4] the publication case no longer allows "anything under .s172_accumulator/":
#: the published-trial settings pair (step1_published_trials/, step1_published_trials_sha256/) has
#: its own check after the finalizer returns, so a loss right after the publication check must not
#: let it land (the settings-pair assertion in the test below); a loss right after that new check
#: lets only the pair land.
#: [s557a, s552b GAP-3; owner 2026-12-22 3:24 PM item 1] a second check of the same name now sits
#: right before the pair loop in write_published_trials_record (after the study snapshot read), so
#: a loss right after the first (WOIF) check stops at the second one and no file of the pair lands.
POST_PUBLICATION = [
    ("publication", "published-trial settings file",
     ("/.s172_accumulator/", "t/bidirectional_survivors_all.npz",
      "t/bidirectional_survivors_binary.npz")),
    ("published-trial settings file", "published-trial settings file", ()),
    ("coverage record (prng_analysis.db)", "search ledger pending and link (prng_analysis.db)",
     ("t/prng_analysis.db",)),
    ("search ledger pending and link (prng_analysis.db)",
     "post-success bidirectional_survivors.json", ("t/prng_analysis.db",)),
    ("post-success bidirectional_survivors.json",
     "results file (save_bidirectional_sieve_results)", ("t/bidirectional_survivors.json",)),
    ("results file (save_bidirectional_sieve_results)", "step1_complete marker", ("t/results/",)),
    ("step1_complete marker", "exhaustive_progress (prng_analysis.db)", ("/step1_complete",)),
    ("exhaustive_progress (prng_analysis.db)", "train_history.json and holdout_history.json",
     ("t/prng_analysis.db",)),
    ("train_history.json and holdout_history.json", "final optimal_window_config.json",
     ("t/train_history.json", "t/holdout_history.json")),
    ("final optimal_window_config.json", "end of the Step 1 run",
     ("t/optimal_window_config.json",)),
]


@pytest.mark.parametrize("where, stops_at, may_change", POST_PUBLICATION,
                         ids=[w[0].split(" (")[0] for w in POST_PUBLICATION])
def test_p1_a_loss_after_a_post_publication_check_lets_one_write_land_then_stops(tmp_path, where,
                                                                                 stops_at,
                                                                                 may_change):
    """[s424a: the s418a BREAK, now a test of the fix; owner 2026-12-19 11:18 AM "closed, or
    brought to me as a stated limit"] Every write after the publication check has its own check
    (WOIF coverage, ledger, post-success survivors, results file, step1_complete marker;
    window_optimizer.py exhaustive_progress, history files, final config, end of the run). A loss
    right after any one check lets only that check's write cluster land (the check-then-write
    window, stated as a limit in READY_s424a); the next check ends the run, rc 1, ONE REFUSED line
    naming it; the second process held the folder throughout; no later file changes."""
    r = _run(tmp_path, "--two-trials", "--survivors", "--search", "--lose-after-where", where)
    assert r["x_line"] == "TAKEN" and r["x_alive"]
    assert r["rc"] == 1 and len(r["refused"]) == 1, (r["rc"], r["refused"], r["out"][-2000:])
    assert r["refused"][0].startswith(f"[B123-D4-LOCK] {stops_at}: REFUSED B148_CAUSE="
                                      f"checkpoint_folder_lock_lost"), r["refused"]
    stray = [c for c in r["changed"] if not any(m in c for m in may_change)]
    assert stray == [], (where, stray)
    # [s550a, Beta R5 Q4] the settings pair lands only in the case of its own check
    # [s557a, GAP-3] and no longer there either: the second check stops the run first
    assert not [c for c in r["changed"] if "/step1_published_trials" in c], r["changed"]
    assert not any(c.endswith("/step1_complete") for c in r["changed"]) or \
        where == "step1_complete marker"


def test_p1_a_loss_after_the_last_check_writes_nothing_more(tmp_path):
    """[s424a] After the run's last check ('end of the Step 1 run') the run writes nothing: a loss
    there changes no file and the run ends 0. This is the one place a replaced lock file is not
    reported, and nothing is written after it (READY_s424a, the limit)."""
    r = _run(tmp_path, "--two-trials", "--survivors", "--search",
             "--lose-after-where", "end of the Step 1 run")
    assert r["x_line"] == "TAKEN" and r["rc"] == 0 and r["refused"] == []
    assert r["changed"] == []


def test_p1_measured_a_loss_inside_create_study_lets_the_whole_study_creation_land(tmp_path):
    """MEASUREMENT for the owner (READY_s414a 'For the owner' 3, the check-then-write window,
    which READY calls 'microseconds, no I/O between them'). The `Optuna create_study` check
    (WOB:2431) is followed by ~0.46 s (untraced; ~0.8 s traced) of schema creation, 22 SQL
    writes. A loss right before the first of them: all 22 land, then the next check stops
    the run (rc 1). The study file did not exist at the loss."""
    r = _run(tmp_path, "--two-trials", "--lose-at-event", 1)
    assert r["x_line"] == "TAKEN"
    assert r["rc"] == 1 and len(r["refused"]) == 1
    assert "Optuna storage set_study_user_attr" in r["refused"][0]
    assert [c for c in r["changed"] if "optuna_studies" in c] == r["changed"]
    assert len(r["changed"]) == 1


def test_p1_measured_a_loss_inside_a_flush_lets_that_transaction_land_and_no_more(tmp_path):
    """MEASUREMENT. A loss right before the flush's first write (after its check, WOIF:867-868):
    the whole member-pair transaction lands (~25-56 ms of writes), then the next check (the
    run record, an Optuna storage write) stops the run; nothing else changes."""
    log = None
    (tmp_path / "trace").mkdir()
    r0 = _run(tmp_path / "trace", "--two-trials")
    for ln in open(tmp_path / "trace" / "log.jsonl"):
        e = json.loads(ln)
        if e["kind"] == "EVENT" and e["at"] and "_flush_npz_incremental" in e["at"][0]:
            log = e["n"]
            break
    assert r0["rc"] == 0 and log
    (tmp_path / "lose").mkdir()
    r = _run(tmp_path / "lose", "--two-trials", "--lose-at-event", log)
    assert r["rc"] == 1 and "Optuna storage set_trial_user_attr" in r["refused"][0]
    assert r["changed"] and all("/incremental_survivors_" in c for c in r["changed"]), r["changed"]


@pytest.mark.parametrize("case", [("--lose-in-sieve", 1, "--raise-when-lost"),
                                  ("--lose-in-sieve", 2, "--raise-when-lost"),
                                  ("--lose-in-sieve", 2),
                                  ("--lose-after-binding", 2)])
def test_p1_search_ledger_writes_nothing_after_a_loss(tmp_path, case):
    """HELD (owner: 'Exercise the search ledger too'). step1_search_id set; the loss is in a
    trial's sieve (then the sieve raises, the path that wrote `search_raised` on s409a), or
    right after trial 2's row binding. Nothing changes after the loss anywhere; the ledger has
    no uncredited, link or pending row; exit 1 with one REFUSED line."""
    r = _run(tmp_path, "--two-trials", "--search", *case)
    assert r["x_line"] == "TAKEN" and r["x_alive"]
    assert r["rc"] == 1 and len(r["refused"]) == 1
    assert r["changed"] == []
    assert _ledger(tmp_path) == {"uncredited": [], "link": 0, "pending": 0}


def test_p1_a_no_loss_run_is_unchanged(tmp_path):
    """HELD (item 10). Without a loss the run publishes, exits 0, prints no REFUSED line."""
    r = _run(tmp_path, "--two-trials", "--survivors")
    assert r["rc"] == 0 and r["refused"] == [] and "changed" not in r
