"""B109 round B (row B129 items 1, 2, 4 and 13; M1 item 35): a survivor count belongs to its search, a skipped
or older Step 3 costs nothing, a pass is recorded wherever the run started, and an old failure note does not
outlive a pass. l137a, on l126a's start.

The rig is tests/test_watcher_b109_loopback.py's: real run_pipeline, decision log and search ledger in a
temporary directory; the child process, the dataset checks and Telegram are stand-ins. Every root, record and
policy is made up here. Counts are synthetic: nothing here measures hit rate.

ROUND_B_SRC=<another watcher_agent.py> runs the same gates on that source (the base, for the red result)."""
import json
import os
import re
import signal
import sqlite3
import subprocess
import sys
import types
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "tests")]
import test_watcher_b109_loopback as T  # noqa: E402
import test_watcher_b109_round_a as A  # noqa: E402
from test_watcher_b109_loopback import (EXIT, PARAMS, RANGE, SLEEP, Rig, complete, earlier_files, end,  # noqa: E402
                                        killed_in, lines, on, rc0, resync, stop_in_step, sub, switch)
from test_watcher_b109_round_a import again, cli, hung_in, log_lines, other, rig  # noqa: E402

WATCHER = REPO / "agents" / "watcher_agent.py"
SOURCE = Path(os.environ.get("ROUND_B_SRC", WATCHER)).read_text()
LIVE = A.module(SOURCE, "agents.watcher_agent_round_b") if "ROUND_B_SRC" in os.environ else T.WA
LEDGER = T.ledger_mod
ON_BASE = "ROUND_B_SRC" in os.environ


def passes(r):
    return log_lines(r, "loopback_run_passed")


def scored(seeds):
    Path("survivors_with_scores.json").write_text(json.dumps([{"seed": int(x)} for x in seeds]))


def link_row(r, gid, search_id, seed):
    """A link to a search this ledger does not have to hold."""
    r.ledger._insert_idempotent(LEDGER.T_LINK, "coverage_id", r.ledger._link_row(
        search_id=search_id, chunk_id="chk-x", coverage_id=f"cov-{gid}", prng_base=r.first.prng_base,
        modes=r.first.required_modes, iv=(seed, seed + 1000), generation_id=gid,
        counts={"complete": 1, "pruned": 0, "fail": 0, "other": 0}))


def own_child(r):
    r.child = types.MethodType(Rig.child, r)


# ------------------------------------------------------------------ case 1: whose count it is
def foreign(r, what):
    """Another program publishes on the same parent while this Step 1 runs."""
    publish = r.publish
    if what == "no link":
        r.link = lambda gid, seed: None
    elif what == "another search":
        r.link = lambda gid, seed: link_row(r, gid, "s1s-of-another-program", seed)
    elif what == "other seeds in the file":     # the link is this window's, the file's own start is another
        r.publish = lambda own, seed: publish(own, seed + 1000)
        r.link = lambda gid, seed: link_row(r, gid, r.first.search_id, seed - 1000)
    else:                                       # the same search, but the chunk after this window's
        r.publish = lambda own, seed: publish(own, seed + 1000)


def g_count_belongs_to_its_search(W, tmp, mp):
    """The generation has the right parent, but the search database links it to nothing, to another search or
    to another chunk. Few or many survivors: a halt that names both, no new search, none closed."""
    named = {"no link": "linked to no search", "another search": "search s1s-of-another-program",
             "another chunk": "seeds from 6000", "other seeds in the file": "(seeds from 6000)"}
    for what, text in named.items():
        for own in (0, 60):
            r = rig(W, sub(tmp, what + str(own)), mp, [own, 60])
            foreign(r, what)
            r.run()
            why = r.log[-1]["reasoning"]
            assert r.halted and r.steps == [1] and not r.chain() and not r.loops(), (what, own, lines(r))
            assert "could not be counted" in why and text in why and r.first.search_id in why, why
            assert "seeds from 5000" in why and r.ledger.search_state(r.first.search_id) == "open"


def g_count_of_a_window_taken_up_later(W, tmp, mp):
    """The same when WATCHER died after such a Step 1: the next start from Step 1 halts, a start from Step 2
    leaves the window open. A control with the window's own link is judged by both."""
    for what in ("another search", "another chunk", None):
        for start in (1, 2):
            r = rig(W, sub(tmp, f"{what}{start}"), mp, [0 if what else 60, 60], step5=[0, 0])
            foreign(r, what) if what else None
            killed_in(r, 1, 5)
            if what:
                r.restart()
                del r.__dict__["publish" if what == "another chunk" else "link"]
            f = again(r, start=start)
            if start == 2 and what:
                assert f.children == [2, 3, 4, 5] and not passes(r), (what, f)
                f = again(r)
            assert not f.new and not r.loops(), (what, start, lines(r))
            assert f.halted == (what is not None or start == 1), (what, start, f)
            assert ("could not be counted" in r.log[-1]["reasoning"]) == (what is not None), r.log[-1]


def g_linked_short_window_loops_once(W, tmp, mp):
    """Control: the window's own generation, too few survivors: one loop-back, as before."""
    r = rig(W, tmp, mp, [0, 60]).run()
    assert r.steps == [1, 1, 2, 3] and len(r.chain()) == len(r.loops()) == 1 and not r.halted


# ------------------------------------------------------------------ case 2: a skipped Step 3
def skip(W, m, *steps):
    m.setattr(W, "check_output_freshness", lambda step: (step in steps, "stub", False))
    m.setattr(W, "check_step3_history_freshness", lambda params: (True, "stub"))


def g_skipped_step3_costs_nothing(W, tmp, mp):
    """Step 3 is skipped on an old score file that has none of the window's seeds. The run goes on; no
    loop-back is spent, neither now nor at the next start."""
    r = rig(W, sub(tmp, "live"), mp, [60, 60], step5=[0, 0])
    earlier_files(r)
    with mp.context() as m:
        skip(W, m, 3)
        r.run(end=5)
    assert r.steps == [1, 2, 4, 5] and not r.chain() and not r.halted, lines(r)
    f = again(r)
    assert f.children == [1, 2, 3, 4, 5] and not f.new and not f.halted
    for start in (1, 3, 4):                     # WATCHER died after the skip; then a start from `start`
        r = rig(W, sub(tmp, f"died{start}"), mp, [60, 60], step5=[0, 0])
        earlier_files(r)
        with mp.context() as m:
            skip(W, m, 3)
            killed_in(r, 4, 5, when="before")
            if start > 1:
                f = again(r, start=start)
                assert not f.halted and f.children == [4, 5] and not passes(r), (start, f)
        f = again(r)
        assert not f.new and not r.loops(), (start, lines(r))
        assert not any(x["window"].get("step3_counted") for x in log_lines(r, "window_started")), start


def g_skipped_step3_is_not_noted_as_counted(W, tmp, mp):
    """A hand run takes the window over, its Step 3 is skipped, and before its Step 5 ends another program publishes:
    the window is left open, and the note does not say that Step 3 was counted."""
    r = rig(W, tmp, mp, [60, 60], step5=[0, 0])
    earlier_files(r)
    killed_in(r, 1, 5)

    def child(cmd, step):
        if step == 5:
            r.link = lambda gid, seed: link_row(r, gid, "s1s-other", seed)
            r.publish(60, 5000)
        return Rig.child(r, cmd, step)
    r.child = child
    with mp.context() as m:
        skip(W, m, 3)
        assert again(r, start=2).children == [2, 4, 5]
    notes = [x["window"] for x in log_lines(r, "window_started")]
    assert notes[-1]["watcher"].endswith(":left open") and not notes[-1]["step3_counted"], notes[-1]
    assert notes[-1]["step3_skipped"] is False


# ------------------------------------------------------------------ case 3: an older score file
def g_older_score_file_is_not_this_windows(W, tmp, mp):
    """WATCHER died, Steps 2 to 5 passed with the switch off on older survivors, then Step 1 published. The
    score file has one or 59 of its 60 seeds, from an older search over the same interval: a halt, and no
    loop-back spent."""
    for n in (1, 59):
        r = A.unscored(W, sub(tmp, str(n)), mp, True)
        scored([*range(200), *range(5000, 5000 + n)])
        f = again(r)
        assert f.halted and not f.new and not r.loops(), (n, lines(r))
        assert "the later steps have no recorded result" in r.log[-1]["reasoning"]


# ------------------------------------------------------------------ case 4: a pass from a later start
def used_up(W, d, mp, step5):
    """Both loop-backs used and halted at Step 5 of the third window."""
    r = rig(W, d, mp, [60] * 9, step5=[EXIT] * 3 + step5).run(end=5)
    assert len(r.chain()) == 2 and r.halted and "2 of 2 loop-backs used" in r.log[-1]["reasoning"]
    return r


def g_pass_from_a_later_start_counts(W, tmp, mp):
    """A person goes on at Step 5 (or 4, 2), as the halt's text says, and it passes: the pass is recorded, and
    the next failing window gets its loop-back."""
    for start in (5, 4, 2):
        r = used_up(W, sub(tmp, str(start)), mp, [0, EXIT, 0])
        sid = r.chain()[0]
        f = again(r, start=start)
        assert f.children == list(range(start, 6)) and not f.halted
        assert len(passes(r)) == 1, (start, lines(r))
        rec = passes(r)[0]
        assert rec["new_search_id"] == sid and rec["loopbacks_used"] == 0
        assert rec["record_sha256"] == W._loopback_record_sha256(rec)
        assert rec["model"]["sha256_after"] != rec["model"]["sha256_before"]
        assert lines(r)[-2:] == ["loopback_run_passed", "proceed"]
        f = again(r)
        assert f.new == 1 and not f.halted and r.loops()[-1]["attempt"] == 1, lines(r)


def g_no_pass_without_a_model(W, tmp, mp):
    """Controls: Step 5 skipped, or it wrote no model: the count stays."""
    for how in ("skipped", "no model"):
        r = used_up(W, sub(tmp, how), mp, [EXIT])
        counts = lines(r).count("own_survivors_enough")
        with mp.context() as m:
            if how == "skipped":
                skip(W, m, 5)
            else:
                rc0(r, lambda: None)
            f = again(r, start=5)
        assert not f.halted and not passes(r), (how, lines(r))
        assert how != "skipped" or lines(r).count("own_survivors_enough") == counts, "nothing to count"
        own_child(r)
        r.step5 = [EXIT]
        f = again(r)
        assert not f.new and f.halted and "2 of 2 loop-backs used" in r.log[-1]["reasoning"], how


def g_no_pass_on_survivors_of_others(W, tmp, mp):
    """A late run's Step 5 passes, but not for a window of the selected search: too few own survivors, own
    ones that were never scored, a generation of another search, an older generation than the window's, one
    that appeared during the run, or a window another running WATCHER has. No pass is recorded."""
    def start4(r):
        return again(r, start=4)

    r = rig(W, sub(tmp, "short"), mp, [], step5=[0])
    earlier_files(r)
    r.publish(10, 5000)
    scored(r.seeds)
    start4(r)
    r2 = rig(W, sub(tmp, "unscored"), mp, [], step5=[0])
    earlier_files(r2)
    r2.publish(60, 5000)
    start4(r2)
    r3 = rig(W, sub(tmp, "foreign"), mp, [], step5=[0])
    earlier_files(r3)
    r3.link = lambda gid, seed: link_row(r3, gid, "s1s-other", seed)
    r3.publish(60, 5000)
    scored(r3.seeds)
    start4(r3)
    r4 = rig(W, sub(tmp, "older"), mp, [60], step5=[0])
    earlier_files(r4)
    r4.publish(60, 5000)
    scored(r4.seeds)
    killed_in(r4, 1, 5, when="before")
    start4(r4)
    r5 = rig(W, sub(tmp, "changed"), mp, [], step5=[0])
    earlier_files(r5)
    r5.publish(60, 5000)
    scored(r5.seeds)

    def child(cmd, step):
        if step == 4:
            r5.publish(60, 6000)
            scored(r5.seeds)
        return Rig.child(r5, cmd, step)
    r5.child = child
    start4(r5)
    r6 = rig(W, sub(tmp, "running"), mp, [60], step5=[0])
    earlier_files(r6)
    p = hung_in(r6, 4, 5, [])
    try:
        start4(r6)
    finally:
        end(p)
    r7 = rig(W, sub(tmp, "unreadable"), mp, [], step5=[0])
    earlier_files(r7)
    r7.publish(60, 5000)
    scored(r7.seeds)

    def spoil(cmd, step):
        if step == 5:
            with open(".s172_accumulator/current/provenance.json", "a") as f:
                f.write(" ")
        return Rig.child(r7, cmd, step)
    r7.child = spoil
    start4(r7)
    for name, x in dict(short=r, unscored=r2, foreign=r3, older=r4, changed=r5, running=r6, unreadable=r7).items():
        mp.chdir(x.tmp)
        assert x.steps[-2:] == [4, 5] and not x.halted and not passes(x), (name, lines(x))
    r = rig(W, sub(tmp, "control"), mp, [], step5=[0])      # nothing wrong with it: recorded
    earlier_files(r)
    r.publish(60, 5000)
    scored(r.seeds)
    start4(r)
    assert len(passes(r)) == 1


# ------------------------------------------------------------------ case 5: an old failure note
def failed_and_stopped(W, d, mp, own=(60, 60, 60), at=5, step5=(EXIT, 0, 0)):
    r = rig(W, d, mp, list(own), step5=list(step5))
    earlier_files(r)
    stop_in_step(r, at, "halt_file")
    r.run(end=5)
    own_child(r)
    assert lines(r)[-2:] == ["window_failed", "loopback_skipped_stop"], lines(r)
    return r


def g_pass_by_hand_ends_the_failure(W, tmp, mp):
    """A stop during the failing Step 5; a person repairs it and Step 5 passes, with the switch on or off in
    between. The next start keeps the search."""
    for mode in ("on", "off"):
        r = failed_and_stopped(W, sub(tmp, mode), mp)
        switch(r.tmp, mode)
        assert again(r, start=5).children == [5] and not r.halted
        switch(r.tmp, "on")
        f = again(r)
        assert not f.new and not f.halted and f.children == [1, 2, 3, 4, 5], (mode, lines(r))
        assert r.ledger.search_state(r.first.search_id) == "open"
        assert lines(r).count("window_settled") == (mode == "off")
        assert len(passes(r)) == (2 if mode == "on" else 1)


def g_pass_on_older_rows_saves_nothing(W, tmp, mp):
    """Controls (owner, 2026-12-08). Too few own survivors, then Steps 2 to 5 passed on the older rows: still
    replaced, whatever the switch was. Also if Step 5 passed with the switch off, but before a new failure;
    and if the current generation was never scored."""
    for mode in ("on", "off"):
        r = failed_and_stopped(W, sub(tmp, mode), mp, own=(10, 60), at=1, step5=(0, 0))
        switch(r.tmp, mode)
        assert not again(r, start=2).halted
        switch(r.tmp, "on")
        f = again(r)
        assert f.new == 1 and not f.halted and "window_settled" not in lines(r), (mode, lines(r))
    r = failed_and_stopped(W, sub(tmp, "unscored"), mp)
    switch(r.tmp, "off")
    assert not again(r, start=5).halted
    scored(range(200))
    switch(r.tmp, "on")
    assert again(r).new == 1, lines(r)
    r = failed_and_stopped(W, sub(tmp, "no_pass_at_all"), mp)
    assert again(r).new == 1, lines(r)
    r = failed_and_stopped(W, sub(tmp, "only_to_step4"), mp)     # switch off, but Step 5 was not run
    switch(r.tmp, "off")
    assert again(r, start=2, end=4).children == [2, 3, 4]
    switch(r.tmp, "on")
    assert again(r).new == 1 and "window_settled" not in lines(r), lines(r)
    r = failed_and_stopped(W, sub(tmp, "no_model"), mp, step5=(EXIT, 0))
    rc0(r, lambda: None)                        # switch on: Step 5 exits 0 and wrote no model
    assert not again(r, start=5).halted and not passes(r)
    own_child(r)
    assert again(r).new == 1 and "window_settled" not in lines(r), lines(r)
    r = failed_and_stopped(W, sub(tmp, "failed_again"), mp, step5=(EXIT, 0, EXIT, 0))
    switch(r.tmp, "off")
    again(r, start=5)
    assert r.step5 == [EXIT, 0]
    switch(r.tmp, "on")
    f = again(r)                                # Step 1's next chunk; its Step 5 fails: that is a new failure
    assert f.new == 1 and lines(r).count("window_settled") == 1, lines(r)


def g_only_a_valid_pass_of_this_search_settles(W, tmp, mp):
    """A failed window stays failed after the pass of another search, or a pass record that was edited."""
    r = failed_and_stopped(W, tmp, mp)
    sid, log = r.first.search_id, tmp / "watcher_decisions.jsonl"
    failed = log.read_text()
    for search, edited, open_ in (("s1s-other", False, True), (sid, True, True), (sid, False, False)):
        rec = {"action": "loopback_run_passed", "new_search_id": search, "loopbacks_used": 0, "watcher": "1:1"}
        rec["record_sha256"] = W._loopback_record_sha256(rec)
        if edited:
            rec["watcher"] = "2:2"
        log.write_text(failed + json.dumps(rec) + "\n")
        assert bool(W.unfinished_loopback(str(log), sid)) == open_, (search, edited)


# ------------------------------------------------------------------ case 6: health retries
def g_health_retries_turn_it_off(W, tmp, mp):
    """Retries above 0: one ERROR line, no loop-back, nothing written by the loop-back. 0, or no health check at
    all: as before."""
    for retries, available in ((1, True), (0, True), (1, False)):
        d = sub(tmp, f"{retries}{available}")
        r = rig(W, d, mp, [0, 60])
        pol = json.loads((d / "watcher_policies.json").read_text())
        pol["training_diagnostics"] = {"severity_thresholds": {"critical": {"max_retries": retries}}}
        (d / "watcher_policies.json").write_text(json.dumps(pol))
        errors = []
        with mp.context() as m:
            m.setattr(W, "TRAINING_HEALTH_CHECK_AVAILABLE", available)
            m.setattr(W.logger, "error", lambda x, *a, **k: errors.append(x % a if a else x))
            r.run()
        off = retries > 0 and available
        assert len(r.chain()) == (not off) and r.steps == ([1, 2, 3] if off else [1, 1, 2, 3]), (retries, r.steps)
        assert len([e for e in errors if "[B109]" in e and "retries are 1" in e]) == off, errors
        assert not off or (set(lines(r)) == {"proceed"} and "watcher" not in r.log[0] and not (d / "logs").exists())


# ------------------------------------------------------------------ case 7: hashes and trials
def g_a_passing_count_names_its_files(W, tmp, mp):
    """Rule 9. Steps 1 and 3 passed: one line each, with the sha256 of every file the count read. The Step 5
    loop-back carries those of the count that gave its start seed."""
    r = rig(W, tmp, mp, [60, 60], step5=[EXIT, 0])
    hashes = {}

    def child(cmd, step):
        if step == 5 and not hashes:
            for p in (*Path(".s172_accumulator/current").resolve().iterdir(), Path("survivors_with_scores.json")):
                hashes[p.name] = T.sha(p)
        return Rig.child(r, cmd, step)
    r.child = child
    r.run(end=5)
    one, three = log_lines(r, "own_survivors_enough")[:2]
    assert len(log_lines(r, "own_survivors_enough")) == 4 and len(hashes) == 3
    assert (one["step"], three["step"]) == (1, 3) and one["own_survivors"] == three["own_survivors"] == 60
    got = [{Path(e["file"]).name: e["sha256"] for e in x["evidence"]} for x in (one, three, r.loops()[0])]
    assert got[0] == {"provenance.json": hashes["provenance.json"]} and got[1] == got[2] == hashes
    assert len(r.loops()[0]["evidence"]) == len(hashes)
    assert one["search_id"] == r.first.search_id and r.loops()[0]["trigger"] == "step5_all_families_failed"


def g_new_search_keeps_the_trial_count(W, tmp, mp):
    """WATCHER died; the next start brings another trial count. The new search has the old one's, in the database
    and in the child's command. An explicit number in the policy still wins."""
    for explicit, want in ((None, 1), (7, 7)):
        r = rig(W, sub(tmp, str(explicit)), mp, [0, 60], policy=on(window_trials=explicit))
        killed_in(r, 1, 3)
        r.restart().agent.run_pipeline(1, 3, {**PARAMS, "window_trials": 9})
        assert len(r.chain()) == 1 and not r.halted, lines(r)
        cmd = r.argv[0][1]
        assert r.ledger.get_search(r.chain()[0]).trials_per_chunk == want
        assert cmd[cmd.index("--trials") + 1] == str(want), cmd


# ------------------------------------------------------------------ a stop during the wait for the database
def g_stop_during_the_wait_is_honoured(W, tmp, mp):
    """Another program holds the search database when WATCHER wants to open the new search; the stop comes
    meanwhile. Nothing is opened, closed or counted, and the next start goes on there."""
    r = rig(W, tmp, mp, [0, 60], step5=[0])
    real, held = LEDGER.Step1SearchLedger.open_search, []

    def open_(self, **kw):
        ready = A.CTX.Event()

        def hold():
            c = sqlite3.connect(r.ledger.db_path, isolation_level=None)
            c.execute("BEGIN IMMEDIATE")
            ready.set()
            SLEEP(0.3)
            (tmp / "halt").write_text("operator stop")
            SLEEP(0.3)
            os._exit(0)
        p = A.CTX.Process(target=hold)
        p.start()
        assert ready.wait(20)
        held.append(1)
        try:
            return real(self, **kw)
        finally:
            p.join()
    with mp.context() as m:
        m.setattr(LEDGER.Step1SearchLedger, "open_search", open_)
        r.run(end=5)
    assert held == [1] and r.steps == [1] and not r.chain(), "a search was opened after the stop"
    assert r.ledger.search_state(r.first.search_id) == "open" and not r.loops()
    skipped = log_lines(r, "loopback_skipped_stop")
    assert len(skipped) == 1 and "stopped by the halt file; no search was closed or opened" in skipped[0]["reasoning"]
    f = again(r)
    assert f.new == 1 and f.children == [1, 2, 3, 4, 5] and r.loops()[0]["attempt"] == 1 and not f.halted


def g_stop_before_the_wait_does_not_wait(W, tmp, mp):
    """A stop that is already there: the database is not even asked for a new search."""
    r, asked = rig(W, tmp, mp, [0, 60]), []
    freeze = W.p05_freeze_dataset

    def late(run_label="x"):
        if run_label == "watcher_loopback":
            (tmp / "halt").write_text("operator stop")
        return freeze(run_label)
    mp.setattr(W, "p05_freeze_dataset", late)
    mp.setattr(LEDGER.Step1SearchLedger, "open_search", lambda self, **kw: asked.append(1))
    r.run()
    assert not asked and not r.chain() and log_lines(r, "loopback_skipped_stop")


def g_stop_at_every_statement(W, tmp, mp):
    """The stop comes right before the k-th statement of opening the new search. Either it is honoured and
    nothing changed, or the replacement is complete; never half. The next start makes it one loop-back in all."""
    real, seen, honoured = LEDGER.Step1SearchLedger.open_search, [], []

    def stopping(r, k):
        def open_(self, **kw):
            connect, n = self._connect, [0]

            def traced():
                def look(sql):
                    n[0] += 1
                    seen.append(n[0])
                    if n[0] == k:
                        (r.tmp / "halt").write_text("operator stop")
                c = connect()
                c.set_trace_callback(look)
                return c
            self._connect = traced
            try:
                return real(self, **kw)
            finally:
                del self._connect
        return open_
    k = 0
    while not k or k <= max(seen):
        r = rig(W, sub(tmp, str(k)), mp, [0, 60], step5=[0])
        with mp.context() as m:
            m.setattr(LEDGER.Step1SearchLedger, "open_search", stopping(r, k))
            r.run(end=5)
        if k:
            state = (r.ledger.search_state(r.first.search_id), len(r.chain()), len(r.loops()))
            assert state in (("open", 0, 0), ("closed", 1, 1)), (k, state)
            honoured.append(not state[1])
            f = again(r)
            assert len(r.chain()) == len(r.loops()) == 1 and not f.halted and passes(r), (k, lines(r))
        k += 1
    assert honoured[0] and not honoured[-1] and honoured == sorted(honoured, reverse=True), honoured


# ------------------------------------------------------------------ one ordinary failure, all the way
PLACES = ("in Step 1, before it published", "after Step 1 published, before the count", "after the note of the failure",
          "after the new search was opened, before its record", "after the record, before the new Step 1")


def walk(W, d, mp, place, between):
    """A search with 10 own survivors (minimum 50); WATCHER is killed at `place`; perhaps a person's start from
    Step 5; the next start from Step 1; the replacement (60 own) passes."""
    r = rig(W, d, mp, [10, 60], step5=[0, 0])
    mp.setattr(W, "notify_telegram", lambda message: r.texts.append(message) is None)
    earlier_files(r)
    r.publish(60, 100)                          # an earlier search's survivors
    at = PLACES.index(place)

    def go(ready):
        log = r.agent._log_decision

        def note(rec):
            if at == 3 and rec["action"] == "loopback_to_step1":
                os.kill(os.getpid(), 9)
            log(rec)
            if (at, rec["action"]) in ((2, "window_failed"), (4, "loopback_to_step1")):
                os.kill(os.getpid(), 9)

        def child(cmd, step):
            if at == 0:
                os.kill(os.getpid(), 9)
            out = Rig.child(r, cmd, step)
            if at == 1:
                os.kill(os.getpid(), 9)
            return out
        r.agent._log_decision, r.child = note, child
        r.run(end=5)
    p = A.CTX.Process(target=go, args=(None,))
    p.start()
    p.join(120)
    assert p.exitcode == -9, p.exitcode
    resync(r, [10, 60] if at == 0 else [60])
    before = lines(r)
    hand = again(r, start=5) if between else None
    after_hand = lines(r)[len(before):]
    f = again(r)
    used = W.loopbacks_used("watcher_decisions.jsonl", r.ledger, r.chain()[0] if r.chain() else r.first.search_id)[0]
    return types.SimpleNamespace(r=r, before=before, hand=hand, after_hand=after_hand, f=f, used=used,
                                 after=lines(r)[len(before) + len(after_hand):])


def g_one_failure_all_the_way(W, tmp, mp):
    """Wherever WATCHER died, with or without a person's start from Step 5 in between: one loop-back in all, one
    pass, on the new search, and the count is 0 again. The person's start works on survivors that are not this
    search's (or too few): its Step 5 passes, and that is not recorded."""
    for i, place in enumerate(PLACES):
        for between in (False, True):
            w = walk(W, sub(tmp, f"{i}{between}"), mp, place, between)
            r, what = w.r, (place, between, w.before, w.after_hand, w.after)
            assert not w.f.halted and w.f.children == [1] * (1 + (i == 0)) + [2, 3, 4, 5], what
            assert len(r.chain()) == 1 and len(r.loops()) == (i != 3), what
            assert [x["new_search_id"] for x in passes(r)] == r.chain() and w.used == 0, what
            assert r.ledger.search_state(r.first.search_id) == "closed", what
            notices = [message for message in w.f.texts if "[LOOP-BACK]" in message]
            assert len(notices) == 1 and "loop-back 1 of 2" in notices[0], what
            assert "own survivors" in notices[0] and "goes on by itself" in notices[0], what
            assert len(log_lines(r, "step1_search_ended")) == 1, what
            assert not between or (w.hand.children == [5] and not w.hand.halted
                                   and "loopback_run_passed" not in w.after_hand), what


# ------------------------------------------------------------------ gates for the surviving mutants of attack 6
def g_step3_that_never_ran_is_not_counted(W, tmp, mp):
    """attack6_aux :162. Step 3 never ran for this window; a hand run starts at Step 4. Later: a halt, no
    loop-back."""
    r = rig(W, tmp, mp, [60, 60], step5=[0, 0])
    earlier_files(r)
    killed_in(r, 2, 5, when="after", done=True)
    r.restart().run(start=4, end=5)
    f = again(r)
    assert f.halted and not f.new, f


def g_two_refused_requests_are_told_once_each(W, tmp, mp):
    """attack6_aux :200."""
    r = rig(W, tmp, mp, [60, 60], step5=[0])
    p = T.left_in_step3(r, "hung")
    try:
        resync(r, [60])
        A.auto_approve(r)
        path = tmp / "pending_approval.json"
        r.restart().agent.config.pending_approval_file = str(path)
        n = len(r.texts)
        for rid in ("r1", "r2", "r1", "r2"):
            path.write_text(json.dumps({"status": "pending", "request_id": rid, "steps_to_run": [1, 2, 3],
                                        "action_required": "x"}))
            r.agent._poll_pending_approval()
        assert len([t for t in r.texts[n:] if "is NOT done" in t]) == 2
    finally:
        end(p)


def g_complete_search_without_a_generation_is_told(W, tmp, mp):
    """attack6_aux :221. Steps 2 to 5 passed on older survivors, the search is complete, nothing was published."""
    r = rig(W, tmp, mp, [60, 60], step5=[0])
    r.publish(60, 100)
    killed_in(r, 1, 5, when="before")
    complete(r)
    switch(tmp, "off")
    r.restart().run(start=2, end=5)
    switch(tmp, "on")
    f = again(r)
    assert f.halted and f.texts, f


def g_proceeds_of_another_watcher_do_not_count(W, tmp, mp):
    """Lines signed by a WATCHER that does not own the window, on the same search: not this window's steps."""
    r = rig(W, tmp, mp, [60])
    killed_in(r, 2, 5, when="before")
    log = tmp / "watcher_decisions.jsonl"
    for sign, want in (({"watcher": "1:1", "search_id": r.first.search_id}, []), ({}, [2, 3, 4, 5])):
        with log.open("a") as f:
            for step in (2, 3, 4, 5):
                f.write(json.dumps({"step": step, "action": "proceed", **sign}) + "\n")
        assert W.unfinished_loopback(str(log), r.first.search_id)["passed_steps"] == want


def g_window_left_open_has_no_owner(W, tmp, mp):
    """A hand run left a short window open and still works. A start from Step 1 judges it, and is not refused."""
    r = rig(W, tmp, mp, [0, 60], step5=[0, 0])
    earlier_files(r)
    killed_in(r, 1, 5)

    def hand(ready):
        def child(cmd, step):
            ready.set()
            [SLEEP(1) for _ in range(120)]
        r.child = child
        r.restart().run(start=4, end=5)
    p = other(hand)
    try:
        resync(r, [60])
        f = again(r)
        assert f.new == 1 and not any("START REFUSED" in t for t in f.texts), f
    finally:
        end(p)


def pinned_rig(W, tmp, mp, own, **settings):
    from miner import dataset_authority as authority

    (tmp / "distributed_config.json").write_text("{}")
    mp.setattr(W, "REPO_ROOT", tmp)
    r = rig(W, tmp, mp, own, policy=on(**settings))
    frozen = W.p05_freeze_dataset()
    frozen.resolution_source = "explicit_version"
    mp.setattr(authority, "resolve_dataset_path", lambda path: frozen)
    mp.setattr(W, "_prepare_step1_dataset_freeze", lambda *a, **k: None)
    mp.setattr(W, "notify_telegram", lambda message: r.texts.append(message) is None)
    return r


@pytest.mark.parametrize("pinned", [False, True])
@pytest.mark.parametrize("timeout,stop", [
    (False, "halt"), (False, "sigterm"), (True, "halt"), (True, "sigterm"), (True, None),
])
def test_database_wait_resumes(pinned, timeout, stop, tmp_path, monkeypatch):
    r = pinned_rig(LIVE, tmp_path, monkeypatch, [0, 60])
    r.agent.config.step1_manifest_pin = pinned
    real_open = LEDGER.Step1SearchLedger.open_search
    real_connect = LEDGER.Step1SearchLedger._connect
    held = []
    parent = os.getpid()

    def open_with_blocker(ledger, **kwargs):
        ready = A.CTX.Event()

        def hold():
            with sqlite3.connect(ledger.db_path, isolation_level=None) as conn:
                conn.execute("BEGIN IMMEDIATE")
                ready.set()
                SLEEP(0.08)
                if stop == "halt":
                    (tmp_path / "halt").write_text("operator stop")
                elif stop == "sigterm":
                    os.kill(parent, signal.SIGTERM)
                SLEEP(0.5)

        process = A.CTX.Process(target=hold)
        process.start()
        try:
            assert ready.wait(10)
            held.append(True)

            def connect(obj):
                connection = real_connect(obj)
                connection.execute(f"PRAGMA busy_timeout={220 if timeout else 3000}")
                return connection

            with monkeypatch.context() as patch:
                patch.setattr(LEDGER.Step1SearchLedger, "_connect", connect)
                return real_open(ledger, **kwargs)
        finally:
            process.join(10)
            assert process.exitcode == 0

    handler = signal.signal(signal.SIGTERM, lambda *_: setattr(r.agent, "_pipeline_running", False))
    try:
        with monkeypatch.context() as patch:
            patch.setattr(LEDGER.Step1SearchLedger, "open_search", open_with_blocker)
            r.run()
    finally:
        signal.signal(signal.SIGTERM, handler)
    assert held == [True] and not r.chain() and r.steps == [1]
    assert len(r.texts) == (timeout and not stop) and r.ledger.search_state(r.first.search_id) == "open"
    assert all("START REFUSED" in t and "stayed busy" in t and "database is locked" in t for t in r.texts)
    halt = tmp_path / "halt"
    assert (halt.read_text() if halt.exists() else None) == ("operator stop" if stop == "halt" else None)
    assert bool(log_lines(r, "loopback_skipped_stop")) == bool(stop)
    assert LIVE.unfinished_loopback(r.agent.config.log_file, r.first.search_id)["trigger"]
    resumed = again(r, end=3)
    assert resumed.children == [1, 2, 3] and resumed.new == 1 and not resumed.halted
    assert r.loops()[0]["attempt"] == 1


def test_skipped_step3_cannot_reset_limit(tmp_path, monkeypatch):
    r = rig(LIVE, tmp_path, monkeypatch, [0, 0, 60, 0], step5=[0])
    earlier_files(r)
    with monkeypatch.context() as patch:
        skip(LIVE, patch, 3)
        r.run(end=5)
    assert r.steps == [1, 1, 1, 2, 4, 5] and not r.halted
    assert not passes(r)
    assert LIVE.loopbacks_used(r.agent.config.log_file, r.ledger, r.chain()[0])[0] == 2
    resumed = again(r, end=3)
    assert resumed.new == 0 and resumed.halted


@pytest.mark.parametrize("stop", ["halt", "safety"])
def test_notice_after_committed_stop(stop, tmp_path, monkeypatch):
    r = pinned_rig(LIVE, tmp_path, monkeypatch, [0, 60])
    r.agent.config.step1_manifest_pin = True
    opener = LIVE.step1_search_cli

    def open_then_stop(*args, **kwargs):
        record = opener(*args, **kwargs)
        if stop == "halt":
            (tmp_path / "halt").write_text("operator stop")
        else:
            patch.setattr(LIVE, "check_safety", lambda: False)
        return record

    with monkeypatch.context() as patch:
        patch.setattr(LIVE, "step1_search_cli", open_then_stop)
        if stop == "safety":
            patch.setattr(LIVE, "check_safety", LIVE.check_safety)
        r.run()
    assert len(r.chain()) == 1 and r.steps == [1]
    notices = [text for text in r.texts if "SEARCH ENDED" in text]
    assert len(notices) == 1
    assert "own survivors" in notices[0] and "loop-back 1 of 2" in notices[0]
    assert "goes on by itself" in notices[0]
    assert not any("SEARCH ENDED" in text for text in again(r, end=3).texts)


# ------------------------------------------------------------------ [l161a] the shipped policy, real dataset
# versions and the real rule for a single run (the rig above replaces both)
FREEZE, RESOLVE = LIVE.p05_freeze_dataset, LIVE.p05_resolve_dataset_path
SINGLE = getattr(LIVE, "_run_meant_as_single", None)      # None: a source from before the rule


def release(tmp, day, rows):
    """A made-up dataset version and the pointer to it, in the test's folder."""
    import hashlib
    from miner import dataset_authority as da
    raw = json.dumps([{"draw_index": i, "draw": i % 1000} for i in range(rows)]).encode()
    digest, stamp = hashlib.sha256(raw).hexdigest(), f"202612{day:02d}T000000000000Z"
    version = f"{Path(da.LEGACY_ALIAS_NAME).stem}-{stamp}-{digest[:12]}"
    (tmp / f"{version}.json").write_bytes(raw)
    (tmp / da.POINTER_MANIFEST_NAME).write_text(json.dumps(dict(
        manifest_schema_version=1, version_id=version, filename=f"{version}.json", sha256=digest,
        size_bytes=len(raw), record_count=rows, dataset_lineage_id="made-up", published_utc=stamp,
        predecessor_sha256=None, first_draw=None, last_draw=None)))
    (tmp / da.LEGACY_ALIAS_NAME).write_text("[]")
    return version


@pytest.fixture
def shipped(tmp_path, monkeypatch):
    from miner import dataset_authority as da

    def make(own, *, seeds=RANGE, pins=None, step5=(0,) * 6, params=PARAMS, **top):
        r = rig(LIVE, tmp_path, monkeypatch, own, step5=list(step5))
        policy = json.loads((REPO / "watcher_policies.json").read_text())
        (tmp_path / "watcher_policies.json").write_text(json.dumps({**policy, **top}))
        (tmp_path / "distributed_config.json").write_text("{}")
        (tmp_path / "agent_manifests").symlink_to(REPO / "agent_manifests")
        for name, value in (("REPO_ROOT", tmp_path), ("p05_freeze_dataset", FREEZE),
                            ("p05_resolve_dataset_path", RESOLVE), ("_run_meant_as_single", SINGLE)):
            monkeypatch.setattr(LIVE, name, value, raising=False)
        monkeypatch.setattr(da, "_active_execution_set", lambda: None)
        r.v1 = release(tmp_path, 1, 50)
        f = da.resolve_dataset_path(str(tmp_path / da.LEGACY_ALIAS_NAME))
        r.ledger.close_search(r.first.search_id, "the rig's own record")
        final = LIVE._step1_cli_final_params(r.agent, params, pins)
        r.first, _ = r.ledger.open_search(
            configuration=LIVE.step1_presented_configuration(final, pins), range_start=seeds[0],
            range_end_exclusive=seeds[1], opened_reason="operator", opened_by_ref="t", repository_commit="t",
            dataset=dict(dataset_version_id=f.version_id, dataset_sha256=f.sha256,
                         input_manifest_sha256=f.manifest_sha256, dataset_lineage_id=f.dataset_lineage_id))
        r.pins, child = pins, r.child

        def with_step6(cmd, step):
            if step == 6:
                Path("predictions").mkdir(exist_ok=True)
                Path("predictions/next_draw_prediction.json").write_text(json.dumps({"made_up": "x" * 200}))
            return child(cmd, step)
        r.child = with_step6
        return r

    da.clear_frozen_dataset()
    yield make
    da.clear_frozen_dataset()


def value_of(argv, flag):
    return Path(argv[argv.index(flag) + 1]).name.removesuffix(".json")


def test_step6_predicts_from_the_newest_draws(shipped, tmp_path, caplog):
    r = shipped([60, 60])
    v2 = release(tmp_path, 2, 51)
    r.run(end=6)
    assert r.steps == [1, 2, 3, 4, 5, 6] and not r.halted
    assert value_of(r.argv[0][1], "--lottery-file") == r.v1 and value_of(r.argv[-1][1], "--lottery-history") == v2
    assert len([m for m in caplog.messages if "keeps its own dataset version" in m and v2 in m]) == 1
    v3 = release(tmp_path, 3, 52)           # the next run of the same process: the newest at ITS start
    r.run(end=6)
    assert value_of(r.argv[6][1], "--lottery-file") == r.v1 and value_of(r.argv[-1][1], "--lottery-history") == v3


@pytest.mark.parametrize("route,end,loops", [("run", 1, False), ("run", 3, False), ("run", 4, False), ("run", 5, True),
                                             ("poll", 5, False), ("approve", 5, True)])
def test_a_single_run_opens_no_next_search(route, end, loops, shipped, tmp_path, monkeypatch):
    test_mode = {"test_mode": True, "auto_approve_in_test_mode": True} if route == "poll" else {}
    r = shipped([10] * 4, params=PARAMS if route == "run" else {}, **test_mode)
    if route == "run":
        r.run(end=end)
    else:
        A.ask(r, [1, end])
        r.agent._poll_pending_approval() if route == "poll" else cli(LIVE, r, monkeypatch, "--approve")
    assert len(r.chain()) == (3 if loops else 0) and r.halted == loops, r.steps
    assert r.steps == ([1] * 4 if loops else list(range(1, end + 1)))
    assert loops or r.ledger.search_state(r.first.search_id) == "open"
    # what it left: the failed window is noted, and the next full start opens the next search for it
    assert loops or [x["action"] for x in r.log if "window" in x["action"]] == ["window_started", "window_failed"]
    if route == "run" and not loops:
        f = again(r, end=5)
        assert f.new == 3 and f.children == [1] * 3 and f.halted     # it goes on from the noted window: 3 of 3 used


def test_a_single_run_that_cannot_count_goes_on(shipped):
    r = shipped([60, 60])
    r.break_parent = True                   # not the child of the generation before it: not countable
    r.run(end=3)
    assert r.steps == [1, 2, 3] and not r.halted and not r.chain()
    r.break_parent = False
    f = again(r, end=5)                     # and it leaves nothing that would stop the next full run
    assert f.children == [1, 2, 3, 4, 5] and not f.halted and not f.new


def test_a_run_after_a_test_mode_request_may_loop(shipped):
    r = shipped([10, 10, 60], params={}, test_mode=True, auto_approve_in_test_mode=True)
    A.ask(r, [1, 1])
    r.agent._poll_pending_approval()        # test mode: a single run
    assert r.steps == [1] and not r.chain()
    r.agent.run_pipeline(1, 5, {})          # the same process, not a test
    assert len(r.chain()) == 2 and r.steps == [1, 1, 1, 2, 3, 4, 5] and not r.halted


# ------------------------------------------------------------------ Gemini's review of 2026-12-25 (l179a)
@pytest.mark.parametrize("old,why", [("read error", "cannot be read"), ("absent", None), ("readable", None)])
def test_an_old_pin_that_cannot_be_read_refuses_step2(old, why, shipped, monkeypatch):
    """Row B210. The old pair is there, its pin cannot be read once, and Step 2 exits 0 and writes nothing."""
    from utils import step2_config
    r = shipped([])
    earlier_files(r)
    pin = Path("optimal_scorer_config.pin.json")
    if old == "absent":
        pin.unlink()
    child, sha256_file, errors = r.child, step2_config.sha256_file, [OSError(5, "made-up read error")]

    def once(path):
        if old == "read error" and errors and Path(path) == pin:
            raise errors.pop()
        return sha256_file(path)
    monkeypatch.setattr(step2_config, "sha256_file", once)
    if old == "read error":                 # writes nothing: the old pair must not pass for a new one
        r.child = lambda cmd, step: (r.argv.append((step, cmd)), rc_ok(cmd))[1]
    r.run(start=2, end=2)
    if why:
        assert r.halted and r.steps == [] and why in r.log[-1]["reasoning"] and not errors, lines(r)
        r.child = child                     # the read error has passed: Step 2 runs
        assert again(r, start=2, end=2).children == [2]
    assert r.steps == [2] and not r.halted


def rc_ok(cmd):
    return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")


@pytest.mark.parametrize("left", ["noted", "killed"])
@pytest.mark.parametrize("last", [1, 2, 3, 4, "test mode"])
def test_a_failed_window_outlives_the_short_runs_after_it(last, left, shipped):
    """A failing window, then two short runs that pass on the same search: the next full start opens the new one."""
    top = {"test_mode": True, "auto_approve_in_test_mode": True} if last == "test mode" else {}
    r = shipped([10, 60, 60, 60], params={} if top else PARAMS, **top)
    r.run = lambda end: r.agent.run_pipeline(1, end, {} if top else dict(PARAMS))
    if left == "noted":
        r.run(end=3)
    else:                                   # WATCHER died after Step 1 published, before it judged it
        killed_in(r, 1, 5)
        resync(r, [60, 60, 60])
    for _ in range(2):
        if top:
            A.ask(r, [1, 5])
            r.restart().agent._poll_pending_approval()
        else:
            again(r, end=last)
        assert not r.halted and not r.chain(), lines(r)
    n = len(r.argv)
    assert LIVE.unfinished_loopback(r.agent.config.log_file, r.first.search_id)["trigger"] == "too_few_own_survivors"
    r.restart().run(end=5)
    assert len(r.chain()) == 1 and r.steps[n:] == [1, 2, 3, 4, 5] and not r.halted, lines(r)
    assert r.loops()[0]["failed_search_id"] == r.first.search_id and r.loops()[0]["attempt"] == 1
    assert "--step1-search-id" in r.argv[n][1] and r.chain()[0] in r.argv[n][1]


@pytest.mark.parametrize("turn", range(20))
def test_two_starts_on_a_used_up_range(turn, shipped, tmp_path):
    """Both find the range used up at the same moment. One opens the next search and does Steps 1 to 5; the
    other ends by itself with one text. No halt file."""
    r = shipped([60] * 2, seeds=(5000, 6000))
    r.run(end=5)
    complete(r)
    gate, child, ran, n = A.CTX.Barrier(2), r.child, tmp_path / "ran", len(r.texts)

    def start(name):
        agent, meet = r.restart().agent, [gate]
        try_loopback = agent._try_loopback

        def both(step, results, *a):
            if meet and (results.get("unfinished_loopback") or {}).get("trigger") == LIVE.LOOPBACK_RANGE_USED_UP:
                meet.pop().wait(60)
            return try_loopback(step, results, *a)

        def slow(cmd, step):                # the winner is still at work while the other one ends
            with open(ran, "a") as f:
                f.write(f"{name}{step} ")
            SLEEP(0.05)
            return child(cmd, step)
        agent._try_loopback, r.child = both, slow
        out = agent.run_pipeline(1, 5, dict(PARAMS))
        Path(f"{name}.json").write_text(json.dumps(
            [bool(out.get("success")), bool(out.get("loopback_start_refused")), r.texts[n:]]))
        os._exit(0)
    ps = [A.CTX.Process(target=start, args=(name,)) for name in "ab"]
    [p.start() for p in ps]
    [p.join(60) for p in ps]
    got = {name: json.loads(Path(f"{name}.json").read_text()) for name in "ab"}
    assert not r.halted and len(r.chain()) == 1, (got, lines(r))
    (won, w), (lost, x) = sorted(got.items(), key=lambda item: not item[1][0])
    assert w[:2] == [True, False] and x[:2] == [False, True], got
    assert ran.read_text().split() == [f"{won}{step}" for step in (1, 2, 3, 4, 5)]
    assert len(x[2]) == 1 and "START REFUSED" in x[2][0] and "another start" in x[2][0], x
    assert not any("REFUSED" in t or "CRITICAL" in t for t in w[2])
    assert "loopback_refused" not in lines(r) and len(r.loops()) == 1


def test_a_window_settled_at_step5_starts_the_count_again(shipped):
    """Three loop-backs used; the third search's window is stopped in Step 3, finished by hand with the switch off
    and settled at the next start. The next failing window is loop-back 1, not the end of "3 of 3"."""
    r = shipped([0, 0, 0, 60, 0, 60])
    stop_in_step(r, 3, "halt_file")
    r.run(end=5)
    own_child(r)
    assert len(r.chain()) == 3 and r.steps == [1, 1, 1, 1, 2, 3]
    policy = json.loads(Path("watcher_policies.json").read_text())

    def switch_to(mode):
        policy["step1_loopback"]["mode"] = mode
        Path("watcher_policies.json").write_text(json.dumps(policy))
    switch_to("off")
    again(r, start=3)
    switch_to("on")
    f = again(r)
    assert log_lines(r, "window_settled")[0]["step"] == 5
    assert not f.halted and f.new == 1 and f.children == [1, 1, 2, 3, 4, 5], lines(r)
    assert r.loops()[-1]["attempt"] == 1


def test_a_window_settled_before_step5_keeps_the_count(shipped):
    r = shipped([0, 0])
    r.run(end=1)
    r.agent._step1_search_id, r.agent._lb_writer = r.first.search_id, "1:1"
    again(r, end=5)                         # opens searches until the limit: 3 of 3
    sid = r.chain()[0]
    used = LIVE.loopbacks_used(r.agent.config.log_file, r.ledger, sid)[0]
    r.agent._step1_search_id, r.agent._lb_writer = sid, "1:1"
    r.agent._log_window("window_settled", 3, None, {"why": "Steps 2 to 3 passed"})
    assert used and LIVE.loopbacks_used(r.agent.config.log_file, r.ledger, sid)[0] == used


@pytest.mark.parametrize("searches", [1, 2, 3])
def test_a_restart_with_his_first_version_file(searches, shipped, tmp_path):
    """He names the version file of his own search. `searches` new ones later, each on a newer version, WATCHER
    is killed; the same command goes on with the newest search on that search's version."""
    r = shipped([0] * searches + [60])
    params, child, versions = {**PARAMS, "lottery_file": str(tmp_path / f"{r.v1}.json")}, r.child, [r.v1]

    def newer(cmd, step):
        if step == 1 and len(versions) > searches:
            raise T.Die()
        if step == 1:
            versions.append(release(tmp_path, 1 + len(versions), 50 + len(versions)))
        return child(cmd, step)
    r.child = newer
    with pytest.raises(T.Die):
        r.agent.run_pipeline(1, 5, dict(params))
    r.child = child
    assert len(r.chain()) == searches and not r.halted
    r.restart().agent.run_pipeline(1, 5, dict(params))
    assert r.steps[searches:] == [1, 2, 3, 4, 5] and not r.halted, lines(r)
    assert value_of(r.argv[searches][1], "--lottery-file") == versions[-1]


def test_the_pin_and_the_older_version_end_with_their_run(shipped, tmp_path):
    from miner import dataset_authority as da
    r = shipped([60])
    v2 = release(tmp_path, 2, 51)
    r.run(end=1)                            # a short run too does Step 1 on the search's version
    assert value_of(r.argv[0][1], "--lottery-file") == r.v1 and not r.halted
    assert not [t for t in r.texts if "REFUSED" in t or "CRITICAL" in t]
    assert r.agent.config.step1_manifest_pin is False
    assert da.get_frozen_dataset().version_id == v2
    r.run(start=2, end=6)
    assert value_of(r.argv[-1][1], "--lottery-history") == v2


@pytest.mark.parametrize("last", [1, 2, 3, 4])
@pytest.mark.parametrize("at", [1, 2, 3, 4, 5])
def test_a_short_start_beside_a_run_at_work_is_refused(at, last, shipped, tmp_path):
    """While Step `at` of Steps 1 to 5 runs, another process starts Steps 1 to `last`."""
    r, ran = shipped([60] * 3), tmp_path / "second"
    ran.write_text("")
    child = r.child

    def second():
        r.child = lambda cmd, step: (ran.write_text(f"{ran.read_text()}{step} "), child(cmd, step))[1]
        again(r, end=last)
        os._exit(0 if "START REFUSED" in r.texts[-1] else 1)

    def beside(cmd, step):
        if step == at:
            p = A.CTX.Process(target=second)
            p.start()
            p.join(60)
            assert p.exitcode == 0, "not refused"
        return child(cmd, step)
    r.child = beside
    r.run(end=5)
    assert ran.read_text() == "" and r.steps == [1, 2, 3, 4, 5] and not r.halted and not r.chain()
    assert len(passes(r)) == 1


def test_a_full_start_beside_a_short_run_is_refused(shipped):
    r = shipped([10, 60])                   # its window fails at Step 1: refused also while that note is its own
    child, codes = r.child, []

    def second():
        again(r, end=5)
        os._exit(0 if "START REFUSED" in r.texts[-1] else 1)

    def beside(cmd, step):
        p = A.CTX.Process(target=second)
        p.start()
        p.join(60)
        codes.append(p.exitcode)
        return child(cmd, step)
    r.child = beside
    r.run(end=3)
    assert codes == [0, 0, 0] and r.steps == [1, 2, 3] and not r.halted and not r.chain()


def test_a_full_start_beside_a_short_run_over_an_earlier_failure_is_refused(shipped):
    r = shipped([10, 60, 60])
    r.run(end=1)                            # the window failed; the next short run writes no window_started
    child, codes = r.child, []

    def second():
        again(r, end=5)
        os._exit(0 if "START REFUSED" in r.texts[-1] else 1)

    def beside(cmd, step):
        p = A.CTX.Process(target=second)
        p.start()
        p.join(60)
        codes.append(p.exitcode)
        return child(cmd, step)
    r.child = beside
    f = again(r, end=3)
    assert codes == [0, 0, 0] and f.children == [1, 2, 3] and not f.halted and not r.chain()


@pytest.mark.parametrize("last", [3, 5])
def test_a_used_up_range_is_left_to_the_watcher_at_work_on_it(last, shipped):
    r = shipped([60] * 2, seeds=(5000, 6000))
    r.run(end=5)                            # it passed; now another WATCHER works on the range's last window
    p = T.left_in_step3(r, "hung")
    try:
        resync(r, [60])
        f = again(r, end=last)
        assert not f.children and not f.new and not f.halted and "is still running and has the window" in f.texts[-1]
    finally:
        end(p)


@pytest.mark.parametrize("what", ["settled at Step 3", "pass of another search", "his halt cleared", "short run"])
def test_a_used_up_range_without_a_pass_is_told(what, shipped):
    """No next search, but never silent: a text at each start, no step and no halt."""
    r = shipped([10] * 4 if what == "his halt cleared" else [60], seeds=(5000, 6000))
    r.run(end=3 if what in ("settled at Step 3", "pass of another search") else 5)
    if what == "his halt cleared":
        assert r.halted and len(r.chain()) == 3
        r.first = r.ledger.get_search(r.chain()[0])
    complete(r)
    r.agent._step1_search_id, r.agent._lb_writer = r.first.search_id, "1:1"
    if what == "settled at Step 3":
        r.agent._log_window("window_settled", 3, None, {"why": "Steps 2 to 3 passed"})
    elif what == "pass of another search":
        rec = {"action": "loopback_run_passed", "new_search_id": "another", "loopbacks_used": 0, "watcher": "1:1"}
        r.agent._log_decision({**rec, "record_sha256": LIVE._loopback_record_sha256(rec)})
    for _ in range(2):
        f = again(r, end=3 if what == "short run" else 6)
        assert not f.children and not f.new and not f.halted
        assert len(f.texts) == 1 and "SEARCH USED UP" in f.texts[0] and "used up its seed range" in f.texts[0]
        assert ("Steps 1 to 6" if what == "short run" else "--step1-search-open") in f.texts[0]


@pytest.mark.parametrize("passed", [True, False])
def test_a_used_up_range_gets_its_next_search(passed, shipped, tmp_path):
    r = shipped([60] * 3, seeds=(5000, 6000))
    r.run(end=6 if passed else 4)           # to Step 4: a single run, nobody knows whether its window passes
    complete(r)
    v2 = release(tmp_path, 2, 51)
    n = len(r.argv)
    f = again(r, end=6)
    assert not f.halted
    if not passed:
        assert not f.new and not f.children
        return
    assert f.new == 1 and f.children == [1, 2, 3, 4, 5, 6]
    new = r.ledger.get_search(r.chain()[0])
    assert (new.repeat_of, new.dataset_version_id) == (r.first.search_id, v2)
    assert (new.range_start, new.range_end_exclusive) == (5000, 6000)
    assert value_of(r.argv[n][1], "--lottery-file") == v2
    told = [t for t in f.texts if "SEARCH ENDED" in t]
    assert len(told) == 1 and "used up its seed range" in told[0] and "loop-back 0 of 3" in told[0]
    for log in (r.agent.config.log_file, tmp_path / "killed before the record was written"):
        assert LIVE.loopbacks_used(log, r.ledger, new.search_id)[0] == 0


@pytest.mark.parametrize("where", ["before Step 1", "at the opening"])
def test_a_request_meets_a_busy_database(where, shipped, monkeypatch, capsys):
    r = shipped([0, 60], params={})
    path = A.ask(r, [1, 5])

    def busy(*a, **k):
        raise sqlite3.OperationalError("database is locked")

    with monkeypatch.context() as m:
        if where == "before Step 1":
            m.setattr(LIVE.WatcherAgent, "_loopback_selected", busy)
        else:
            m.setattr(LEDGER.Step1SearchLedger, "open_search", busy)
        code = cli(LIVE, r, m, "--approve")
    assert not r.halted and not r.chain() and "database is locked" in capsys.readouterr().out
    assert [t for t in r.texts if "START REFUSED" in t and "stayed busy" in t and "database is locked" in t]
    if where == "before Step 1":            # nothing was done: the same request can be approved again
        assert code == 3 and r.steps == [] and json.loads(path.read_text())["status"] == "pending"
        assert cli(LIVE, r, monkeypatch, "--approve") == 0
        assert A.archived(r)[0]["status"] == "completed_by_cli"
    else:                                   # Step 1 ran: the existing retry takes only a start that did nothing
        assert code == 1 and r.steps == [1] and A.archived(r)[0]["status"] == "failed_by_cli"
        cli(LIVE, r, monkeypatch, "--run-pipeline", "--start-step", "1", "--end-step", "5")
    assert r.steps[-5:] == [1, 2, 3, 4, 5] and len(r.chain()) == 1      # the window was kept


def test_his_pins_do_not_follow_into_the_next_search(shipped):
    r = shipped([0, 60], pins=T.PINS)
    run = r.run
    r.run = lambda: run(end=5)
    T.killed_at(r, 1)                       # as its second Step 1 starts
    del r.run
    assert len(r.chain()) == 1
    r.restart().run(end=5)
    assert "--warm-start-window" in r.argv[0][1] and r.steps == [1, 1, 2, 3, 4, 5]
    assert not [a for a in r.argv[1][1] if a.startswith("--warm-start")]


def test_the_next_search_begins_where_the_failed_window_did(shipped):
    r = shipped([60, 0, 60])
    r.run(end=5)
    r.restart().run(end=5)
    new = r.ledger.get_search(r.chain()[0])
    assert (new.range_start, new.range_end_exclusive) == (6000, RANGE[1]) and len(r.chain()) == 1


def test_every_missed_text_is_made_up_for(shipped, monkeypatch):
    r = shipped([0, 0, 0, 0, 60])
    with monkeypatch.context() as m:
        m.setattr(LIVE, "notify_telegram", lambda message: False)
        r.run(end=5)
    ended = [r.first.search_id, *reversed(r.chain()[1:])]
    assert len(ended) == 3 and not r.texts
    told = [t for t in again(r, end=5).texts if "SEARCH ENDED" in t]
    assert len(told) == 3 and all(sum(f"search {sid} ended" in t for t in told) == 1 for sid in ended)


def g_unusable_retries_turn_loopback_off(W, tmp, mp):
    for value in (-1, None, "0"):
        r = rig(W, sub(tmp, str(value)), mp, [0, 60])
        path = Path("watcher_policies.json")
        policy = json.loads(path.read_text())
        policy["training_diagnostics"] = {"severity_thresholds": {"critical": {"max_retries": value}}}
        path.write_text(json.dumps(policy))
        mp.setattr(W, "TRAINING_HEALTH_CHECK_AVAILABLE", True)
        r.run(end=1)
        assert r.steps == [1] and not r.chain()


def g_no_health_error_when_loopback_off(W, tmp, mp):
    r = rig(W, tmp, mp, [0], policy=on(mode="off", step1_manifest_pin=True))
    messages = []
    mp.setattr(W, "TRAINING_HEALTH_CHECK_AVAILABLE", True)
    mp.setattr(W.logger, "error", lambda fmt, *args: messages.append(fmt % args))
    r.run(end=1)
    assert not any("the loop-back stays OFF:" in message for message in messages)
    assert r.steps == [1] and not r.chain()


def g_skipping_step2_does_not_mark_step3_skipped(W, tmp, mp):
    r = rig(W, tmp, mp, [60], step5=[0])
    earlier_files(r)
    killed_in(r, 1, 5)

    def child(cmd, step):
        if step == 5:
            r.link = lambda gid, seed: link_row(r, gid, "s1s-other", seed)
            r.publish(60, 5000)
        return Rig.child(r, cmd, step)

    r.child = child
    skip(W, mp, 2)
    assert again(r, start=2).children == [3, 4, 5]
    note = log_lines(r, "window_started")[-1]["window"]
    assert note["watcher"].endswith(":left open") and note["step3_counted"]


def g_step3_count_requires_proceed(W, tmp, mp):
    r = rig(W, tmp, mp, [60], policy=on(min_own_survivors=100), step5=[0])
    earlier_files(r)
    killed_in(r, 1, 5)
    scored(range(RANGE[0], RANGE[0] + 60))
    assert again(r, start=4).children == [4, 5]
    note = log_lines(r, "window_started")[-1]["window"]
    assert note["watcher"].endswith(":left open") and not note["step3_counted"]


def g_pinned_stop_before_wait(W, tmp, mp):
    from miner import dataset_authority as authority

    r = pinned_rig(W, tmp, mp, [0, 60])
    r.agent.config.step1_manifest_pin = True
    frozen, asked = W.p05_freeze_dataset(), []

    def stop_while_resolving(path):
        (tmp / "halt").write_text("operator stop")
        return frozen

    mp.setattr(authority, "resolve_dataset_path", stop_while_resolving)
    mp.setattr(LEDGER.Step1SearchLedger, "open_search", lambda self, **kw: asked.append(True))
    r.run(end=1)
    assert not asked and log_lines(r, "loopback_skipped_stop")


# ------------------------------------------------------------------ switch off
def round_b_undone():
    """The WATCHER this round started from: the recorded lines taken out (tests/test_why_report_flags.py)."""
    import test_why_report_flags as F
    return A.module(F._b109_round_b_undo(F._lp54_undo(WATCHER.read_text())), "agents.watcher_agent_before_round_b")


ROUTES = {"run": (1, 3, None), "to5": (1, 5, [0]), "exit3": (1, 5, [EXIT]), "from5": (5, 5, [0]), "from2": (2, 5, [0]),
          "take": (1, 3, None), "approve": (1, 3, None), "poll": (1, 3, None), "failing": (1, 3, None),
          "halted": (1, 3, None)}


@pytest.mark.skipif(ON_BASE, reason="compares the live file with the one before it")
@pytest.mark.parametrize("route", sorted(ROUTES))
@pytest.mark.parametrize("policy", sorted(A.OFF))
def test_switch_off_is_as_before_round_b(policy, route, tmp_path, monkeypatch, capsys):
    """Off, no section, no file, unusable: same child commands, files, texts, log lines, output, request state
    and exit code as the WATCHER before this round. Also through Step 5, passing and failing, and from later
    starts."""
    first, last, step5 = ROUTES[route]
    real = A.cli

    def cli_(W, r, m, *argv):
        if step5:
            earlier_files(r) if first > 1 else None
            r.step5 = list(step5)
            argv = ["--run-pipeline", "--start-step", str(first), "--end-step", str(last), "--params",
                    json.dumps(PARAMS)]
        return real(W, r, m, *argv)
    monkeypatch.setattr(A, "cli", cli_)
    got = [[re.sub(r"\d{8}T\d{6}Z-[0-9a-f]{8}", "<RUN>", x) for x in A.facts(W, sub(sub(tmp_path, n), "run"), monkeypatch, A.OFF[policy], route, capsys)]
           for W, n in ((round_b_undone(), "a"), (T.WA, "b"))]
    for name, a, b in zip(("argv", "files", "texts", "log", "code", "out", "search", "request"), *got):
        assert a == b, name
    assert "own_survivors_enough" not in got[1][1] and "watcher_runs" not in got[1][1]
    ran = len(json.loads(got[1][0].replace("<N>", "0")))
    want = {"halted": 0, "failing": 0, "poll": 0 if policy == "no_file" else 3}.get(route, last - first + 1)
    assert ran == want, got[1][0]


# ------------------------------------------------------------------ gates and mutants
GATES = {k: v for k, v in list(globals().items()) if k.startswith("g_")}
LINK = "link is None or link[\"search_id\"] != search_id or link[\"seed_start\"] != side[\"seed_start\"]"
LATE = "elif now != late[\"generation_id\"] or (window and window.get(\"before_generation_id\") == now):"
MUTANTS = [
    ("g_skipped_step3_is_not_noted_as_counted", '"step3_skipped": False})  # of this run only', '})'),  # F01
    ("g_unusable_retries_turn_loopback_off", "self._get_max_training_retries() != 0:", "(self._get_max_training_retries() or 0) > 0:"),  # F04
    ("g_a_passing_count_names_its_files", 'lb["seed_start"], lb["evidence"] = counted["seed_start"], counted["evidence"]', 'lb["seed_start"], lb["evidence"] = counted["seed_start"], [*(lb.get("evidence") or []), *counted["evidence"]]'),  # F07
    ("g_skipping_step2_does_not_mark_step3_skipped", 'if step == 3 and results.get("skipped"):\n                        _lb_hand', 'if results.get("skipped"):\n                        _lb_hand'),  # F15
    ("g_step3_count_requires_proceed", 'step3 = start_step > 3 and 3 in window["passed_steps"] and own_seeds_scored()[0]', 'step3 = start_step > 3 and own_seeds_scored()[0]'),  # F18
    ("g_no_health_error_when_loopback_off", "if _lb_on and TRAINING_HEALTH_CHECK_AVAILABLE and self", "if TRAINING_HEALTH_CHECK_AVAILABLE and self"),  # F19
    ("g_pinned_stop_before_wait", "            watcher._loopback_refuse_if_stopped()\n        rec, created", "        rec, created"),  # l149a GAP 6
    # case 1
    ("g_count_belongs_to_its_search", "if (" + LINK, "if link and (" + LINK),
    ("g_count_belongs_to_its_search", 'link["search_id"] != search_id or', ""),
    ("g_count_belongs_to_its_search", '(not any_chunk and link["seed_start"] != window_seed)', "False"),
    ("g_count_belongs_to_its_search", '+ f"; this window is search {search_id}"', '+ "; this window"'),
    ("g_count_of_a_window_taken_up_later", '"window_seed": window.get("window_seed"),', '"window_seed": read_current_generation()["sidecar"]["seed_start"],'),
    ("g_count_of_a_window_taken_up_later", '"window_seed": lb["window_seed"],\n', '"window_seed": None,\n'),
    ("g_count_of_a_window_taken_up_later", 'found["search_id"] = search_id\n', 'found["search_id"] = None\n'),
    ("g_linked_short_window_loops_once", 'lb["search_id"], lb["window_seed"] = self._step1_search_id, sel.next_seed_start', 'lb["search_id"], lb["window_seed"] = self._step1_search_id, 0'),
    ("g_count_belongs_to_its_search", 'or link["seed_start"] != side["seed_start"]\n', "or False\n"),
    # case 2
    ("g_skipped_step3_costs_nothing", "if failed or skipped or not (", "if failed or not ("),
    ("g_skipped_step3_costs_nothing", '_lb_hand["step3_skipped"] = True', "pass"),
    ("g_skipped_step3_is_not_noted_as_counted", 'step >= 3 and not window.get("step3_skipped"))', "step >= 3)"),
    ("g_skipped_step3_costs_nothing", ' and own_seeds_scored()[0]\n', "\n"),
    # case 3
    ("g_older_score_file_is_not_this_windows", 'return (own <= {int(row["seed"]) for row in json.loads(raw)}', 'return (bool(own & {int(row["seed"]) for row in json.loads(raw)})'),
    # case 4
    ("g_pass_from_a_later_start_counts", "self._loopback_late_pass(step, results, decision, params, _lb_on, _lb_late)", "pass"),
    ("g_pass_from_a_later_start_counts", '_lb_late["model_before"] = step5_model_hashes()', "pass"),
    ("g_pass_from_a_later_start_counts", "if _lb_on and start_step > 1 else None\n", "if _lb_on and start_step == 5 else None\n"),
    ("g_no_pass_without_a_model", 'if (_lb_late and step == 5 and not results.get("skipped")', "if (_lb_late and step == 5"),
    ("g_no_pass_without_a_model", "wrote, hashes = step5_model_written(model_before)", "wrote, hashes = True, step5_model_written(model_before)[1]"),
    ("g_no_pass_on_survivors_of_others", LATE, 'elif window and window.get("before_generation_id") == now:'),
    ("g_no_pass_on_survivors_of_others", LATE, 'elif now != late["generation_id"]:'),
    ("g_no_pass_on_survivors_of_others", "elif window and self._loopback_claim(window, None)[0]:", "elif False:"),
    ("g_no_pass_on_survivors_of_others", '''                why = self._loopback_why_short({"search_id": search_id''', '''                why = None and self._loopback_why_short({"search_id": search_id'''),
    ("g_no_pass_on_survivors_of_others", '''"before_generation_id": None,
                                                "any_chunk": True}, (3,), policy)''', '''"before_generation_id": None,
                                                "any_chunk": True}, (1,), policy)'''),
    ("g_no_pass_on_survivors_of_others", '            why = f"{type(e).__name__}: {e}"\n        if why:', "            why = None\n        if why:"),
    ("g_no_pass_on_survivors_of_others", 'return {"generation_id": gen and gen["sidecar"]["generation_id"], "model_before": None}', 'return {"generation_id": None, "model_before": None}'),
    # case 5
    ("g_pass_on_older_rows_saves_nothing", 'and not last_step and rec["step"] == 5 and', "and not last_step and"),
    ("g_pass_on_older_rows_saves_nothing", 'rec["step"] == 5 and "watcher" not in rec:', 'rec["step"] == 5:'),
    ("g_pass_by_hand_ends_the_failure", "if ((own or not last_step) and", "if (last_step and own and"),
    ("g_pass_by_hand_ends_the_failure", 'found["step5_passed"] = True', "pass"),
    ("g_pass_by_hand_ends_the_failure", 'self._log_window("window_settled", 5, None, {', 'self._log_window("window_other", 5, None, {'),
    ("g_pass_on_older_rows_saves_nothing", 'if not window.pop("step5_passed", False):\n            return False\n        short = self', 'if not window.pop("step5_passed", False):\n            return False\n        short = None and self'),
    ("g_pass_on_older_rows_saves_nothing", '"any_chunk": True}, (3,), policy)\n        if short:', '"any_chunk": True}, (1,), policy)\n        if short:'),
    ("g_pass_on_older_rows_saves_nothing", 'if not window.pop("step5_passed", False):', "if False:"),
    # case 6
    ("g_health_retries_turn_it_off", "TRAINING_HEALTH_CHECK_AVAILABLE and self._get_max_training_retries() != 0", "False"),
    ("g_health_retries_turn_it_off", "TRAINING_HEALTH_CHECK_AVAILABLE and self._get_max_training_retries() != 0", "TRAINING_HEALTH_CHECK_AVAILABLE"),
    ("g_health_retries_turn_it_off", "if _lb_on and TRAINING_HEALTH_CHECK_AVAILABLE and self", "if _lb_on and self"),
    # case 7
    ("g_a_passing_count_names_its_files", '"min_own_survivors": minimum, **counted})', '"min_own_survivors": minimum, **counted, "evidence": []})'),
    ("g_a_passing_count_names_its_files", '"evidence": lb["evidence"],', '"evidence": [],'),
    ("g_a_passing_count_names_its_files", '"search_id": lb["search_id"], "min_own', '"search_id": None, "min_own'),
    ("g_new_search_keeps_the_trial_count", "params[\"window_trials\"] = ledger.get_search(self._step1_search_id).trials_per_chunk", "pass"),
    ("g_new_search_keeps_the_trial_count", 'params["window_trials"] = lb["policy"]["window_trials"]\n            else:', 'pass\n            if True:'),
    ("g_a_passing_count_names_its_files", 'if counted["own_survivors"] >= minimum:\n            self._log_decision({', 'if counted["own_survivors"] >= minimum:\n            step > 1 and self._log_decision({'),
    # the stop
    ("g_stop_during_the_wait_is_honoured", "ledger._search_state = look_again", "pass"),
    ("g_stop_during_the_wait_is_honoured", "    except LoopbackStopped:\n        raise\n    except Exception as e:\n        raise LoopbackError(f\"the ledger", "    except Exception as e:\n        raise LoopbackError(f\"the ledger"),
    ("g_stop_before_the_wait_does_not_wait", "    watcher._loopback_refuse_if_stopped()\n    try:", "    try:"),
    ("g_stop_at_every_statement", "ledger._search_state = look_again", "pass"),
    # the whole way
    ("g_one_failure_all_the_way", "elif now != late[\"generation_id\"] or (window and window.get(\"before_generation_id\") == now):\n                why = \"it worked on older survivors than the window's\"\n            else:\n                why = self", "else:\n                why = None and self"),
    ("g_only_a_valid_pass_of_this_search_settles", 'if ((own or not last_step) and rec["new_search_id"] == search_id', 'if ((own or not last_step)'),
    ("g_only_a_valid_pass_of_this_search_settles", 'search_id\n                        and rec["record_sha256"] == _loopback_record_sha256(rec)):', "search_id):"),
    ("g_one_failure_all_the_way", 'link["seed_start"] != window_seed)', 'link["seed_start"] == window_seed)'),
    # attack 6's survivors
    ("g_step3_that_never_ran_is_not_counted", 'step3 = start_step > 3 and 3 in window["passed_steps"] and own_seeds_scored()[0]', "step3 = start_step > 3"),
    ("g_two_refused_requests_are_told_once_each", '{*getattr(self, "_lb_refused_requests", ()), request_id}', "{request_id}"),
    ("g_complete_search_without_a_generation_is_told", "if not complete:\n                return None", "if not complete or passed:\n                return None"),
    ("g_proceeds_of_another_watcher_do_not_count", '("watcher" not in rec or (own and here))', '("watcher" not in rec or here)'),
    ("g_window_left_open_has_no_owner", '"watcher": f"{self._lb_writer}:left open"', '"watcher": self._lb_writer'),
]
LEDGER_MUTANTS = [
    ("g_link_of_this_search_first", "WHERE generation_id=? ORDER", "WHERE generation_id=? OR 1 ORDER"),
    ("g_link_of_this_search_first", "ORDER BY search_id<>?, seed_start", "ORDER BY search_id=?, seed_start"),
]


def g_link_of_this_search_first(W, tmp, mp):
    """The ledger's method: this search's link if there is one, else another's (to name it), else None."""
    r = rig(W, tmp, mp, [])
    assert r.ledger.generation_link("gen-1", r.first.search_id) is None
    r.publish(60, 5000)
    link_row(r, "gen-2", "s1s-a", 5000)
    r.ledger._insert_idempotent(LEDGER.T_LINK, "coverage_id", r.ledger._link_row(
        search_id="s1s-b", chunk_id="c", coverage_id="cov-b", prng_base="java_lcg", modes=("constant",),
        iv=(0, 10), generation_id="gen-2", counts=dict(complete=1, pruned=0, fail=0, other=0)))
    assert r.ledger.generation_link("gen-1", r.first.search_id)["seed_start"] == 5000
    assert [r.ledger.generation_link("gen-2", s)["search_id"] for s in ("s1s-a", "s1s-b")] == ["s1s-a", "s1s-b"]
    assert r.ledger.generation_link("gen-1", "s1s-b")["search_id"] == r.first.search_id


GATES["g_link_of_this_search_first"] = g_link_of_this_search_first


@pytest.mark.parametrize("gate", sorted(GATES))
def test_gate(gate, tmp_path, monkeypatch):
    GATES[gate](LIVE, tmp_path, monkeypatch)


@pytest.mark.skipif(ON_BASE, reason="mutants are made from the live file")
@pytest.mark.parametrize("gate,anchor,replacement", MUTANTS, ids=[f"{i:02d}-{m[0]}" for i, m in enumerate(MUTANTS)])
def test_mutant_is_red(gate, anchor, replacement, tmp_path, monkeypatch):
    assert SOURCE.count(anchor) == 1, f"{SOURCE.count(anchor)} matches: {anchor!r}"
    mod = A.module(SOURCE.replace(anchor, replacement), "agents.watcher_agent_round_b_mutant")
    with pytest.raises((AssertionError, IndexError, pytest.fail.Exception)):
        GATES[gate](mod, tmp_path, monkeypatch)


@pytest.mark.skipif(ON_BASE, reason="mutants are made from the live file")
@pytest.mark.parametrize("gate,anchor,replacement", LEDGER_MUTANTS, ids=[m[0] for m in LEDGER_MUTANTS])
def test_ledger_mutant_is_red(gate, anchor, replacement, tmp_path, monkeypatch):
    source = Path(LEDGER.__file__).read_text()
    assert source.count(anchor) == 1, f"{source.count(anchor)} matches: {anchor!r}"
    mod = types.ModuleType("step1_search_ledger_round_b_mutant")
    monkeypatch.setitem(sys.modules, mod.__name__, mod)
    exec(compile(source.replace(anchor, replacement), mod.__name__, "exec"), mod.__dict__)
    monkeypatch.setattr(LEDGER.Step1SearchLedger, "generation_link", mod.Step1SearchLedger.generation_link)
    with pytest.raises((AssertionError, IndexError, pytest.fail.Exception)):
        GATES[gate](LIVE, tmp_path, monkeypatch)


def test_every_gate_has_a_mutant():
    assert {m[0] for m in MUTANTS + LEDGER_MUTANTS} == set(GATES)
