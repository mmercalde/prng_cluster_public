"""B109: a failing window sends WATCHER back to Step 1 for a new window search (switch, default off).

Real run_pipeline, run_step, evaluate_results, execute_decision and Step 1 search ledger, in a
temporary working directory. Stubbed: the child process (it writes the files a step would write),
fleet and dataset checks, Telegram. No GPU, no rig, no live database. "Own survivors" are
synthetic counts: nothing here measures hit rate.

Every gate also runs against at least one mutated copy of agents/watcher_agent.py and must fail there.
"""
import hashlib
import inspect
import json
import os
import subprocess
import sys
import time
import types
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import agents.watcher_agent as WA  # noqa: E402
from miner import dataset_authority as dsauth  # noqa: E402
from utils import step1_search_ledger as ledger_mod  # noqa: E402
from utils import step2_config  # noqa: E402

SOURCE = (REPO / "agents" / "watcher_agent.py").read_text()
PINS = dict(warm_start_window=12, warm_start_offset=25, warm_start_skip_min=6, warm_start_skip_max=99,
            warm_start_fwd_thresh=0.5, warm_start_rev_thresh=0.5, warm_start_session_idx=0)
PARAMS = {"max_seeds": 1000, "window_trials": 1, "seed_start": 0}
RANGE = (5000, 9000)
SCORER = {"residue_mod_1": 8, "residue_mod_2": 100, "residue_mod_3": 1000, "max_offset": 5,
          "temporal_window_size": 60, "temporal_num_windows": 4, "min_confidence_threshold": 0.1,
          "hidden_layers": "128_64", "dropout": 0.2, "learning_rate": 0.001, "batch_size": 64}
EXIT = 3
SLEEP = time.sleep      # the rig replaces time.sleep; a process that must really wait uses this one


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


MODEL = Path("models/reinforcement/best_model.cbm")
SIDECAR = Path("models/reinforcement/best_model.meta.json")


def write_model(text, checkpoint_path=str(MODEL)):
    """What a Step 5 that trained something leaves: the winner's model file and its sidecar."""
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    MODEL.write_text(f"model of {text}")
    SIDECAR.write_text(json.dumps({"model_type": "catboost", "feature_schema": {}, "pad": "x" * 60,
                                   "checkpoint_path": checkpoint_path, "run": text}))


class Rig:
    """One pipeline in `tmp`. `own`: survivors each successive Step 1 publishes."""

    def __init__(self, W, tmp, mp, own, policy, step5=(0,), reason=True, drop_scored=0, pins=PINS):
        self.W, self.tmp, self.own, self.step5 = W, tmp, list(own), list(step5)
        self.drop_scored, self.argv, self.rows, self.gen, self.n = drop_scored, [], 0, None, 0
        self.texts, self.break_parent, self.link_to = [], False, None
        mp.chdir(tmp)
        (tmp / "results").mkdir()
        launcher = "run_scorer_meta_optimizer.sh"      # [B35] WATCHER reads it for the pin flag; never run here
        (tmp / launcher).write_bytes((REPO / launcher).read_bytes())
        if policy is not None:
            (tmp / "watcher_policies.json").write_text(json.dumps({"step1_loopback": policy}))
        frozen = types.SimpleNamespace(version_id="v1", sha256="d" * 64, manifest_sha256="m" * 64,
                                       dataset_lineage_id="lin", path=str(tmp / "data.json"))
        mp.setattr(W, "p05_freeze_dataset", lambda run_label="x": frozen)
        mp.setattr(W, "p05_resolve_dataset_path", lambda p: frozen.path)
        mp.setattr(W, "check_output_freshness", lambda step: (False, "stub: stale", False))
        mp.setattr(W, "TRAINING_HEALTH_CHECK_AVAILABLE", False)
        mp.setattr(W, "PROGRESS_DISPLAY_AVAILABLE", False)
        # These gates drive the loop with short runs (mostly Steps 1 to 3) and with the poll's test mode. The rule
        # that such a run opens no next search has its own tests (tests/test_watcher_b109_round_b.py). The tests of
        # a second start call real_rule() first and keep it.
        if not getattr(W, "_rig_real_rule", False):
            mp.setattr(W, "_run_meant_as_single", lambda *a: False, raising=False)
        def send(message):
            self.texts.append(message)
            return True

        mp.setattr(W, "notify_telegram", send)
        mp.setattr(W, "check_safety", lambda: not (tmp / "halt").exists())
        mp.setattr(W.time, "sleep", lambda s: None)
        mp.setattr(dsauth, "fleet_preflight", lambda *a, **k: [])
        mp.setattr(dsauth, "load_provisioning_nodes", lambda *a, **k: ["node"])
        mp.setattr(dsauth, "write_run_provenance", lambda *a, **k: None)
        if not reason:  # a ledger without the reason (owner ruling 2026-12-10 07:47 added it)
            mp.setattr(ledger_mod, "OPEN_REASONS",
                       tuple(r for r in ledger_mod.OPEN_REASONS if r != "watcher_loopback"))
        mp.setattr(W.WatcherAgent, "_ensure_execution_set", lambda self, params=None: object())
        mp.setattr(W.WatcherAgent, "_run_preflight_check", lambda self, step: (True, "stub"))
        mp.setattr(W.WatcherAgent, "_run_post_step_cleanup", lambda self, step: None)
        streaming_params = inspect.signature(W.WatcherAgent._run_step_streaming).parameters
        expected = ["self", "cmd", "step", "timeout_seconds"]
        has_parent_dataset = "parent_frozen_dataset" in streaming_params
        if has_parent_dataset:
            expected.append("parent_frozen_dataset")
        if list(streaming_params) != expected:
            raise RuntimeError("harness: _run_step_streaming changed its signature")
        for name in expected[:4]:
            parameter = streaming_params[name]
            assert parameter.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
            assert parameter.default is inspect.Parameter.empty
        if has_parent_dataset:
            parent_dataset = streaming_params["parent_frozen_dataset"]
            assert parent_dataset.kind is inspect.Parameter.KEYWORD_ONLY and parent_dataset.default is None
        rig = self
        mp.setattr(W.WatcherAgent, "_run_step_streaming",
                   lambda self, cmd, step, timeout_seconds, *, parent_frozen_dataset=None: rig.child(cmd, step))
        self.agent = W.WatcherAgent(W.WatcherConfig(
            use_llm=False, manifests_dir=str(REPO / "agent_manifests"), halt_file=str(tmp / "halt")))
        self.pins = pins
        final = W._step1_cli_final_params(self.agent, PARAMS, pins)
        from database_system import DistributedPRNGDatabase
        self.ledger = DistributedPRNGDatabase().step1_search_ledger()
        self.first, _ = self.ledger.open_search(
            configuration=W.step1_presented_configuration(final, pins), range_start=RANGE[0],
            range_end_exclusive=RANGE[1], opened_reason="operator", opened_by_ref="test",
            repository_commit="test", dataset={
                "dataset_version_id": "v1", "dataset_sha256": "d" * 64,
                "input_manifest_sha256": "m" * 64, "dataset_lineage_id": "lin"})

    # -- the child process -------------------------------------------------
    def child(self, cmd, step):
        self.argv.append((step, list(cmd)))
        rc = 0
        if step == 1:
            self.link_to = cmd[cmd.index("--step1-search-id") + 1]
            self.publish(self.own.pop(0), int(cmd[cmd.index("--seed-start") + 1]))
            Path("optimal_window_config.json").write_text(json.dumps(
                {"window_size": 1, "offset": 2, "pad": "x" * 60}))
        elif step == 2:
            step2_config.write_config_and_pin(          # [B35] a valid pair, a new study (so a new pin) each run
                dict(SCORER), "optimal_scorer_config.json",
                producer={"study_name": f"rig_{time.time_ns()}", "best_trial_number": 0},
                inputs={"survivors_npz": {"sha256": "0" * 64}})
        elif step == 3:
            seeds = self.seeds[:len(self.seeds) - self.drop_scored]
            Path("survivors_with_scores.json").write_text(json.dumps([{"seed": int(x)} for x in seeds]))
        elif step == 4:
            Path("reinforcement_engine_config.json").write_text(json.dumps(
                {"survivor_pool": {}, "pad": "x" * 60}))
        elif step == 5:
            rc = self.step5.pop(0)
            if rc == 0 or not MODEL.exists():   # a failed Step 5 leaves the earlier model in place
                write_model(f"run {len(self.argv)}")
        return subprocess.CompletedProcess(cmd, rc, stdout="", stderr="")

    def publish(self, own, seed_start, prior_rows=200):
        """A generation in the finalizer's layout: 200 earlier rows (seeds 0..199) plus `own`."""
        self.n += 1
        self.seeds = np.concatenate([np.arange(prior_rows), seed_start + np.arange(own)]).astype("uint32")
        gid, gens = f"gen-{self.n}", Path(".s172_accumulator/generations")
        work = gens / "work"
        work.mkdir(parents=True)
        np.savez(work / "bidirectional_survivors_binary.npz", seeds=self.seeds)
        (work / "provenance.json").write_text(json.dumps({
            "generation_id": gid, "parent_generation_id": "other" if self.break_parent else self.gen,
            "artifact_sha256": sha(work / "bidirectional_survivors_binary.npz"),
            "l2_winner_count": own, "prior_row_count": prior_rows,
            "final_row_count": len(self.seeds), "seed_start": seed_start,
            "seed_end_exclusive": seed_start + 1000}))
        final = gens / f"{gid}--{sha(work / 'provenance.json')}"
        work.rename(final)
        cur = Path(".s172_accumulator/current")
        cur.unlink(missing_ok=True)
        cur.symlink_to(Path("generations") / final.name)
        self.gen = gid
        self.link(gid, seed_start)

    def link(self, gid, seed_start, search_id=None):
        """[B129 round B] What Step 1 records last: the generation's link to its search and chunk. None for
        an earlier generation, whose seeds are outside the search's range."""
        sid, self.link_to = search_id or self.link_to or self.first.search_id, None
        rec, iv = self.ledger.get_search(sid), (seed_start, seed_start + 1000)
        if rec.range_start <= iv[0] and iv[1] <= rec.range_end_exclusive:
            self.ledger._insert_idempotent(ledger_mod.T_LINK, "coverage_id", self.ledger._link_row(
                search_id=sid, chunk_id=self.ledger.chunk_id_for(sid, *iv), coverage_id=f"cov-{gid}",
                prng_base=rec.prng_base, modes=rec.required_modes, iv=iv, generation_id=gid,
                counts={"complete": 1, "pruned": 0, "fail": 0, "other": 0}))

    # -- run and read back -------------------------------------------------
    def run(self, start=1, end=3):
        if "_operator_pin_params" not in inspect.signature(self.W.WatcherAgent.run_pipeline).parameters:
            raise RuntimeError("harness: run_pipeline changed its signature")
        self.agent.run_pipeline(start, end, dict(PARAMS), _operator_pin_params=self.pins)
        return self

    steps = property(lambda self: [s for s, _ in self.argv])
    halted = property(lambda self: (self.tmp / "halt").exists())

    @property
    def log(self):
        return [json.loads(x) for x in (self.tmp / "watcher_decisions.jsonl").read_text().splitlines()]

    def restart(self, W=None):
        """A new WATCHER: nothing in memory survives, only the files and the ledger do."""
        (self.tmp / "halt").unlink(missing_ok=True)
        self.agent = (W or self.W).WatcherAgent(self.agent.config)
        return self

    def chain(self):
        """Loop-back searches in the append-only ledger, newest first."""
        import sqlite3
        with sqlite3.connect(f"file:{self.ledger.db_path}?mode=ro", uri=True) as c:
            return [x[0] for x in c.execute(f"SELECT search_id FROM {ledger_mod.T_SEARCH} WHERE "
                                            "opened_reason='watcher_loopback' ORDER BY rowid DESC")]

    def loops(self):
        return [r for r in self.log if r["action"] == "loopback_to_step1"]


def real_rule(W, mp):
    """Before the first Rig of a test: the rule for a single run stays as shipped."""
    mp.setattr(W, "_rig_real_rule", True, raising=False)


def on(**kw):
    return {"mode": "on", "max_loopbacks": 2, "min_own_survivors": 50,
            "step5_all_families_failed_exit_code": EXIT, **kw}


# ----------------------------------------------------------------------------- gates
def g_off_unchanged(W, tmp, mp):
    """Off, absent and misspelt: 0 own survivors still pass on the cumulative file, as today."""
    for i, policy in enumerate((None, on(mode="off"), on(mode="On"),
                                on(max_loopbacks=0), on(step5_all_families_failed_exit_code=1))):
        d = tmp / str(i)
        d.mkdir()
        r = Rig(W, d, mp, own=[0], policy=policy).run()
        assert r.steps == [1, 2, 3] and not r.halted, (policy, r.steps)
        assert all(x["action"] == "proceed" for x in r.log)
        assert r.ledger.search_state(r.first.search_id) == "open"


def g_step1_loops(W, tmp, mp):
    """Step 1 with too few OWN survivors (the cumulative file has 210): new unpinned search, then on."""
    r = Rig(W, tmp, mp, own=[10, 50], policy=on()).run()
    assert r.steps == [1, 1, 2, 3] and not r.halted
    assert len(r.loops()) == 1
    rec = r.loops()[0]
    assert (rec["step"], rec["own_survivors"], rec["attempt"], rec["max_loopbacks"]) == (1, 10, 1, 2)
    assert rec["cumulative_rows"] == 210 and rec["failed_search_id"] == r.first.search_id
    new = r.ledger.get_search(rec["new_search_id"])
    assert new.repeat_of == r.first.search_id and new.opened_reason == "watcher_loopback"
    assert new.search_space["kind"] == "bounds" and (new.range_start, new.range_end_exclusive) == RANGE
    assert r.ledger.search_state(r.first.search_id) == "closed"
    first, second = r.argv[0][1], r.argv[1][1]
    assert "--warm-start-window" in first and not [a for a in second if a.startswith("--warm-start")]
    assert second[second.index("--step1-search-id") + 1] == new.search_id
    assert any("[LOOP-BACK]" in t for t in r.texts)


def g_evidence_hashed(W, tmp, mp):
    """Rule 9: the record names every file the decision read, with the sha256 of its bytes."""
    r = Rig(W, tmp, mp, own=[60, 60], policy=on(), drop_scored=20)
    r.run()
    rec = r.loops()[0]
    assert rec["step"] == 3 and len(rec["evidence"]) == 3
    assert [Path(e["file"]).name for e in rec["evidence"]] == [
        "provenance.json", "bidirectional_survivors_binary.npz", "survivors_with_scores.json"]
    for e in rec["evidence"][:2] + [rec["policy_file"]]:
        assert sha(e["file"]) == e["sha256"], e


def g_step3_counts_own_scored(W, tmp, mp):
    """Step 3: 60 own survivors, 20 without a scored row -> 40 own, though 240 rows are in the file."""
    r = Rig(W, tmp, mp, own=[60, 80], policy=on(), drop_scored=20).run()
    assert r.steps == [1, 2, 3, 1, 2, 3] and not r.halted
    assert r.loops()[0]["own_survivors"] == 40


def g_limit_then_escalate(W, tmp, mp):
    """N loop-backs, each from the search before it, then today's halt."""
    r = Rig(W, tmp, mp, own=[0, 1, 2], policy=on()).run()
    assert r.steps == [1, 1, 1] and r.halted
    a, b = r.loops()
    assert b["failed_search_id"] == a["new_search_id"] != b["new_search_id"]
    assert [a["attempt"], b["attempt"]] == [1, 2]
    # fix round 4: the line halt_written follows, once the halt file is there and the text went out
    assert [x["action"] for x in r.log[-3:]] == ["loopback_refused", "escalate", "halt_written"]
    assert "2 of 2 loop-backs used" in r.log[-2]["reasoning"] == r.log[-1]["reasoning"]


def g_step5_contract(W, tmp, mp):
    """Only the all-families-failed exit code loops back; codes 1 and 2 halt as today."""
    d = tmp / "loop"
    d.mkdir()
    r = Rig(W, d, mp, own=[60, 60], policy=on(), step5=[EXIT, 0]).run(end=5)
    assert r.steps == [1, 2, 3, 4, 5] * 2 and not r.halted
    assert r.loops()[0]["trigger"] == "step5_all_families_failed"
    for code in (1, 2):
        d = tmp / f"rc{code}"
        d.mkdir()
        r = Rig(W, d, mp, own=[60], policy=on(), step5=[code]).run(end=5)
        assert r.steps == [1, 2, 3, 4, 5] and r.halted and not r.loops()


def g_unregistered_reason_closes_nothing(W, tmp, mp):
    """Ledger without the new opened_reason: escalate, and the failed search stays open."""
    r = Rig(W, tmp, mp, own=[0], policy=on(), reason=False).run()
    assert r.steps == [1] and r.halted and not r.loops()
    assert r.ledger.search_state(r.first.search_id) == "open"


def g_not_this_runs_generation(W, tmp, mp):
    """A generation that is not the child of the one before this Step 1 is not counted: escalate."""
    r = Rig(W, tmp, mp, own=[60], policy=on())
    r.break_parent = True
    r.run()
    assert r.steps == [1] and r.halted and "could not be counted" in r.log[-1]["reasoning"]


def g_run_without_step1(W, tmp, mp):
    """A run started at Step 3 has no survivors of its own and no Step 1 in its range: as today."""
    r = Rig(W, tmp, mp, own=[], policy=on(), pins=None)
    r.publish(0, 5000)
    r.run(start=3, end=3)
    assert r.steps == [3] and not r.halted and not r.loops()


def g_other_search_untouched(W, tmp, mp):
    """If the operator replaced the search meanwhile, that search is not closed."""
    r = Rig(W, tmp, mp, own=[60], policy=on(), drop_scored=20)
    child, opened = r.child, []

    def swap(cmd, step):
        if step == 3:
            r.ledger.close_search(r.first.search_id, "operator")
            final = W._step1_cli_final_params(r.agent, PARAMS, None)
            opened.append(r.ledger.open_search(
                configuration=W.step1_presented_configuration(final, None), range_start=0,
                range_end_exclusive=10, opened_reason="operator", opened_by_ref="t",
                repository_commit="t", dataset={
                    "dataset_version_id": "v1", "dataset_sha256": "d" * 64,
                    "input_manifest_sha256": "m" * 64, "dataset_lineage_id": "lin"})[0])
        return child(cmd, step)
    r.child = swap
    r.run()
    assert r.halted and not r.loops() and r.ledger.search_state(opened[0].search_id) == "open"
    assert "not the one this run used" in r.log[-1]["reasoning"]


def g_settings(W, tmp, mp):
    """window_trials and the null minimum reach the run; a completed search is followed, not closed."""
    r = Rig(W, tmp, mp, own=[49, 50], policy=on(min_own_survivors=None, window_trials=7))
    child = r.child

    def complete(cmd, step):
        if step == 1 and r.n == 0:
            r.ledger._append_event(r.first.search_id, ledger_mod.selector_key(
                r.first.prng_base, r.first.required_modes), "completed", "test", deterministic=True)
        return child(cmd, step)
    r.child = complete
    r.run()
    assert r.steps == [1, 1, 2, 3] and not r.halted
    second = r.argv[1][1]
    assert second[second.index("--trials") + 1] == "7"
    assert r.ledger.search_state(r.first.search_id) == "completed"


class Die(BaseException):
    """The WATCHER process is killed here."""


def stop_by(r, how):
    if how == "halt_file":
        (r.tmp / "halt").write_text("operator stop")
    else:
        r.agent._pipeline_running = False      # what _graceful_shutdown does on SIGTERM


def stop_in_step(r, at, how):
    child = r.child

    def stopped(cmd, step):
        out = child(cmd, step)
        if step == at:
            stop_by(r, how)
        return out
    r.child = stopped


def g_stop_leaves_search_alone(W, tmp, mp):
    """A stop during the failing step: nothing closed, opened or launched, and the skip is recorded."""
    for how in ("halt_file", "sigterm"):
        for at, own, kw in ((1, 0, {}), (3, 60, {"drop_scored": 20}), (5, 60, {"step5": [EXIT]})):
            d = tmp / f"{how}{at}"
            d.mkdir()
            r = Rig(W, d, mp, own=[own, 60], policy=on(), **kw)
            stop_in_step(r, at, how)
            r.run(end=5)
            assert r.steps == list(range(1, at + 1)), (how, at, r.steps)
            assert r.ledger.search_state(r.first.search_id) == "open" and not r.chain() and not r.loops()
            skip = [x for x in r.log if x["action"] == "loopback_skipped_stop"]
            assert len(skip) == 1 and "stop" in skip[0]["reasoning"] and skip[0]["step"] == at
            assert not any("LOOP-BACK" in t for t in r.texts)


def g_stop_before_close(W, tmp, mp):
    """The stop arrives while the loop-back is being prepared: still nothing is closed."""
    for how in ("halt_file", "sigterm"):
        d = tmp / how
        d.mkdir()
        r = Rig(W, d, mp, own=[0, 60], policy=on())
        freeze = W.p05_freeze_dataset

        def late(run_label="x"):
            if run_label == "watcher_loopback":
                stop_by(r, how)
            return freeze(run_label)
        mp.setattr(W, "p05_freeze_dataset", late)
        r.run()
        assert r.steps == [1] and r.ledger.search_state(r.first.search_id) == "open" and not r.chain()
        assert [x["action"] for x in r.log if "loopback" in x["action"]] == ["loopback_skipped_stop"]


def g_stop_keeps_operators_halt_text(W, tmp, mp):
    """Own survivors cannot be counted AND the operator stopped: the halt file stays the operator's."""
    r = Rig(W, tmp, mp, own=[60], policy=on())
    r.break_parent = True
    stop_in_step(r, 1, "halt_file")
    r.run()
    assert (tmp / "halt").read_text() == "operator stop"
    assert [x["action"] for x in r.log if "loopback" in x["action"]] == ["loopback_skipped_stop"]


def killed_at(r, n_children):
    """Run until `n_children` children have run, then die as the next one starts."""
    child = r.child

    def die(cmd, step):
        if len(r.argv) == n_children:
            raise Die
        return child(cmd, step)
    r.child = die
    with pytest.raises(Die):
        r.run()
    r.child = child


def g_restart_keeps_count(W, tmp, mp):
    """Killed after loop-back 1 or 2 of 2, restarted: 2 in all, then the escalation, every time."""
    for done in (1, 2):
        d = tmp / str(done)
        d.mkdir()
        r = Rig(W, d, mp, own=[0] * 9, policy=on(), pins=None)
        killed_at(r, done)
        assert len(r.loops()) == done
        r.restart().run()
        assert len(r.loops()) == len(r.chain()) == 2, (done, len(r.loops()))
        assert [x["attempt"] for x in r.loops()] == [1, 2]
        for _ in range(2):      # a person clears the halt and starts it again: still no third one
            assert r.halted and "2 of 2 loop-backs used" in r.log[-1]["reasoning"]
            n = len(r.argv)
            r.restart().run()
            assert len(r.argv) == n + 1 and len(r.chain()) == 2


def g_killed_before_record(W, tmp, mp):
    """Killed between opening the new search and writing the record: the ledger still counts it."""
    r = Rig(W, tmp, mp, own=[0] * 9, policy=on(), pins=None)
    log = W.WatcherAgent._log_decision

    def die(self, record):
        if record["action"] == "loopback_to_step1" and record["attempt"] == 2:
            raise Die
        return log(self, record)
    mp.setattr(W.WatcherAgent, "_log_decision", die)
    with pytest.raises(Die):
        r.run()
    mp.setattr(W.WatcherAgent, "_log_decision", log)
    r.restart().run()
    assert len(r.chain()) == 2 and r.halted and "2 of 2 loop-backs used" in r.log[-1]["reasoning"]


def g_edited_record_not_trusted(W, tmp, mp):
    """The stored count is checked by hash: an edited line is not read; the ledger decides."""
    r = Rig(W, tmp, mp, own=[0] * 9, policy=on(), pins=None)
    killed_at(r, 2)
    path = tmp / "watcher_decisions.jsonl"
    text = path.read_text()
    assert text.count('"loopbacks_used": 2') == 1
    path.write_text(text.replace('"loopbacks_used": 2', '"loopbacks_used": 0'))
    before = sha(path)
    r.restart().run()
    assert len(r.chain()) == 2 and r.halted
    refused = [x for x in r.log if x["action"] == "loopback_refused"][-1]
    assert refused["loopbacks_used"] == 2 and Path(refused["count_file"]["file"]).name == path.name
    assert len(refused["count_file"]["sha256"]) == 64 and before


def g_second_watcher_sees_count(W, tmp, mp):
    """A second WATCHER started while the first one's loop-back search runs shares its count."""
    r = Rig(W, tmp, mp, own=[0] * 9, policy=on(), pins=None)
    child = r.child
    first = r.agent

    def spawn(cmd, step):
        if len(r.argv) == 1 and r.agent is first:       # loop-back 1 done, its Step 1 starting
            r.agent = W.WatcherAgent(first.config)
            r.run()
            assert r.halted
            (tmp / "halt").unlink()                     # so the first one is not merely stopped
        return child(cmd, step)
    r.child = spawn
    r.run()
    assert len(r.chain()) == 2 and r.halted


def g_passed_run_ends_count(W, tmp, mp):
    """A window that passed Step 5 ends the chain: the next failing window has its own N."""
    r = Rig(W, tmp, mp, own=[0, 0, 60, 0, 0, 0], policy=on(), pins=None).run(end=5)
    assert r.steps == [1, 1, 1, 2, 3, 4, 5] and not r.halted
    r.restart().run(end=5)
    assert [x["attempt"] for x in r.loops()] == [1, 2, 1, 2] and r.halted


def g_stopped_window_is_not_a_pass(W, tmp, mp):
    """Halt file during a failing LAST step: the skipped window must not end the count."""
    r = Rig(W, tmp, mp, own=[0] * 9, policy=on(), pins=None)
    child = r.child

    def stop_third(cmd, step):
        out = child(cmd, step)
        if len(r.argv) == 3:
            stop_by(r, "halt_file")
        return out
    r.child = stop_third
    r.run(end=1)
    assert len(r.loops()) == 2 and len(r.argv) == 3
    r.restart().run(end=1)
    assert len(r.loops()) == 2 and r.halted and len(r.argv) == 3


def g_full_run_is_a_pass(W, tmp, mp):
    """Steps 1 to 6: the run leaves the loop by a break after Step 6, and the window still passed."""
    r = Rig(W, tmp, mp, own=[0, 0, 60, 0, 0, 0], policy=on(), pins=None)
    step6 = W.WatcherAgent.evaluate_results

    def passes(self, step, results, run_number=1):
        decision, context = step6(self, step, results, run_number)
        if step == 6:
            decision = W.AgentDecision(success_condition_met=True, confidence=1.0, reasoning="stub",
                                       recommended_action="proceed", parse_method="stub")
        return decision, context
    mp.setattr(W.WatcherAgent, "evaluate_results", passes)
    r.run(end=6)
    assert r.steps[:7] == [1, 1, 1, 2, 3, 4, 5] and not r.halted
    r.restart().run(end=6)
    assert [x["attempt"] for x in r.loops()] == [1, 2, 1, 2] and r.halted


def g_partial_run_keeps_count(W, tmp, mp):
    """Runs that stop before Step 5 do not show that the window passes: N stays spent."""
    for end in (1, 3):
        d = tmp / str(end)
        d.mkdir()
        r = Rig(W, d, mp, own=[60] * 12, policy=on(), pins=None, step5=[EXIT] * 12).run(end=5)
        assert len(r.chain()) == 2 and r.halted
        r.restart().run(end=end)
        assert not r.halted
        r.restart().run(end=5)
        assert len(r.chain()) == 2 and r.halted, (end, len(r.chain()))


def g_operator_search_starts_count(W, tmp, mp):
    """The other way to a new count: the operator opens a search, here a repeat of the last one."""
    r = Rig(W, tmp, mp, own=[0] * 9, policy=on(), pins=None).run()
    assert len(r.chain()) == 2 and r.halted
    top = r.ledger.get_search(r.chain()[0])
    r.ledger.close_search(top.search_id, "operator")
    r.ledger.open_search(
        configuration=top.configuration(), range_start=RANGE[0], range_end_exclusive=RANGE[1],
        dataset={k: getattr(top, k) for k in ("dataset_version_id", "dataset_sha256",
                                              "input_manifest_sha256", "dataset_lineage_id")},
        opened_reason="operator", opened_by_ref="t", repository_commit="t", repeat_of=top.search_id)
    r.restart().run()
    assert [x["attempt"] for x in r.loops()] == [1, 2, 1, 2] and r.halted


def outcomes(r):
    """How each failing window ended, in order (the escalate line of a refusal is not counted twice)."""
    return [x["action"] for x in r.log if x["action"].startswith("loopback_")
            and x["action"] != "loopback_run_passed"]


def g_cleared_stop_is_not_silent(W, tmp, mp):
    """A halt set during a failing step and cleared before the loop top, at each trigger step: the
    window gets its loop-back, and when N is used the next failing one still escalates."""
    for at, kw in ((1, dict(own=[0] * 4)), (3, dict(own=[60] * 4, drop_scored=20)),
                   (5, dict(own=[60] * 4, step5=[EXIT] * 4))):
        d = tmp / str(at)
        d.mkdir()
        r = Rig(W, d, mp, policy=on(max_loopbacks=1), **kw)
        stop_in_step(r, at, "halt_file")
        cleared = []
        # only once the stop is recorded: waiting for a slow child process also calls time.sleep
        mp.setattr(W.time, "sleep", lambda s, d=d, c=cleared, r=r: None if c else (
            (d / "halt").exists() and "loopback_skipped_stop" in (d / "watcher_decisions.jsonl").read_text()
            and (c.append(1), (d / "halt").unlink())))
        # only the first stop: the second failing window must halt by WATCHER's own hand
        child, n = r.child, []

        def once(cmd, step, r=r, child=child, n=n, at=at):
            if step == at and n:
                return Rig.child(r, cmd, step)
            if step == at:
                n.append(1)
            return child(cmd, step)
        r.child = once
        r.run(end=5)
        assert cleared and len(r.argv) == 2 * at, (at, r.steps)
        assert outcomes(r) == ["loopback_skipped_stop", "loopback_to_step1", "loopback_refused"], (at, outcomes(r))
        assert r.halted and "1 of 1 loop-backs used" in r.log[-1]["reasoning"]


def g_stop_then_next_start_loops(W, tmp, mp):
    """A stop during the failing window (file or signal): the next start does the loop-back first. It
    does not run the failed search again, and a search that is already complete is no silent end."""
    for how in ("halt_file", "sigterm"):
        for complete in (False, True):
            d = tmp / f"{how}{complete}"
            d.mkdir()
            r = Rig(W, d, mp, own=[60, 60], policy=on(), step5=[EXIT, 0])
            stop_in_step(r, 5, how)
            r.run(end=5)
            assert outcomes(r) == ["loopback_skipped_stop"] and not r.chain()
            if how == "sigterm":
                assert not r.halted, "a shutdown request is not an escalation"
            if complete:
                r.ledger._append_event(r.first.search_id, ledger_mod.selector_key(
                    r.first.prng_base, r.first.required_modes), "completed", "test", deterministic=True)
            r.child = types.MethodType(Rig.child, r)
            r.restart().run(end=5)
            assert r.steps == [1, 2, 3, 4, 5] * 2 and not r.halted, (how, complete, r.steps)
            rec = r.loops()[0]
            assert rec["trigger"] == "step5_all_families_failed" and len(r.chain()) == 1
            assert len(rec["resumed_from"]["sha256"]) == 64
            second = r.argv[5][1]
            assert second[second.index("--step1-search-id") + 1] == rec["new_search_id"]


def g_uncountable_window_under_a_stop(W, tmp, mp):
    """Survivors that could not be counted while the operator stopped WATCHER: the next start says so
    and halts; after that halt is cleared the search runs again."""
    r = Rig(W, tmp, mp, own=[60, 60], policy=on())
    r.break_parent = True
    stop_in_step(r, 1, "halt_file")
    r.run()
    assert not r.chain() and r.steps == [1]
    assert "could not be counted" in [x for x in r.log if x["action"] == "window_failed"][0]["reasoning"]
    r.break_parent, r.child = False, types.MethodType(Rig.child, r)
    r.restart().run()
    assert r.steps == [1] and r.halted and "could not be counted" in r.log[-1]["reasoning"]
    r.restart().run()
    assert r.steps == [1, 1, 2, 3] and not r.halted


KILL_POINTS = ("window_recorded", "before_begin", "in_transaction_after_close",
               "in_transaction_after_open", "committed")


def _run_and_die(r, W, point):
    """Forked child: run the pipeline and SIGKILL this process at `point` of the first loop-back."""
    import signal
    L = ledger_mod.Step1SearchLedger
    event, opened = L._append_event, L.open_search

    def die():
        os.kill(os.getpid(), signal.SIGKILL)

    def append(self, sid, sel, ev, reason, **kw):
        out = event(self, sid, sel, ev, reason, **kw)
        if (ev, point) in (("closed", "in_transaction_after_close"), ("opened", "in_transaction_after_open")):
            die()
        return out

    def open_(self, **kw):
        if point == "before_begin":
            die()
        out = opened(self, **kw)
        die()
        return out
    L._append_event, L.open_search = append, open_
    log = W.WatcherAgent._log_decision

    def record(self, x):
        log(self, x)
        if point == "window_recorded" and x["action"] == "window_failed":
            die()
    W.WatcherAgent._log_decision = record
    try:
        r.run()
    finally:
        os._exit(7)     # not reached when the kill works


def g_killed_anywhere_next_start_continues(W, tmp, mp):
    """SIGKILL in a real second process: the ledger holds the old search alone or the new one alone,
    never neither, and the next start goes on from each, with the count right."""
    import multiprocessing
    for point in KILL_POINTS:
        d = tmp / point
        d.mkdir()
        r = Rig(W, d, mp, own=[0, 0, 0, 0], policy=on(), pins=None)
        p = multiprocessing.get_context("fork").Process(target=_run_and_die, args=(r, W, point))
        p.start()
        p.join(120)
        assert p.exitcode == -9, (point, p.exitcode)
        old, new = r.ledger.search_state(r.first.search_id), r.chain()
        if point == "committed":
            assert old == "closed" and [r.ledger.search_state(x) for x in new] == ["open"], (point, old, new)
        else:
            assert old == "open" and not new, (point, old, new)
        r.own, r.n, r.gen = [0, 0], 1, "gen-1"      # the parent's view of what the killed run published
        r.restart().run()
        # what is left to run is loop-back 1's and 2's Step 1, then the halt: never the failed search
        assert r.steps == [1, 1] and len(r.chain()) == 2 and r.halted, (point, r.steps)
        assert "2 of 2 loop-backs used" in r.log[-1]["reasoning"]


def g_open_refusal_changes_nothing(W, tmp, mp):
    """The ledger refuses the new search (an empty dataset field): the old one is still open."""
    r = Rig(W, tmp, mp, own=[0], policy=on())
    W.p05_freeze_dataset().dataset_lineage_id = None
    r.run()
    assert r.steps == [1] and r.halted and not r.chain()
    assert r.ledger.search_state(r.first.search_id) == "open"
    assert "nothing was closed or opened" in r.log[-1]["reasoning"]


def g_one_winner(W, tmp, mp):
    """Two WATCHERs past the 'still selected' check together: one replaces the search, one is refused."""
    r = Rig(W, tmp, mp, own=[], policy=on(), pins=None)
    L = ledger_mod.Step1SearchLedger
    opened, got = L.open_search, []

    def race(self, **kw):
        mp.setattr(L, "open_search", opened)
        got.append(opened(self, **kw)[0].search_id)      # the other WATCHER commits first
        return opened(self, **kw)
    mp.setattr(L, "open_search", race)
    r.agent._pipeline_running = True
    with pytest.raises(W.LoopbackError):
        W.open_loopback_search(r.agent, dict(PARAMS), r.first.search_id, RANGE[0], "race")
    assert r.chain() == got and r.ledger.search_state(got[0]) == "open"


def g_skipped_step5_is_not_a_pass(W, tmp, mp):
    """Step 5 skipped as fresh trained nothing on this window: N stays spent."""
    r = Rig(W, tmp, mp, own=[60] * 12, policy=on(), pins=None, step5=[EXIT] * 12).run(end=5)
    assert len(r.chain()) == 2 and r.halted
    stub = W.check_output_freshness
    mp.setattr(W, "check_output_freshness", lambda step: (True, "stub: fresh", False) if step == 5 else stub(step))
    r.restart().run(end=5)
    assert not r.halted and r.steps[-4:] == [1, 2, 3, 4]
    assert not [x for x in r.log if x["action"] in ("loopback_run_passed", "loopback_pass_not_counted")]
    mp.setattr(W, "check_output_freshness", stub)
    r.restart().run(end=5)
    assert len(r.chain()) == 2 and r.halted


def g_edited_window_not_used(W, tmp, mp):
    """An edited window_failed line fails its hash and is not acted on: the window counts as unjudged
    and is judged again from the published generation, with that file's own start seed."""
    r = Rig(W, tmp, mp, own=[0, 60], policy=on())
    stop_in_step(r, 1, "halt_file")
    r.run()
    path = tmp / "watcher_decisions.jsonl"
    text = path.read_text()
    assert text.count('"window_failed"') == 1
    path.write_text(text.replace('"seed_start": 5000', '"seed_start": 6000'))
    assert path.read_text() != text
    r.child = types.MethodType(Rig.child, r)
    r.restart().run()
    assert r.steps == [1, 1, 2, 3] and not r.halted
    assert [(x["own_survivors"], x["seed_start"]) for x in r.loops()] == [(0, 5000)]


def rc0(r, effect):
    """Step 5 exits 0 and `effect()` is all it did to the model folder."""
    def child(cmd, step):
        if step != 5:
            return Rig.child(r, cmd, step)
        r.argv.append((5, list(cmd)))
        effect()
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
    r.child = child


def passes(r):
    return [x for x in r.log if x["action"] == "loopback_run_passed"]


def g_pass_needs_a_new_model(W, tmp, mp):
    """Exit 0 is not a pass by itself: this Step 5 must have written the model its sidecar names. N is
    used up first; after a Step 5 that wrote none, the next failing window still has no loop-back."""
    other = Path("models/reinforcement/best_model.pth")
    cases = {
        "nothing_written": lambda: None,
        "same_bytes_again": lambda: (MODEL.write_bytes(MODEL.read_bytes()), os.utime(SIDECAR)),
        "only_a_new_sidecar": lambda: SIDECAR.write_text(SIDECAR.read_text().replace('"run": "', '"run": "new ')),
        "a_failed_familys_file": lambda: other.write_text("left by a family that failed"),
        "old_sidecar_names_a_changed_file": lambda: MODEL.write_text("overwritten by a family that failed"),
        "model_file_missing": lambda: (write_model("new"), MODEL.unlink()),
        "sidecar_names_no_model": lambda: write_model("new", checkpoint_path=None),
    }
    for name, effect in cases.items():
        d = tmp / name
        d.mkdir()
        r = Rig(W, d, mp, own=[0, 0, 60, 0, 0, 0], policy=on(), pins=None)
        write_model("an earlier pass")
        rc0(r, effect)
        r.run(end=5)
        assert r.steps == [1, 1, 1, 2, 3, 4, 5] and not r.halted, (name, r.steps)
        assert not passes(r), name
        assert r.log[-2]["action"] == "loopback_pass_not_counted" and r.log[-2]["model"], name
        r.restart().run(end=5)
        assert len(r.chain()) == 2 and r.halted, (name, len(r.chain()))


def g_pass_records_both_hashes(W, tmp, mp):
    """Rule 9: the pass names the model file and the sidecar, with the sha256 before and after Step 5."""
    r = Rig(W, tmp, mp, own=[60, 60], policy=on(), pins=None, step5=[0, 0]).run(end=5)
    one = {p.name: sha(p) for p in (MODEL, SIDECAR)}
    r.restart().run(end=5)
    two = {p.name: sha(p) for p in (MODEL, SIDECAR)}
    a, b = passes(r)
    for rec, before, after in ((a, {}, one), (b, one, two)):
        assert rec["model"] == {"file": MODEL.name, "sha256_before": before.get(MODEL.name),
                                "sha256_after": after[MODEL.name]}
        assert rec["sidecar"] == {"file": SIDECAR.name, "sha256_before": before.get(SIDECAR.name),
                                  "sha256_after": after[SIDECAR.name]}
        assert rec["record_sha256"] == W._loopback_record_sha256(rec)


def complete(r):
    r.ledger._append_event(r.first.search_id, ledger_mod.selector_key(
        r.first.prng_base, r.first.required_modes), "completed", "test", deterministic=True)


def killed_in(r, at, end, when="after", done=False):
    """SIGKILL in a real second process, before or right after the child of step `at`."""
    import multiprocessing
    import signal

    def child(cmd, step):
        if (step, when) == (at, "before"):
            os.kill(os.getpid(), signal.SIGKILL)
        out = Rig.child(r, cmd, step)
        if step == 1 and done:
            complete(r)
        if step == at:
            os.kill(os.getpid(), signal.SIGKILL)
        return out

    def go():
        r.child = child
        try:
            r.run(end=end)
        finally:
            os._exit(7)
    p = multiprocessing.get_context("fork").Process(target=go)
    p.start()
    p.join(120)
    assert p.exitcode == -9, p.exitcode
    if (at, when) != (1, "before"):
        r.own, r.n, r.gen = r.own[1:], 1, "gen-1"   # the parent's view of what the killed run published
        with np.load(".s172_accumulator/current/bidirectional_survivors_binary.npz") as z:
            r.seeds = z["seeds"]


def g_unjudged_window_is_settled(W, tmp, mp):
    """WATCHER dies after a step's child and before it judges the window. The next start judges it from
    the published generation, or halts with a text. It never ends without a word."""
    for done in (False, True):
        for at, kw in ((1, dict(own=[0, 60])), (1, dict(own=[60, 60])), (3, dict(own=[60, 60], drop_scored=20)),
                       (5, dict(own=[60, 60], step5=[EXIT, 0]))):
            d = tmp / f"{done}{at}{kw['own'][0]}"
            d.mkdir()
            r = Rig(W, d, mp, policy=on(), pins=None, **kw)
            own = kw["own"][0]
            killed_in(r, at, 5, done=done)
            assert [x["action"] for x in r.log if x["action"] != "own_survivors_enough"] == [
                "window_started"] + ["proceed"] * (at - 1)
            r.restart().run(end=5)
            if own == 0:                        # too few own survivors at Step 1: judged, looped back
                assert len(r.chain()) == 1 and r.steps == [1, 2, 3, 4, 5] and not r.halted, (done, at, r.steps)
                rec = r.loops()[0]
                assert rec["own_survivors"] == 0 and rec["attempt"] == 1
                assert len(rec["resumed_from"]["sha256"]) == 64
                assert Path(rec["evidence"][0]["file"]).name == "provenance.json"
                continue
            assert r.halted and not r.chain() and r.steps == [], (done, at, r.steps)
            text = [t for t in r.texts if "CRITICAL" in t]
            assert len(text) == 1 and "before it judged" in text[0] and "--start-step 2" in text[0], text
            if not done:                        # the person was told: the search goes on
                r.restart().run(end=1)
                assert r.steps == [1] and not r.halted


def g_nothing_published_runs_again(W, tmp, mp):
    """Killed before Step 1 published anything: an open search runs its Step 1 again, a complete one
    has nothing to run and halts with a text."""
    for done in (False, True):
        d = tmp / str(done)
        d.mkdir()
        r = Rig(W, d, mp, own=[60], policy=on(), pins=None)
        killed_in(r, 1, 5, when="before")
        if done:
            complete(r)
        r.restart().run(end=3)
        if done:
            assert r.steps == [] and r.halted and "no survivor generation was published" in r.log[-1]["reasoning"]
        else:
            assert r.steps == [1, 2, 3] and not r.halted


def g_judged_window_is_not_settled_again(W, tmp, mp):
    """A run that judged its last step, or a later start that did, leaves nothing to settle."""
    for end in (1, 3, 5):
        d = tmp / str(end)
        d.mkdir()
        r = Rig(W, d, mp, own=[60, 60], policy=on(), pins=None, step5=[0, 0]).run(end=end)
        r.restart().run(end=end)
        assert r.steps == list(range(1, end + 1)) * 2 and not r.halted, (end, r.steps)
        assert "window_settled" not in lines(r), "its own proceed settled it, no later start had to"
    d = tmp / "by_hand"
    d.mkdir()
    r = Rig(W, d, mp, own=[60, 60], policy=on(), pins=None, step5=[0, 0])
    killed_in(r, 3, 5, when="before")
    r.restart().run(start=3, end=5)
    r.restart().run(end=5)
    assert r.steps == [3, 4, 5, 1, 2, 3, 4, 5] and not r.halted, r.steps
    d = tmp / "killed_in_step6"         # Step 5 was judged: Step 6 sends nothing back
    d.mkdir()
    r = Rig(W, d, mp, own=[60, 60], policy=on(), pins=None, step5=[0, 0])
    killed_in(r, 6, 6, when="before")
    r.restart().run(end=5)
    assert r.steps == [1, 2, 3, 4, 5] and not r.halted, r.steps
    d = tmp / "killed_in_step6_no_pass_record"      # Step 5 was skipped as fresh: only its proceed says so
    d.mkdir()
    r = Rig(W, d, mp, own=[60, 60], policy=on(), pins=None)
    write_model("an earlier pass")
    with mp.context() as m:
        m.setattr(W, "check_output_freshness", lambda step: (step == 5, "stub", False))
        killed_in(r, 6, 6, when="before")
        assert r.log[-1]["action"] == "proceed" and not passes(r)
        r.restart().run(end=5)
    assert r.steps == [1, 2, 3, 4] and not r.halted, r.steps
    assert "window_settled" not in lines(r), "its own proceed settled it, no later start had to"


def g_retried_step1_is_judged(W, tmp, mp):
    """WATCHER judged Step 1 and runs it again (action retry): its own earlier note does not halt it."""
    r = Rig(W, tmp, mp, own=[60, 60], policy=on(), pins=None)
    real, n = W.WatcherAgent.evaluate_results, []

    def retry_once(self, step, results, run_number=1):
        decision, context = real(self, step, results, run_number)
        if step == 1 and not n:
            n.append(1)
            decision = W.AgentDecision(success_condition_met=False, confidence=0.5, reasoning="stub",
                                       recommended_action="retry", parse_method="stub")
        return decision, context
    mp.setattr(W.WatcherAgent, "evaluate_results", retry_once)
    mp.setattr(W.WatcherAgent, "_handle_retry", lambda self, step, decision, context: True)
    r.run()
    assert r.steps == [1, 1, 2, 3] and not r.halted, r.steps


def g_torn_line_keeps_the_window(W, tmp, mp):
    """A log line cut short by a full disk swallows the note after it. One torn line, before Step 1 or
    during it, does not lose a failed window."""
    for when in ("before", "during"):
        d = tmp / when
        d.mkdir()
        r = Rig(W, d, mp, own=[0, 60], policy=on(), pins=None)
        log = d / "watcher_decisions.jsonl"

        def tear():
            with open(log, "a") as f:
                f.write('{"step": 2, "action": "proceed", "reas')   # the reader does look at this line
        if when == "before":
            tear()
        stop_in_step(r, 1, "halt_file")
        stopped = r.child
        r.child = lambda cmd, step: (stopped(cmd, step), when == "during" and tear())[0]
        r.run()
        complete(r)
        r.child = types.MethodType(Rig.child, r)
        r.restart().run()
        assert len(r.chain()) == 1 and r.steps == [1, 1, 2, 3] and not r.halted, (when, r.steps)


def g_real_compare_runner(W, tmp, mp):
    """Row B94 Q4: the REAL Step 5 compare runner with its family children stubbed. Every family fails:
    it exits 3 (B136: each family recorded a fit failure) and puts the earlier model back; reported to WATCHER as exit 0 here (rc0), that is still no
    pass. One family trains: a pass. (The real exit 3 reaching WATCHER: tests/test_b136_step5_all_families_failed.py.)"""
    import meta_prediction_optimizer_anti_overfit as MPO
    for trained in (None, "catboost"):
        d = tmp / str(trained)
        d.mkdir()
        r = Rig(W, d, mp, own=[0, 0, 60, 0, 0, 0], policy=on(), pins=None)
        write_model("an earlier pass")
        old, codes = {p: p.read_bytes() for p in (MODEL, SIDECAR)}, []

        def family(cmd, env=None, **kw):
            name = cmd[cmd.index("--model-type") + 1]
            if name != trained:  # [B136 s308a] a real fit failure: its record where the parent says, exit 3
                Path(env[MPO.B136_CHILD_OUTCOME_ENV]).write_text(json.dumps(
                    {"schema": MPO.B136_CHILD_OUTCOME_SCHEMA, "family": name, "kind": "fit_failure", "exit": 3,
                     "reason": "stub"}))
                return subprocess.CompletedProcess(cmd, 3)
            # [s308a, owner 2026-12-12 01:11] as the B94 tests: since B94 option D a family writes its sidecar to the
            # path the parent gives it (S88_COMPARE_CHILD_SIDECAR) and only its model file to models/reinforcement;
            # a canonical sidecar written by a child is refused (meta_prediction_optimizer_anti_overfit.py B94 R2 Q4)
            MODEL.parent.mkdir(parents=True, exist_ok=True)
            MODEL.write_text("model of this pass")
            Path(env["S88_COMPARE_CHILD_SIDECAR"]).write_text(json.dumps(
                {"model_type": "catboost", "feature_schema": {}, "pad": "x" * 60, "checkpoint_path": str(MODEL),
                 "run": "this pass"}))
            return subprocess.CompletedProcess(cmd, 0)

        def runner():
            with mp.context() as m:
                m.setattr(MPO.subprocess, "run", family)
                codes.append(MPO._s88_run_compare_models(
                    {"survivors": "s.json", "lottery_data": "l.json", "trials": 1}))
        rc0(r, runner)
        r.run(end=5)
        assert codes == [3 if trained is None else 0]  # [B136] every family failed by a fit failure: 3
        assert ({p: p.read_bytes() for p in old} == old) == (trained is None)
        assert len(passes(r)) == (trained is not None)
        r.restart().run(end=5)
        assert len(r.chain()) == (2 if trained is None else 4) and r.halted


def g_running_watcher_is_not_dead(W, tmp, mp):
    """The window belongs to another WATCHER that still runs: this start does not judge it and does not
    halt the other one. The same note is acted on once that process is gone."""
    r = Rig(W, tmp, mp, own=[60, 60], policy=on(), pins=None)
    real, live = W.os.getpid, subprocess.Popen(["sleep", "300"])
    try:
        mp.setattr(W.os, "getpid", lambda: live.pid)
        r.child = lambda cmd, step: Rig.child(r, cmd, step) if step == 1 else (_ for _ in ()).throw(Die())
        with pytest.raises(Die):
            r.run(end=3)
        run_still_lasts(r)
        mp.setattr(W.os, "getpid", real)
        r.child = types.MethodType(Rig.child, r)
        complete(r)
        r.restart().run(end=3)
        assert r.steps == [1] and not r.halted, r.steps
    finally:
        live.kill()
        live.wait()
    r.restart().run(end=3)
    assert r.steps == [1] and r.halted
    d = tmp / "pid_used_again"          # another program runs under the dead WATCHER's pid
    d.mkdir()
    r = Rig(W, d, mp, own=[60, 60], policy=on(), pins=None)
    with mp.context() as m:
        m.setattr(W.os, "getpid", os.getppid)
        m.setattr(W, "_loopback_process", lambda pid: f"{pid}:1")
        r.child = lambda cmd, step: Rig.child(r, cmd, step) if step == 1 else (_ for _ in ()).throw(Die())
        with pytest.raises(Die):
            r.run(end=3)
    r.child = types.MethodType(Rig.child, r)
    r.restart().run(end=3)
    assert r.steps == [1] and r.halted


def g_safety_stop_is_told(W, tmp, mp):
    """Free disk or memory under its limit at a failing window: the stop is recorded, WATCHER halts with
    the CRITICAL text, nothing is closed, and the window is taken up once the halt is cleared."""
    for at, kw in ((1, dict(own=[0, 60], step5=[0])), (3, dict(own=[60, 80], drop_scored=20, step5=[0])),
                   (5, dict(own=[60, 60], step5=[EXIT, 0]))):
        d = tmp / str(at)
        d.mkdir()
        r = Rig(W, d, mp, policy=on(), pins=None, **kw)
        low = []
        mp.setattr(W, "check_safety", lambda d=d, low=low: not low and not (d / "halt").exists())

        def child(cmd, step, r=r, at=at, low=low):
            out = Rig.child(r, cmd, step)
            if step == at:
                low.append(1)
            return out
        r.child = child
        r.run(end=5)
        assert r.steps == list(range(1, at + 1)) and not r.chain(), (at, r.steps)
        assert outcomes(r) == ["loopback_skipped_stop"] and "safety check" in r.log[-1]["reasoning"]
        text = [t for t in r.texts if "CRITICAL" in t]
        assert r.halted and len(text) == 1 and "safety check" in text[0] and f"tep {at}" in text[0], r.texts
        low.clear()
        r.child = types.MethodType(Rig.child, r)
        r.restart().run(end=5)
        assert len(r.chain()) == 1 and not r.halted and r.steps[at:] == [1, 2, 3, 4, 5], (at, r.steps)


def g_persons_stop_sends_no_alarm(W, tmp, mp):
    """The halt file or a shutdown request: recorded, no CRITICAL text, the halt file not rewritten."""
    for how in ("halt_file", "sigterm"):
        d = tmp / how
        d.mkdir()
        r = Rig(W, d, mp, own=[60], policy=on(), step5=[EXIT])
        stop_in_step(r, 5, how)
        r.run(end=5)
        assert outcomes(r) == ["loopback_skipped_stop"] and not any("CRITICAL" in t for t in r.texts)
        assert r.halted == (how == "halt_file")
        assert not r.halted or (d / "halt").read_text() == "operator stop"


def g_window_outlives_other_escalations(W, tmp, mp):
    """A failed window ends only with its own refusal: not with the escalation of a step started by
    hand, and neither it nor an unjudged one with a failed search lookup."""
    from database_system import DistributedPRNGDatabase as DB
    d = tmp / "by_hand"
    d.mkdir()
    r = Rig(W, d, mp, own=[60, 60], policy=on(), pins=None, step5=[EXIT, 0])
    stop_in_step(r, 5, "halt_file")
    r.run(end=5)
    complete(r)
    r.child = lambda cmd, step: subprocess.CompletedProcess(cmd, 1, stdout="", stderr="x")
    r.restart().run(start=2, end=2)
    assert r.halted
    r.child = types.MethodType(Rig.child, r)
    r.restart().run(end=5)
    assert len(r.chain()) == 1 and not r.halted
    for failed in (True, False):
        d = tmp / f"lookup{failed}"
        d.mkdir()
        r = Rig(W, d, mp, own=[0, 60], policy=on(), pins=None)
        if failed:
            stop_in_step(r, 1, "halt_file")
            r.run()
            complete(r)
            r.child = types.MethodType(Rig.child, r)
        else:
            killed_in(r, 1, 3, done=True)
        real, n = DB.select_step1_search, len(r.argv)

        def locked(self, *a, **k):
            raise RuntimeError("database is locked")
        with mp.context() as m:
            m.setattr(DB, "select_step1_search", locked)
            r.restart().run()
        assert r.halted and len(r.argv) == n and "database is locked" in r.log[-1]["reasoning"]
        assert DB.select_step1_search is real
        r.restart().run()
        assert len(r.chain()) == 1 and not r.halted, failed


def g_edited_start_note_not_used(W, tmp, mp):
    """An edited window_started line fails its hash and is not acted on."""
    r = Rig(W, tmp, mp, own=[0, 60], policy=on(), pins=None)
    killed_in(r, 1, 3)
    path = tmp / "watcher_decisions.jsonl"
    text = path.read_text()
    assert text.count('"end_step": 3') == 1
    path.write_text(text.replace('"end_step": 3', '"end_step": 5'))
    r.restart().run()
    assert not r.chain() and r.steps == [1, 2, 3]


# ----------------------------------------------------------------------------- fix round 4 (s204a)
def resync(r, own):
    """The parent's view after another process ran: what Step 1 publishes next, and the files."""
    r.own = list(own)
    cur = Path(".s172_accumulator/current")
    if cur.exists():
        r.gen = json.loads((cur / "provenance.json").read_text())["generation_id"]
        r.n = len(list(Path(".s172_accumulator/generations").iterdir()))
        with np.load(cur / "bidirectional_survivors_binary.npz") as z:
            r.seeds = z["seeds"]
    r.child = types.MethodType(Rig.child, r)


def in_process(fn, code=0):
    """`fn` in a real second process that then ends. `code`: the exit code expected (-9: it was killed)."""
    import multiprocessing

    def go():
        try:
            fn()
            os._exit(0)
        finally:
            os._exit(7)
    p = multiprocessing.get_context("fork").Process(target=go)
    p.start()
    p.join(120)
    assert p.exitcode == code, p.exitcode


def die():
    import signal
    os.kill(os.getpid(), signal.SIGKILL)


def left_in_step3(r, how, done=True):
    """A WATCHER in another process that has a window and is in Step 3 of it (hung, suspended, a zombie)
    or lives on after its run was stopped there (idle). The process is returned."""
    import multiprocessing
    import signal
    ctx = multiprocessing.get_context("fork")
    ready = ctx.Event()

    def go():
        def child(cmd, step):
            out = Rig.child(r, cmd, step)
            if step == 1 and done:
                complete(r)
            if step == 3:
                if how == "idle":
                    (r.tmp / "halt").write_text("operator stop")
                    return out
                ready.set()
                die() if how == "zombie" else [SLEEP(1) for _ in range(120)]
            return out
        r.child = child
        r.run(end=5)
        ready.set()
        [SLEEP(1) for _ in range(120)]
    p = ctx.Process(target=go)
    p.start()
    assert ready.wait(60)
    want = {"zombie": "Z", "suspended": "T"}.get(how)
    if how == "suspended":
        os.kill(p.pid, signal.SIGSTOP)
    for _ in range(100):
        if want is None or Path(f"/proc/{p.pid}/stat").read_text().rpartition(")")[2].split()[0] == want:
            break
        SLEEP(0.05)
    else:
        raise RuntimeError(f"harness: the other process never reached state {want}")
    return p


def run_still_lasts(r):
    """[B109 round A] The run above ended in this process, so its lock is free. Without the lock file a start
    cannot see that, and goes by the process alone, as it does for a run that still lasts."""
    for lock in r.tmp.glob("logs/watcher_runs/*.lock"):
        lock.unlink()


def end(p):
    p.kill()
    p.join()


def lines(r):
    """The decision log's actions; a line cut short is 'CUT'."""
    out = []
    for x in (r.tmp / "watcher_decisions.jsonl").read_text().splitlines():
        try:
            out.append(json.loads(x)["action"])
        except ValueError:
            out.append("CUT")
    return out


def g_note_after_a_cut_line(W, tmp, mp):
    """A full disk cut the log's last line short. The note starts a new line, so a kill in that run
    still leaves a window that the next start takes up."""
    r = Rig(W, tmp, mp, own=[0, 60], policy=on(), pins=None)
    (tmp / "watcher_decisions.jsonl").write_text('{"step": 6, "action": "proc')
    killed_in(r, 1, 3, done=True)
    assert lines(r) == ["CUT", "window_started"]
    r.agent = W.WatcherAgent(r.agent.config)
    r.run()
    assert len(r.chain()) == 1 and r.steps == [1, 2, 3] and not r.halted, r.steps
    assert "" not in (tmp / "watcher_decisions.jsonl").read_text().splitlines(), "an empty line"


def g_start_beside_a_live_watcher(W, tmp, mp):
    """The WATCHER that has the window still exists: the second start runs no step, writes no halt file
    and no note, and sends one text. Once that process is gone the window is judged."""
    real_rule(W, mp)
    for how in ("hung", "suspended", "idle"):
        for done in (True, False):
            d = tmp / f"{how}{done}"
            d.mkdir()
            r = Rig(W, d, mp, own=[60, 60], policy=on(), pins=None)
            p = left_in_step3(r, how, done)
            if how == "idle":       # [B109 round A] one that has its lock file lets the window go
                run_still_lasts(r)
            try:
                resync(r, [60])
                notes = lines(r).count("window_started")
                for last in (1, 2, 3, 4, 5):
                    r.texts.clear()
                    r.restart().run(end=last)
                    assert r.steps == [] and not r.halted and not r.chain(), (how, done, last, r.steps)
                assert len(r.texts) == 1 and "START REFUSED" in r.texts[0] and str(p.pid) in r.texts[0], r.texts
                assert lines(r)[-1] == "start_refused" and lines(r).count("window_started") == notes
                with mp.context() as m:       # the log cannot be written either: still the text, still no halt
                    def full(self, x):
                        raise OSError(28, "No space left on device")
                    m.setattr(W.WatcherAgent, "_log_decision", full)
                    r.restart().run(end=5)
                assert r.steps == [] and not r.halted and len(r.texts) == 2
            finally:
                end(p)
            r.restart().run(end=5)
            assert r.steps == [] and r.halted and "before it judged" in r.log[-1]["reasoning"], (how, done)


def g_zombie_is_dead(W, tmp, mp):
    """A killed WATCHER whose parent has not collected it yet is not running: its window is judged."""
    real_rule(W, mp)
    r = Rig(W, tmp, mp, own=[60, 60], policy=on(), pins=None)
    p = left_in_step3(r, "zombie")
    run_still_lasts(r)      # [B109 round A] by the process state alone
    try:
        resync(r, [60])
        r.restart().run(end=5)
        assert r.halted and "before it judged" in r.log[-1]["reasoning"], lines(r)
    finally:
        end(p)


def g_pid_of_another_program(W, tmp, mp):
    """The dead WATCHER's pid now belongs to another live program: the start time says so."""
    real_rule(W, mp)
    r = Rig(W, tmp, mp, own=[60, 60], policy=on(), pins=None)
    killed_in(r, 3, 5, done=True)
    r.restart()
    live = subprocess.Popen(["sleep", "300"])
    try:
        r.agent._step1_search_id, r.agent._lb_writer = r.first.search_id, f"{live.pid}:1"
        r.agent._log_window("window_started", 1, None, {
            "why": "x", "end_step": 5, "before_generation_id": None, "watcher": f"{live.pid}:1"})
        r.run(end=5)
        assert r.halted and "before it judged" in r.log[-1]["reasoning"], lines(r)
    finally:
        live.kill()
        live.wait()


def g_note_settled_only_by_its_writer(W, tmp, mp):
    """A is in Step 5. B started in the same moment (forced here: it does not see A's note), and is killed
    after a Step 1 with 0 own survivors. A then passes. B's window is still taken up."""
    import multiprocessing
    r = Rig(W, tmp, mp, own=[60, 0, 60], policy=on(), pins=None, step5=[0, 0])
    ctx = multiprocessing.get_context("fork")
    in5, go_on = ctx.Event(), ctx.Event()

    def a():
        def child(cmd, step):
            if step == 5:
                in5.set()
                go_on.wait(60)
            return Rig.child(r, cmd, step)
        r.child = child
        r.run(end=5)
        os._exit(0)
    pa = ctx.Process(target=a)
    pa.start()
    assert in5.wait(60)
    resync(r, [0])

    def b():
        W.unfinished_loopback = lambda *x: None

        def child(cmd, step):
            Rig.child(r, cmd, step)
            complete(r)
            die()
        r.child = child
        r.restart().run(end=5)
    in_process(b, -9)
    go_on.set()
    pa.join(60)
    assert pa.exitcode == 0
    assert lines(r)[-3:] == ["window_started", "loopback_run_passed", "proceed"], lines(r)
    resync(r, [60])
    r.restart().run(end=5)
    assert len(r.chain()) == 1 and r.loops()[0].get("own_survivors") == 0 and not r.halted


def g_continued_by_hand(W, tmp, mp):
    """WATCHER was killed in Step 3. A person continues at that step, each piece in its own process. The
    run takes the window over, its own steps settle it, and the next start does not halt."""
    for pieces in ([(3, 5)], [(3, 4), (5, 5)]):
        d = tmp / str(len(pieces))
        d.mkdir()
        r = Rig(W, d, mp, own=[60, 60], policy=on(), pins=None, step5=[0, 0])
        killed_in(r, 3, 5, when="before")
        for a, b in pieces:
            in_process(lambda: r.restart().run(start=a, end=b))
        taken = [x for x in r.log if x["action"] == "window_started"][1:]
        assert len(taken) == len(pieces)
        assert all(x["window"]["taken_over_from"] != x["watcher"] for x in taken)
        assert all(x["window"]["end_step"] == 5 and x["window"]["before_generation_id"] is None for x in taken)
        resync(r, [60])
        r.restart().run(end=5)
        assert r.steps == [1, 2, 3, 4, 5] and not r.halted, (pieces, r.steps)
    # a run that starts past every step that judges the window does not take it over
    d = tmp / "step6"
    d.mkdir()
    r = Rig(W, d, mp, own=[60, 60], policy=on(), pins=None)
    killed_in(r, 3, 5, when="before")
    r.child = lambda cmd, step: subprocess.CompletedProcess(cmd, 1, stdout="", stderr="x")
    r.restart().run(start=6, end=6)
    assert r.halted and lines(r).count("window_started") == 1
    resync(r, [60])
    r.restart().run(end=5)
    assert r.halted and "before it judged" in r.log[-1]["reasoning"]


def g_hand_run_does_not_need_the_take_over(W, tmp, mp):
    """The window is not taken over if its WATCHER still lives, or if the search lookup fails: the hand
    run goes on as before, and the window stays for the next start from Step 1."""
    real_rule(W, mp)
    from database_system import DistributedPRNGDatabase as DB
    d = tmp / "live"
    d.mkdir()
    r = Rig(W, d, mp, own=[60, 60], policy=on(), pins=None, step5=[0])
    p = left_in_step3(r, "hung")
    try:
        resync(r, [60])
        r.restart().run(start=3, end=5)
        assert r.steps == [3, 4, 5] and lines(r).count("window_started") == 1
        r.restart().run(end=5)
        assert r.steps == [3, 4, 5] and "START REFUSED" in r.texts[-1] and not r.halted
    finally:
        end(p)
    d = tmp / "lookup"
    d.mkdir()
    r = Rig(W, d, mp, own=[60, 60], policy=on(), pins=None, step5=[0])
    killed_in(r, 3, 5, when="before")

    def locked(self, *a, **k):
        raise RuntimeError("database is locked")
    with mp.context() as m:
        m.setattr(DB, "select_step1_search", locked)
        r.restart().run(start=3, end=5)
    assert r.steps == [3, 4, 5] and not r.halted
    r.restart().run(end=5)
    assert r.halted and "before it judged" in r.log[-1]["reasoning"]


def g_killed_before_the_halt_file(W, tmp, mp):
    """Killed after the escalate line (or a retry line) and before the halt file: nobody was told. The
    next start deals with the window, though the search is complete."""
    for name, kw in (("limit", dict(own=[0], policy=on(max_loopbacks=1))),
                     ("crash2", dict(own=[60], policy=on())), ("retry", dict(own=[60], policy=on()))):
        d = tmp / name
        d.mkdir()
        r = Rig(W, d, mp, pins=None, **kw)
        if name == "limit":                         # the one loop-back is spent first
            r.own = [0, 0]
            r.run(end=1)
            assert r.halted and len(r.chain()) == 1
            r.restart()
            r.own, r.argv, r.texts[:] = [0], [], []

        def go():
            def child(cmd, step):
                if step == 2:
                    return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="x")
                out = Rig.child(r, cmd, step)
                s = r.ledger.get_search((r.chain() or [r.first.search_id])[0])
                r.ledger._append_event(s.search_id, ledger_mod.selector_key(
                    s.prng_base, s.required_modes), "completed", "test", deterministic=True)
                return out
            r.child = child
            object.__setattr__(r.agent.kill_switch, "create_halt_file", lambda *a: die())
            if name == "retry":
                real = r.agent.evaluate_results

                def evaluate(step, results, n=1):
                    decision, context = real(step, results, n)
                    return W.AgentDecision(success_condition_met=False, confidence=0.5, reasoning="stub",
                                           recommended_action="retry", parse_method="stub"), context
                r.agent.evaluate_results = evaluate
                r.agent._handle_retry = lambda *a: die()
            r.run(end=5)
        in_process(go, -9)
        assert lines(r)[-1] == ("retry" if name == "retry" else "escalate") and not r.halted
        resync(r, [])
        chain = len(r.chain())
        r.restart().run(end=5)
        assert r.halted and any("CRITICAL" in t for t in r.texts) and len(r.chain()) == chain, (name, lines(r))
        n = len(r.texts)
        r.restart().run(end=5)                      # told once: no second halt, but the start says why it ends
        assert not r.halted and len(r.texts) == n + 1 and r.steps == [], (name, r.steps)
        assert "SEARCH USED UP" in r.texts[-1] and "used up its seed range" in r.texts[-1]


def g_dead_watchers_window_halts_once(W, tmp, mp):
    """No loop-back is left and WATCHER was killed before it judged a failing window. The next start
    halts for it, once: it took the note over, so its own halt settles it."""
    r = Rig(W, tmp, mp, own=[0, 0], policy=on(max_loopbacks=1), pins=None).run(end=1)
    assert r.halted and len(r.chain()) == 1
    r.restart()
    r.own = [0]

    def go():
        r.child = lambda cmd, step: (Rig.child(r, cmd, step), die())
        r.run(end=5)
    in_process(go, -9)
    resync(r, [60])
    n = len(r.argv)
    r.restart().run(end=3)
    assert r.halted and "1 of 1 loop-backs used" in r.log[-1]["reasoning"] and len(r.argv) == n
    r.restart().run(end=3)
    assert not r.halted and r.steps[n:] == [1, 2, 3], r.steps


def g_halt_that_keeps_the_window(W, tmp, mp):
    """A halt for low disk or for a failed lookup says nothing about the window: also when this same
    process wrote the note (or took it over), the next start still takes the window up."""
    from database_system import DistributedPRNGDatabase as DB
    d = tmp / "low_disk"
    d.mkdir()
    r = Rig(W, d, mp, own=[0, 60], policy=on(), pins=None)
    killed_in(r, 1, 3, done=True)
    low, real = [], W.p05_freeze_dataset

    def freeze(run_label="x"):
        low.append(1)
        return real(run_label)
    with mp.context() as m:
        m.setattr(W, "p05_freeze_dataset", freeze)
        m.setattr(W, "check_safety", lambda: not low and not (d / "halt").exists())
        r.restart().run()
    assert r.halted and lines(r)[-1] == "halt_written" and not r.chain(), lines(r)
    r.restart().run()
    assert len(r.chain()) == 1 and not r.halted and r.steps == [1, 2, 3]
    d = tmp / "lookup"
    d.mkdir()
    r = Rig(W, d, mp, own=[60, 60], policy=on(), pins=None)
    stop_in_step(r, 2, "halt_file")
    r.run()
    complete(r)
    resync(r, [60])

    def locked(self, *a, **k):
        raise RuntimeError("database is locked")
    with mp.context() as m:
        m.setattr(DB, "select_step1_search", locked)
        r.restart().run()
    assert r.halted and lines(r)[-1] == "halt_written"
    r.restart().run()
    assert r.halted and "before it judged" in r.log[-1]["reasoning"], lines(r)
    r.restart().run()
    assert not r.halted, "told once, not again"


def g_recorded_pass_settles(W, tmp, mp):
    """Killed between the pass record and the proceed line: the window passed, the next start does not
    halt for it. An edited pass record does not count."""
    for edit in (False, True):
        d = tmp / str(edit)
        d.mkdir()
        r = Rig(W, d, mp, own=[60, 60], policy=on(), pins=None, step5=[0, 0])

        def go():
            log = r.agent._log_decision
            r.agent._log_decision = lambda x: (log(x), x["action"] == "loopback_run_passed" and die())
            r.run(end=5)
        in_process(go, -9)
        assert lines(r)[-1] == "loopback_run_passed"
        path = d / "watcher_decisions.jsonl"
        if edit:
            text = path.read_text()
            assert text.count('"loopbacks_used": 0') == 1
            path.write_text(text.replace('"loopbacks_used": 0', '"loopbacks_used": 1'))
        resync(r, [60])
        r.step5 = [0]
        r.restart().run(end=5)
        assert r.halted == edit and r.steps == ([] if edit else [1, 2, 3, 4, 5]), (edit, r.steps)


def g_unwritable_files_are_told(W, tmp, mp):
    """The decision log or the history cannot be written (a full disk): a halt file and the CRITICAL text,
    then the same error as before. A person's halt file keeps its text. If the halt file cannot be
    written either, the text goes out and says so. Off: the error alone, as on main."""
    def full(*a, **k):
        raise OSError(28, "No space left on device")
    for name in ("log", "history", "halt_too", "persons_halt", "off"):
        d = tmp / name
        d.mkdir()
        r = Rig(W, d, mp, own=[60 if name == "history" else 0, 60], pins=None,
                policy=on(mode="off" if name == "off" else "on"))
        with mp.context() as m:
            m.setattr(W.WatcherAgent, "_log_decision" if name != "history" else "_save_history", full)
            if name == "halt_too":
                object.__setattr__(r.agent.kill_switch, "create_halt_file", full)
            if name == "persons_halt":
                stop_in_step(r, 1, "halt_file")
                m.setattr(W.WatcherAgent, "_log_window", lambda *a: None)
            with pytest.raises(OSError):
                r.run()
        crit = [t for t in r.texts if "CRITICAL" in t]
        if name == "off":
            assert not r.halted and not r.texts
            continue
        assert len(crit) == 1 and "No space left" in crit[0], (name, r.texts)
        assert r.halted == (name != "halt_too") and ("NO halt file" in crit[0]) == (name == "halt_too")
        if name == "persons_halt":
            assert (d / "halt").read_text() == "operator stop"
            continue
        r.child = types.MethodType(Rig.child, r)
        r.restart().run()
        if name == "history":           # Step 1 had run: its window is judged, not lost
            assert r.steps == [1] and r.halted and "before it judged" in r.log[-1]["reasoning"]
            continue
        assert len(r.chain()) == 1 and not r.halted, (name, lines(r))


# ----------------------------------------------------------------------------- fix round 5 (s216a)
def sub(tmp, name):
    d = tmp / name
    d.mkdir()
    return d


def earlier_files(r):
    """Files of Steps 2 to 4 of an earlier run, for a start at Step 5."""
    r.seeds = list(range(200))
    for step in (2, 3, 4):
        Rig.child(r, [], step)
    r.argv.clear()


def switch(tmp, mode):
    (tmp / "watcher_policies.json").write_text(json.dumps({"step1_loopback": on(mode=mode)}))


def crash(cmd, step):
    return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="x")


def g_hand_run_leaves_a_short_window_open(W, tmp, mp):
    """Too few own survivors at Step 1, WATCHER killed before it judged that. A run that starts later and
    passes, or halts for its own reason, does not settle the window: the next start loops back."""
    for start, done, how in ((2, True, "pass"), (3, False, "pass"), (5, True, "pass"), (3, True, "halt")):
        r = Rig(W, sub(tmp, f"{start}{done}{how}"), mp, own=[0, 60], policy=on(), pins=None, step5=[0, 0])
        earlier_files(r)
        killed_in(r, 1, 5, done=done)
        r.restart()
        r.child = crash if how == "halt" else r.child
        r.run(start=start, end=5)
        assert r.halted == (how == "halt") and not r.chain(), (start, how)
        r.child = types.MethodType(Rig.child, r)
        r.restart().run(end=5)
        assert len(r.chain()) == 1 and r.loops()[0].get("own_survivors") == 0 and not r.halted, (start, done, how)


def g_hand_run_counts_step3(W, tmp, mp):
    """Enough own survivors at Step 1, too few of them scored by the Step 3 that the hand run ran: the run
    that began the window would have gone back to Step 1, so the next start does. Also if the hand run
    stopped after Step 3 and another one went on from Step 4."""
    for pieces in ([(3, 5)], [(2, 3), (4, 5)], [(3, 3)]):
        r = Rig(W, sub(tmp, str(pieces[0]) + str(len(pieces))), mp, own=[60, 60], policy=on(), pins=None,
                step5=[0, 0], drop_scored=20)
        killed_in(r, 2, 5, done=True)
        for a, b in pieces:
            r.restart().run(start=a, end=b)
            assert not r.halted
        r.drop_scored = 0
        r.restart().run(end=5)
        assert len(r.chain()) == 1 and not r.halted, (pieces, lines(r))
        assert (r.loops()[0]["step"], r.loops()[0]["own_survivors"]) == (1, 40)
    r = Rig(W, sub(tmp, "window_ends_at_3"), mp, own=[60, 60], policy=on(), pins=None, drop_scored=20)
    killed_in(r, 2, 3, done=True)               # here the proceed of Step 3 would settle the window
    r.restart().run(start=3, end=3)
    r.drop_scored = 0
    r.restart().run()
    assert len(r.chain()) == 1 and not r.halted, lines(r)


def g_uncountable_window_not_settled_by_hand(W, tmp, mp):
    """The hand run cannot count the window's own survivors: it goes on and passes, and the next start
    halts with a text."""
    r = Rig(W, tmp, mp, own=[60, 60], policy=on(), pins=None, step5=[0, 0])
    killed_in(r, 2, 5, done=True)
    r.publish(60, 7000)                 # the current generation is not this window's any more
    r.restart().run(start=3, end=5)
    assert r.steps == [3, 4, 5] and not r.halted
    r.restart().run(end=5)
    assert r.halted and "could not be counted" in r.log[-1]["reasoning"], lines(r)


def g_hand_run_on_older_survivors(W, tmp, mp):
    """WATCHER was killed while Step 1 still ran. A hand run passes on the older generation; only then that
    Step 1 publishes, with 0 own survivors. The window is not lost. While the hand run lives, a start
    from Step 1 is refused: it would change the files under it."""
    real_rule(W, mp)
    import multiprocessing
    r = Rig(W, tmp, mp, own=[0, 60], policy=on(), pins=None, step5=[0, 0])
    r.publish(60, 100)
    killed_in(r, 1, 5, when="before")
    ctx = multiprocessing.get_context("fork")
    inside, go_on = ctx.Event(), ctx.Event()

    def hand():
        def child(cmd, step):
            if step == 5:
                inside.set()
                go_on.wait(60)
            return Rig.child(r, cmd, step)
        r.child = child
        r.restart().run(start=2, end=5)
        os._exit(0)
    p = ctx.Process(target=hand)
    p.start()
    assert inside.wait(60)
    r.restart().run(end=5)
    assert r.steps == [] and "START REFUSED" in r.texts[-1]
    go_on.set()
    p.join(60)
    assert p.exitcode == 0 and not r.halted
    r.restart()
    r.child = crash                     # another hand run halts for its own reason: not settled either
    r.run(start=2, end=5)
    assert r.halted
    r.publish(0, RANGE[0])
    complete(r)
    resync(r, [60])
    r.restart().run(end=5)
    assert len(r.chain()) == 1 and r.loops()[0].get("own_survivors") == 0 and not r.halted, lines(r)


def g_halt_of_another_run(W, tmp, mp):
    """One process runs twice, as a daemon does. Run 1 is stopped in Step 3 of a window. Run 2 starts at
    Step 6 and halts for its own reason, or proceeds in a run that has no window: not settled."""
    for how in ("halt", "result_file"):
        r = Rig(W, sub(tmp, how), mp, own=[60, 60], policy=on(), pins=None)
        stop_in_step(r, 3, "halt_file")
        r.run(end=5)
        complete(r)
        (r.tmp / "halt").unlink()
        if how == "halt":
            r.child = crash
            r.run(start=6, end=6)
            assert r.halted
        else:                       # a daemon logs the files it finds between two runs, too
            context = r.agent.evaluate_results(5, {"success": True})[1]
            r.agent.execute_decision(W.AgentDecision(
                success_condition_met=True, confidence=1.0, reasoning="stub", recommended_action="proceed",
                parse_method="stub"), context)
            assert lines(r)[-1] == "proceed" and r.log[-1]["watcher"] == r.agent._lb_writer
        resync(r, [60])
        r.restart().run(end=5)
        assert r.halted and "before it judged" in r.log[-1]["reasoning"], (how, lines(r))


OTHER = {**PARAMS, "test_both_modes": False}


def second_search(r):
    """An open search for other modes: the same process can have a window of each."""
    final = r.W._step1_cli_final_params(r.agent, OTHER, None)
    return r.ledger.open_search(
        configuration=r.W.step1_presented_configuration(final, None), range_start=RANGE[0],
        range_end_exclusive=RANGE[1], opened_reason="operator", opened_by_ref="t", repository_commit="t",
        dataset={"dataset_version_id": "v1", "dataset_sha256": "d" * 64, "input_manifest_sha256": "m" * 64,
                 "dataset_lineage_id": "lin"})[0]


def g_two_searches_in_one_process(W, tmp, mp):
    """Run 1 is stopped in Step 3 of a window of search A. Run 2 of the same process has search B, and
    passes, or is killed right after its pass record, or halts. A's window stays open."""
    for how in ("pass", "pass_record_only", "halt"):
        r = Rig(W, sub(tmp, how), mp, own=[60, 60], policy=on(), pins=None, step5=[0 if how != "halt" else 1])
        assert second_search(r).search_id != r.first.search_id

        def both():
            stop_in_step(r, 3, "halt_file")
            r.run(end=5)
            complete(r)
            (r.tmp / "halt").unlink()
            r.child = types.MethodType(Rig.child, r)
            log = r.agent._log_decision
            if how == "pass_record_only":
                r.agent._log_decision = lambda x: (log(x), x["action"] == "loopback_run_passed" and die())
            r.agent.run_pipeline(1, 5, dict(OTHER))
        in_process(both, -9 if how == "pass_record_only" else 0)
        assert lines(r)[-1] == {"pass": "proceed", "halt": "halt_written"}.get(how, "loopback_run_passed")
        resync(r, [60])
        open_ = W.unfinished_loopback("watcher_decisions.jsonl", r.first.search_id)
        assert open_ and open_["end_step"] == 5, how
        r.restart().run(end=5)
        assert r.halted and r.steps == [], how


def g_second_start_during_a_loop_back(W, tmp, mp):
    """A has noted a failed window and is opening the new search when B starts from Step 1, whether A found
    the failure itself or took it up from a dead WATCHER. B is refused and writes no halt file."""
    real_rule(W, mp)
    import multiprocessing
    ctx = multiprocessing.get_context("fork")
    for taken_up in (False, True):
        r = Rig(W, sub(tmp, str(taken_up)), mp, own=[0, 60], policy=on(), pins=None, step5=[0])
        if taken_up:
            def first():
                real = r.agent._log_decision
                r.agent._log_decision = lambda x: (real(x), x["action"] == "window_failed" and die())
                r.run(end=5)
            in_process(first, -9)
            resync(r, [60])
        inside, go_on = ctx.Event(), ctx.Event()
        real = W.p05_freeze_dataset

        def a():
            def freeze(run_label="x"):
                if run_label == "watcher_loopback":
                    inside.set()
                    go_on.wait(60)
                return real(run_label)
            W.p05_freeze_dataset = freeze
            r.restart().run(end=5)
            Path("a").write_text(json.dumps(r.steps))
            os._exit(0)
        p = ctx.Process(target=a)
        p.start()
        assert inside.wait(60)
        resync(r, [60])
        r.restart().run(end=5)
        assert r.steps == [] and not r.halted and "START REFUSED" in r.texts[-1], (taken_up, r.steps)
        go_on.set()
        p.join(60)
        assert p.exitcode == 0 and len(r.chain()) == 1 and not r.halted
        assert json.loads(Path("a").read_text())[-5:] == [1, 2, 3, 4, 5]


def g_stopped_loop_back_does_not_refuse(W, tmp, mp):
    """A process that lives on after a person stopped it at a failed window is not dealing with it any
    more: the next start loops back and is not refused."""
    real_rule(W, mp)
    import multiprocessing
    ctx = multiprocessing.get_context("fork")
    r = Rig(W, tmp, mp, own=[0, 60], policy=on(), pins=None, step5=[0])
    ready = ctx.Event()

    def go():
        stop_in_step(r, 1, "halt_file")
        r.run(end=5)
        ready.set()
        [SLEEP(1) for _ in range(120)]
    p = ctx.Process(target=go)
    p.start()
    try:
        assert ready.wait(60) and lines(r)[-1] == "loopback_skipped_stop"
        for lock in tmp.glob("logs/watcher_runs/*.lock"):   # [B109 round A] by the log line alone
            lock.unlink()
        resync(r, [60])
        r.restart().run(end=5)
        assert len(r.chain()) == 1 and r.steps == [1, 2, 3, 4, 5], (r.steps, r.texts)
    finally:
        end(p)


def g_refused_start_is_not_a_run(W, tmp, mp):
    """No step ran, so the approved request is not archived: it stays pending, is told once and waits for
    --approve. The command line says NOT RUN and ends with exit code 3."""
    real_rule(W, mp)
    r = Rig(W, tmp, mp, own=[60, 60], policy=on(), pins=None, step5=[0])
    p = left_in_step3(r, "hung")
    request = tmp / "pending_approval.json"
    try:
        resync(r, [60])
        (tmp / "watcher_policies.json").write_text(json.dumps(
            {"step1_loopback": on(), "test_mode": True, "auto_approve_in_test_mode": True}))
        request.write_text(json.dumps({"status": "pending", "request_id": "r1", "steps_to_run": [1, 2, 3]}))
        r.restart()
        r.agent.config.pending_approval_file = str(request)
        for _ in range(3):
            r.agent._poll_pending_approval()
        assert r.steps == [] and request.exists(), "the request was used up though no step ran"
        assert json.loads(request.read_text())["status"] == "pending"
        assert len([t for t in r.texts if "START REFUSED" in t]) == 2 and "r1 is NOT done" in r.texts[-1]
        assert not list(tmp.glob("watcher_requests/archive/*"))
        mp.setattr(W, "WatcherAgent", lambda config: r.agent)
        for argv in (["--approve"], ["--run-pipeline"]):
            with mp.context() as m:
                m.setattr(sys, "argv", ["watcher_agent.py", *argv])
                r.agent.config.pending_approval_file = str(request)
                with pytest.raises(SystemExit) as e:
                    W.main()
            assert e.value.code == 3 and r.steps == [] and request.exists(), argv
        assert json.loads(request.read_text())["status"] == "pending"
    finally:
        end(p)


def g_take_over_names_its_note(W, tmp, mp):
    """A hand run read a dead WATCHER's note. Before it writes its own, another start notes a new window and
    is killed in it. The hand run's note is about the old one, so its pass does not settle the new one."""
    real_rule(W, mp)
    r = Rig(W, tmp, mp, own=[60, 0, 60], policy=on(), pins=None, step5=[0, 0])
    killed_in(r, 1, 5, when="before")
    r.restart()
    stale = W.unfinished_loopback("watcher_decisions.jsonl", r.first.search_id)

    def second():
        r.own = [0]
        r.child = lambda cmd, step: (Rig.child(r, cmd, step), complete(r), die())
        r.restart().run(end=5)
    in_process(second, -9)
    r.agent._lb_writer, r.agent._step1_search_id = W._loopback_process(os.getpid()), r.first.search_id
    r.agent._loopback_take_over(stale)
    r.agent._log_decision({"step": 5, "action": "proceed"})
    assert lines(r) == ["window_started"] * 3 + ["proceed"]
    resync(r, [60])
    r.restart().run(end=5)
    assert len(r.chain()) == 1 and not r.halted, lines(r)


def g_system_error_is_named(W, tmp, mp):
    """An error that has nothing to do with WATCHER's files is told as what it is."""
    for err, files in ((BrokenPipeError(32, "Broken pipe"), False), (OSError(28, "No space left"), True)):
        r = Rig(W, sub(tmp, str(files)), mp, own=[60], policy=on(), pins=None)

        def fail(*a, err=err, **k):
            raise err
        with mp.context() as m:
            m.setattr(W.WatcherAgent, "execute_decision", fail)
            with pytest.raises(OSError):
                r.run()
        assert r.halted and type(err).__name__ in r.texts[-1]
        assert ("cannot write its files" in r.texts[-1]) == files == ("full disk" in r.texts[-1]), r.texts[-1]


def g_block_lifted_by_hand(W, tmp, mp):
    """A hung WATCHER blocks every start from Step 1, and the text says how a person lifts that. A run
    without the person's word does not lift it. With it the run has the window, the block is gone while
    that process still lives, and nothing the old process writes later settles the window."""
    real_rule(W, mp)
    for start in (1, 3):
        r = Rig(W, sub(tmp, str(start)), mp, own=[60, 60], policy=on(), pins=None, step5=[0, 0])
        p = left_in_step3(r, "hung", done=False)
        try:
            resync(r, [60])
            r.step5 = [0, 0, 0]
            r.restart().run(start=3, end=5)             # no word of a person: as before
            r.restart().run(end=5)
            name = W._loopback_process(p.pid)           # item 7: the text gives the whole command
            assert r.steps == [3, 4, 5] and f"--run-pipeline --take-over-window {name} (the" in r.texts[-1]
            assert f"process {p.pid}" in r.texts[-1]
            r.argv.clear()
            r.restart().agent.run_pipeline(start, 5, dict(PARAMS), _operator_take_over=name)
            assert r.steps == ([] if start == 1 else [3, 4, 5]) and r.halted == (start == 1)
            r.argv.clear()
            r.restart().run(end=5)
            assert r.steps == [1, 2, 3, 4, 5] and not r.halted, (start, r.steps, r.texts[-1])
        finally:
            end(p)
    r = Rig(W, sub(tmp, "old_owner"), mp, own=[60, 60], policy=on(), pins=None, step5=[0])
    p = left_in_step3(r, "hung")
    old = W._loopback_process(p.pid)
    try:
        resync(r, [60])

        def hand():
            r.child = lambda cmd, step: die()
            r.restart().agent.run_pipeline(3, 5, dict(PARAMS), _operator_take_over=old)
        in_process(hand, -9)
        for late in ({"step": 5, "action": "proceed"}, {"step": 3, "action": "halt_written", "window_kept": False}):
            r.agent._log_decision({**late, "watcher": old, "search_id": r.first.search_id})
        r.restart().run(end=5)
        assert r.steps == [] and r.halted and "before it judged" in r.log[-1]["reasoning"], lines(r)
    finally:
        end(p)


def g_failed_window_lifted_by_hand(W, tmp, mp):
    """A process hangs while it deals with a failed window. Starts are refused; a person's start from
    Step 1 takes the window and loops back, a person's hand run lifts the block for the next start."""
    real_rule(W, mp)
    import multiprocessing
    ctx = multiprocessing.get_context("fork")
    for start in (1, 3):
        r = Rig(W, sub(tmp, str(start)), mp, own=[0, 60], policy=on(), pins=None, step5=[0, 0])
        earlier_files(r)
        ready = ctx.Event()

        def go():
            def freeze(*a):
                ready.set()
                [SLEEP(1) for _ in range(120)]
            W.open_loopback_search = freeze
            r.run(end=5)
        p = ctx.Process(target=go)
        p.start()
        try:
            assert ready.wait(60)
            resync(r, [60])
            r.restart().run(end=5)
            assert r.steps == [] and "START REFUSED" in r.texts[-1]
            name = W._loopback_process(p.pid)
            assert f"--take-over-window {name} " in r.texts[-1]
            r.restart().agent.run_pipeline(start, 5, dict(PARAMS), _operator_take_over=name)
            if start == 3:
                assert r.steps == [3, 4, 5] and not r.chain()
                r.restart().run(end=5)
            assert len(r.chain()) == 1 and r.steps[-5:] == [1, 2, 3, 4, 5] and not r.halted, (start, r.steps)
        finally:
            end(p)


def g_take_over_comes_from_the_command_line(W, tmp, mp):
    """Only --take-over-window passes the person's word on. The approval route never does."""
    calls = []

    class Agent:
        def __init__(self, config):
            self.config = config
            config.pending_approval_file = str(tmp / "p.json")

        def run_pipeline(self, *a, **k):
            calls.append(k)
            return {"success": True}

        def _archive_pending_approval(self, *a, **k):
            pass
    mp.setattr(W, "WatcherAgent", Agent)
    (tmp / "p.json").write_text(json.dumps({"status": "pending", "steps_to_run": [1, 2]}))
    word = ["--take-over-window", "12:34"]
    for argv in (["--run-pipeline"], ["--run-pipeline", *word], ["--run-pipeline", word[0]], ["--approve", *word]):
        with mp.context() as m:
            m.setattr(sys, "argv", ["watcher_agent.py", *argv])
            W.main()
    assert [k.get("_operator_take_over") for k in calls] == [None, "12:34", "", None]


def g_unwritable_files_in_a_late_run(W, tmp, mp):
    """A full disk in a run that starts after Step 1: the halt file and the CRITICAL text as well."""
    r = Rig(W, tmp, mp, own=[], policy=on(), pins=None, step5=[0])
    r.seeds = list(range(200))

    def full(*a, **k):
        raise OSError(28, "No space left on device")
    mp.setattr(W.WatcherAgent, "_log_decision", full)
    with pytest.raises(OSError):
        r.run(start=2, end=5)
    assert r.halted and "CRITICAL" in r.texts[-1] and "No space left" in r.texts[-1]


def g_switch_works_in_a_daemon(W, tmp, mp):
    """A real run_daemon in its own process: its run from Step 1 fails for too few own survivors and gets
    its new search like any other run."""
    import multiprocessing
    r = Rig(W, tmp, mp, own=[0, 60], policy=on(), pins=None, step5=[0])
    (tmp / "watcher_policies.json").write_text(json.dumps(
        {"step1_loopback": on(), "test_mode": True, "auto_approve_in_test_mode": True}))
    r.ledger.close_search(r.first.search_id, "x")       # the approval route gives no params
    final = W._step1_cli_final_params(r.agent, None, None)
    r.ledger.open_search(
        configuration=W.step1_presented_configuration(final, None), range_start=RANGE[0],
        range_end_exclusive=RANGE[1], opened_reason="operator", opened_by_ref="t", repository_commit="t",
        dataset={"dataset_version_id": "v1", "dataset_sha256": "d" * 64, "input_manifest_sha256": "m" * 64,
                 "dataset_lineage_id": "lin"})
    (tmp / "pending_approval.json").write_text(json.dumps(
        {"status": "pending", "request_id": "r1", "steps_to_run": [1, 2, 3, 4, 5]}))

    def go():
        W.time.sleep = lambda s: SLEEP(0.02)
        c = r.agent.config
        c.pid_file, c.daemon_state_file, c.pending_approval_file, c.results_dir, c.poll_interval_seconds = (
            str(tmp / "d.pid"), str(tmp / "ds.json"), str(tmp / "pending_approval.json"), str(tmp / "none"), 1)
        r.agent._scan_watcher_requests = lambda: 0
        archive = r.agent._archive_pending_approval

        def archived(*a, **k):
            archive(*a, **k)
            Path("state").write_text(json.dumps([r.agent._daemon_state, r.steps]))
            r.agent.running = False
        r.agent._archive_pending_approval = archived
        r.agent.run_daemon()
    in_process(go)
    state, steps = json.loads(Path("state").read_text())
    assert state and steps == [1, 1, 2, 3, 4, 5] and len(r.chain()) == 1 and not r.halted, (state, steps)


def g_own_note_is_not_written_twice(W, tmp, mp):
    """A process that goes on with a window it has already writes no second note. Its own run from Step 1,
    halting for that window, writes none either."""
    r = Rig(W, tmp, mp, own=[60, 60], policy=on(), pins=None, step5=[0])
    stop_in_step(r, 3, "halt_file")
    r.run(end=5)
    r.child = types.MethodType(Rig.child, r)
    r.restart().run(start=3, end=4)
    r.restart().run(end=5)
    assert r.halted and lines(r).count("window_started") == 1, lines(r)


def g_refusal_without_a_writer(W, tmp, mp):
    """A refusal that does not name its writer is no refusal: it is reported, and the window stays."""
    r = Rig(W, tmp, mp, own=[0, 60], policy=on(), pins=None)
    stop_in_step(r, 1, "halt_file")
    r.run()
    r.agent._lb_writer = None                           # lines as a program without a name writes them
    for rec in ({"action": "loopback_refused"}, {"action": "halt_written", "window_kept": False}):
        r.agent._log_decision({"step": 1, "search_id": r.first.search_id, **rec})
    errors = []
    with mp.context() as m:
        m.setattr(W.logger, "error", lambda *a, **k: errors.append(a))
        assert W.unfinished_loopback("watcher_decisions.jsonl", r.first.search_id)["trigger"]
    assert len(errors) == 1 and "is not used" in errors[0][0], errors


def g_passed_by_hand_with_the_switch_off(W, tmp, mp):
    """A window was stopped in Step 3 and finished by hand with the switch off. Those lines name no writer.
    The next start accepts them only if Steps 2 to 5 followed each other after the note and the window's
    own survivors are enough at Steps 1 and 3. It then records that and does not halt."""
    cases = {"passed": ([(3, 5)], 0, "go"), "in_pieces": ([(3, 3), (4, 5)], 0, "go"),
             "short_at_step3": ([(3, 5)], 20, "halt"),   # [B129 round B] the real Step 3 scores all: an older file
             "step5_missing": ([(3, 4)], 0, "halt"),
             "steps_skipped": ([(5, 5)], 0, "halt"), "step3_again_last": ([(3, 5), (3, 3)], 0, "halt")}
    for name, (pieces, drop, want) in cases.items():
        r = Rig(W, sub(tmp, name), mp, own=[60, 60], policy=on(), pins=None, step5=[0] * 3)
        earlier_files(r)
        stop_in_step(r, 3, "halt_file")
        r.run(end=5)
        complete(r) if want == "loop" else None
        r.child = types.MethodType(Rig.child, r)
        switch(r.tmp, "off")
        r.drop_scored = drop
        for a, b in pieces:
            r.restart().run(start=a, end=b)
            assert "watcher" not in r.log[-1] and "search_id" not in r.log[-1]
        switch(r.tmp, "on")
        r.drop_scored = 0
        r.argv.clear()
        r.restart().run(end=5)
        assert r.halted == (want == "halt") and len(r.chain()) == (want == "loop"), (name, lines(r))
        assert r.steps == ([] if want == "halt" else [1, 2, 3, 4, 5]), (name, r.steps)
        settled = [x for x in r.log if x["action"] == "window_settled"]
        assert len(settled) == (want == "go"), name
        for e in settled and settled[0]["window"]["evidence"]:
            assert len(e["sha256"]) == 64
    r = Rig(W, sub(tmp, "settled_once"), mp, own=[60, 60], policy=on(), pins=None, step5=[0] * 3)
    stop_in_step(r, 3, "halt_file")                     # the search is complete: the record must last,
    r.run(end=5)                                        # also when the generation is another one later
    complete(r)
    r.child = types.MethodType(Rig.child, r)
    switch(r.tmp, "off")
    r.restart().run(start=3, end=5)
    switch(r.tmp, "on")
    with mp.context() as m:                             # settled, and WATCHER ends before the next search opens
        m.setattr(W, "_loopback_last_window_passed", lambda *a: False, raising=False)
        r.restart().run(end=5)
    r.publish(60, 7000)
    r.own, r.step5 = [60], [0]
    r.restart().run(end=5)
    assert not r.halted and lines(r).count("window_settled") == 1, lines(r)
    assert len(r.chain()) == 1 and r.loops()[0]["trigger"] == "search_range_used_up"


def g_lines_before_the_note_do_not_count(W, tmp, mp):
    """WATCHER was killed before its Step 1 published. Steps 2 to 5 then passed by hand with the switch off,
    on older survivors. The next start runs Step 1 again and is killed at its end. Those earlier passes
    are not passes of this new window, so the start after that halts."""
    r = Rig(W, tmp, mp, own=[60, 60], policy=on(), pins=None, step5=[0, 0])
    r.publish(60, 100)
    killed_in(r, 1, 5, when="before")
    switch(tmp, "off")
    r.restart().run(start=2, end=5)
    switch(tmp, "on")
    r.argv.clear()

    def second():
        r.child = lambda cmd, step: (Rig.child(r, cmd, step), die())
        r.restart().run(end=5)
    in_process(second, -9)
    resync(r, [60])                     # [B109 round A] its own seeds are scored: only the order of the lines tells
    Path("survivors_with_scores.json").write_text(json.dumps([{"seed": int(x)} for x in r.seeds]))
    r.restart().run(end=5)
    assert r.halted and r.steps == [] and "before it judged" in r.log[-1]["reasoning"], lines(r)


def g_lookup_failure_at_a_retry(W, tmp, mp):
    """Step 1 published 0 own survivors, is run again (retry), and the search lookup fails before that. The
    halt names this window's own process and search, and still does not settle it."""
    from database_system import DistributedPRNGDatabase as DB
    r = Rig(W, tmp, mp, own=[0, 60], policy=on(), pins=None)

    def locked(self, *a, **k):
        raise RuntimeError("database is locked")
    with mp.context() as m:
        def retry(self, step, results, run_number=1, real=W.WatcherAgent.evaluate_results):
            decision, context = real(self, step, results, run_number)
            if len(r.argv) == 1 and not (results or {}).get("error"):
                m.setattr(DB, "select_step1_search", locked)
                decision = W.AgentDecision(success_condition_met=False, confidence=0.5, reasoning="stub",
                                           recommended_action="retry", parse_method="stub")
            return decision, context
        m.setattr(W.WatcherAgent, "evaluate_results", retry)
        r.run()
    assert r.halted and lines(r)[-1] == "halt_written" and r.log[-1]["search_id"] == r.first.search_id
    r.restart().run()
    assert len(r.chain()) == 1 and not r.halted, lines(r)


def g_retry_after_a_take_over(W, tmp, mp):
    """While WATCHER's Step 1 ran, a person's run in another process took the window. WATCHER wants to run
    Step 1 again (retry): the window is not its own any more, so it runs no further step."""
    real_rule(W, mp)
    r = Rig(W, tmp, mp, own=[60, 60], policy=on(), pins=None)
    real, n = W.WatcherAgent.evaluate_results, []

    def retry_once(self, step, results, run_number=1):
        decision, context = real(self, step, results, run_number)
        if not n:
            n.append(1)
            other = W.WatcherAgent(r.agent.config)
            other._lb_writer, other._step1_search_id = W._loopback_process(os.getppid()), r.first.search_id
            other._loopback_take_over(W.unfinished_loopback("watcher_decisions.jsonl", r.first.search_id))
            decision = W.AgentDecision(success_condition_met=False, confidence=0.5, reasoning="stub",
                                       recommended_action="retry", parse_method="stub")
        return decision, context
    mp.setattr(W.WatcherAgent, "evaluate_results", retry_once)
    mp.setattr(W.WatcherAgent, "_handle_retry", lambda self, step, decision, context: True)
    r.run()
    assert r.steps == [1] and not r.halted and "START REFUSED" in r.texts[-1], (r.steps, lines(r))


GATES = {k: v for k, v in list(globals().items()) if k.startswith("g_")}

# Anchors used more than once.
HASH = 'if rec["record_sha256"] != _loopback_record_sha256(rec):'
RECORDED = ('\n                    raise ValueError("record_sha256 does not match the record")'
            '\n                recorded[')
FOUND = RECORDED.replace("recorded[", 'root = rec["window"]')
NOTED = "if not window and not complete and not lb.get(\"left\"):"
LIVE = 'and window["watcher"] == _loopback_process(pid) else None'
SAFE = "if LOOPBACK_SAFETY_STOP in why:"
PASSED = ('if step == 5 and decision.recommended_action == "proceed" and not results.get("skipped"):')
STOPPED = "            if stopped:\n"
TWO_STEPS = ("ledger.close_search(failed_search_id, why)\n        rec, _ = (lambda **k: ledger.open_search("
             "**{x: y for x, y in k.items() if not x.startswith('replaces')}))(")

NOTE_IS_OURS = 'if lb["noted"] == self._step1_search_id and window["watcher"] == self._lb_writer:'
NOT_RUN = "print(f\"NOT RUN: {result['error']}"

# (gate, anchor in agents/watcher_agent.py, replacement)
MUTANTS = [
    ("g_off_unchanged", 'if mode == "off":\n            return None', 'if mode == "off":\n            mode = "on"'),
    ("g_off_unchanged", 'if mode != "on":\n            raise', 'if False:\n            raise'),
    ("g_off_unchanged", "if not optional and (type(value) is not int or value < 1):", "if False:"),
    ("g_off_unchanged", 'if out["step5_all_families_failed_exit_code"] in (1, 2):', "if False:"),
    ("g_step1_loops", 'own, evidence = side["l2_winner_count"]', 'own, evidence = side["final_row_count"]'),
    ("g_step1_loops", 'params, _pin_bundle, training_health_retries = _lb["params"], _lb["pins"], 0', 'params, training_health_retries = _lb["params"], 0'),
    ("g_step1_loops", 'self._log_decision(record)\n        logger.warning("[B109] LOOP', 'logger.warning("[B109] LOOP'),
    ("g_step1_loops", "opened_reason=LOOPBACK_OPEN_REASON,", 'opened_reason="operator",'),
    ("g_evidence_hashed", "evidence += [ref, scored_ref]", "pass"),
    ("g_evidence_hashed", 'hashlib.sha256(data).hexdigest()}', 'hashlib.sha256(data + b"x").hexdigest()}'),
    ("g_step3_counts_own_scored", "for x in seeds - scored", "for x in set()"),
    ("g_step3_counts_own_scored", "if step == 3:\n        import io", "if step == 99:\n        import io"),
    ("g_limit_then_escalate", "if used >= limit:", "if used > limit:"),
    ("g_stop_leaves_search_alone", 'if not self._pipeline_running:\n            return "stopped', 'if False:\n            return "stopped'),
    ("g_persons_stop_sends_no_alarm", "if os.path.exists(self.kill_switch.halt_file_path):\n            return", "if False:\n            return"),
    ("g_persons_stop_sends_no_alarm", SAFE, "if True:"),
    ("g_safety_stop_is_told", SAFE, "if False:"),
    ("g_safety_stop_is_told", "return None if check_safety() else LOOPBACK_SAFETY_STOP", "return None"),
    # [B129 round B] there are two looks now, before and after the wait for the database: both gone here,
    # each alone in tests/test_watcher_b109_round_b.py
    ("g_stop_before_close", "        stop = self._loopback_stop()\n        if stop:\n            raise", "        stop = None\n        if stop:\n            raise"),
    ("g_stop_keeps_operators_halt_text", "stopped, why = bool(stop),", "stopped, why = False,"),
    ("g_restart_keeps_count", "return used + recorded[sid], ref", "return used, ref"),
    ("g_killed_before_record", "used, sid = used + (not after_pass), rec.repeat_of", "return 0, ref"),
    ("g_edited_record_not_trusted", HASH + RECORDED, HASH.replace("!=", "is") + RECORDED),
    ("g_edited_window_not_used", HASH + FOUND, HASH.replace("!=", "is") + FOUND),
    ("g_second_watcher_sees_count", "used, count_file = loopbacks_used(self.config.log_file, ledger, self._step1_search_id)", "used = lb['n'] = lb.get('n', -1) + 1; count_file = None"),
    ("g_passed_run_ends_count", PASSED, "if False:"),
    ("g_full_run_is_a_pass", PASSED, "if False:"),
    ("g_partial_run_keeps_count", PASSED, PASSED.replace("step == 5", "step == 1")),
    ("g_partial_run_keeps_count", PASSED, PASSED.replace("step == 5", "step == 3")),
    ("g_skipped_step5_is_not_a_pass", PASSED, PASSED.replace(' and not results.get("skipped")', "")),
    ("g_operator_search_starts_count", "if rec is None or rec.opened_reason != LOOPBACK_OPEN_REASON:", "if rec is None:"),
    ("g_stopped_window_is_not_a_pass", 'if action == "loopback_refused":\n                refused = rec["watcher"]', 'if action == "loopback_skipped_stop" or not last_step:\n                found = None'),
    ("g_cleared_stop_is_not_silent", STOPPED, STOPPED + "                return False, decision\n"),
    ("g_stop_then_next_start_loops", "results = _lb_resumed or self", "results = self"),
    ("g_uncountable_window_under_a_stop", 'self._log_window("window_failed", step, context, {"why": why})', "pass"),
    ("g_stop_then_next_start_loops", 'self._log_window("window_failed", step, context, trigger)', "pass"),
    ("g_killed_anywhere_next_start_continues", "rec, _ = ledger.open_search(", TWO_STEPS),
    ("g_open_refusal_changes_nothing", "rec, _ = ledger.open_search(", TWO_STEPS),
    ("g_step5_contract", 'if failed and results.get("return_code") == code:', "if failed:"),
    ("g_step5_contract", "        if step == 5:\n            code = lb", "        if step == 55:\n            code = lb"),
    ("g_not_this_runs_generation", 'or side["parent_generation_id"] != before_generation_id', "or False"),
    ("g_run_without_step1", "if start_step <= 1 <= end_step else None", "if True else None"),
    ("g_other_search_untouched", "sel.search is None or sel.search.search_id != failed_search_id", "sel.search is None"),
    ("g_settings", 'if lb["policy"]["window_trials"] is not None:', "if False:"),
    ("g_settings", 'if counted["own_survivors"] >= minimum:', 'if counted["own_survivors"] > minimum:'),
    # fix round 3: a real pass
    ("g_pass_needs_a_new_model", '"loopback_run_passed" if wrote else', '"loopback_run_passed" if True else'),
    ("g_pass_needs_a_new_model", "for x in out.values())), out", "for x in (out['model'],))), out"),
    ("g_pass_needs_a_new_model", "for x in out.values())), out", "for x in (out['sidecar'],))), out"),
    ("g_pass_needs_a_new_model", 'not in (None, x["sha256_before"])', '!= x["sha256_before"]'),
    ("g_pass_records_both_hashes", '"sha256_before": (before or {}).get(f)', '"sha256_before": None'),
    ("g_pass_records_both_hashes", "**({\"loopbacks_used\": 0} if wrote else {}), **hashes}", "**({\"loopbacks_used\": 0} if wrote else {}), 'model': {}, 'sidecar': {}}"),
    ("g_real_compare_runner", '_lb["model_before"] = step5_model_hashes()', '_lb["model_before"] = {}'),
    ("g_real_compare_runner", '_lb["model_before"] = step5_model_hashes()', 'pass'),
    # fix round 3: no silent end
    ("g_unjudged_window_is_settled", 'self._log_window("window_started", 1, None, {\n                    "why": "Step 1 is', 'self._log_window("window_other", 1, None, {\n                    "why": "Step 1 is'),
    ("g_unjudged_window_is_settled", 'window["before_generation_id"]})\n            if trigger:', 'read_current_generation()["sidecar"]["generation_id"]})\n            if trigger:'),
    ("g_unjudged_window_is_settled", 'and not results.get("unfinished_loopback")):', "):"),
    ("g_nothing_published_runs_again", "if not complete:\n                return None", "if False:\n                return None"),
    ("g_nothing_published_runs_again", "if not complete:\n                return None", "if True:\n                return None"),
    ("g_judged_window_is_not_settled_again", 'rec["step"] == min(last_step, 5) else found', 'rec["step"] == 5 else found'),
    ("g_judged_window_is_not_settled_again", 'rec["step"] == min(last_step, 5) else found', 'rec["step"] == last_step else found'),
    ("g_retried_step1_is_judged", NOTE_IS_OURS, "if False:"),
    ("g_running_watcher_is_not_dead", LIVE, "and False else None"),
    ("g_running_watcher_is_not_dead", LIVE, "and os.path.exists('/proc/' + pid) else None"),
    ("g_torn_line_keeps_the_window", 'except Exception as e:\n            logger.error("[B109] a record in', 'except ZeroDivisionError as e:\n            logger.error("[B109] a record in'),
    # writer and search both protect it since round 5: each alone has its own gate, here both are gone
    ("g_window_outlives_other_escalations", 'own = owner is not None and rec.get("watcher") == owner\n            here = rec.get("search_id") == search_id', "own = here = True"),
    ("g_block_lifted_by_hand", 'found = None if own and not rec["window_kept"] else found', "found = None"),
    ("g_edited_start_note_not_used", HASH + FOUND, HASH.replace("!=", "is") + FOUND),
    # fix round 4: a cut line
    ("g_note_after_a_cut_line", r'''cut = "" if f.read(1) == b"\n" else "\n"''', 'cut = ""'),
    ("g_note_after_a_cut_line", r'''cut = "" if f.read(1) == b"\n" else "\n"''', r'cut = "\n"'),
    # fix round 4: a WATCHER that still exists, and whose line settles what
    ("g_start_beside_a_live_watcher", "if running:\n            return self._loopback_refuse_start(running, window, lb[\"work\"], asked=asked)", "if False:\n            return None"),
    ("g_start_beside_a_live_watcher", 'if _lb and isinstance(results, dict) and results.get("loopback_start_refused"):', "if False:"),
    ("g_start_beside_a_live_watcher", "except OSError as e:  # the text went out", "except ZeroDivisionError as e:  # the text went out"),
    ("g_start_beside_a_live_watcher", NOTED, "if not complete:"),
    ("g_zombie_is_dead", 'if stat[0] in "ZX" else', "if False else"),
    ("g_pid_of_another_program", 'else f"{pid}:{stat[19]}"', 'else f"{pid}:1"'),
    ("g_note_settled_only_by_its_writer", 'own = owner is not None and rec.get("watcher") == owner', "own = True"),
    ("g_continued_by_hand", "_lb_hand = self._loopback_continue(start_step, params, _lb_on, _operator_take_over)", "pass"),
    ("g_continued_by_hand", 'start_step > min(window.get("end_step", 0), 5)', "False"),
    ("g_continued_by_hand", '**window, "why": f"taken over', '**window, "end_step": 4, "why": f"taken over'),
    ("g_dead_watchers_window_halts_once", "self._loopback_take_over(started)", "pass"),
    ("g_hand_run_does_not_need_the_take_over", "            if pid:\n                logger.warning", "            if False:\n                logger.warning"),
    ("g_hand_run_does_not_need_the_take_over", 'except Exception as e:\n            self._step1_search_id = None', 'except ZeroDivisionError as e:\n            self._step1_search_id = None'),
    # fix round 4: the halt settles the window only once a person was told
    ("g_killed_before_the_halt_file", "            # Create halt file\n", "            self._lb_writer and self._log_decision({'step': step, 'action': 'halt_written', 'window_kept': False})\n"),
    ("g_killed_before_the_halt_file", 'found = None if own and not rec["window_kept"] else found', "found = found"),
    ("g_halt_that_keeps_the_window", "window_kept=True)", "window_kept=False)"),
    # the search id on the line now covers the case of round 4; a retried Step 1 still needs this
    ("g_lookup_failure_at_a_retry", 'window_kept or "STEP1_SEARCH_LOOKUP_FAILED" in decision.reasoning', "window_kept"),
    ("g_recorded_pass_settles", 'if ((own or not last_step) and rec["new_search_id"]', 'if (False and rec["new_search_id"]'),
    ("g_recorded_pass_settles", '== search_id\n                        and rec["record_sha256"] == _loopback_record_sha256(rec)):', "== search_id):"),
    # fix round 4: files that cannot be written
    ("g_unwritable_files_are_told", "if self._lb_writer:  # [B109] a full disk", "if False:  # [B109] a full disk"),
    ("g_unwritable_files_are_told", "if self._lb_writer:  # [B109] a full disk", "if True:  # [B109] a full disk"),
    ("g_unwritable_files_are_told", "self._loopback_log_unwritable(self.current_step, _os_err)\n            raise", "self._loopback_log_unwritable(self.current_step, _os_err)"),
    ("g_unwritable_files_are_told", "if not os.path.exists(halt):  # a person", "if True:  # a person"),
    ("g_unwritable_files_are_told", 'except OSError as e:\n                logger.error("[B109] the halt file', 'except ZeroDivisionError as e:\n                logger.error("[B109] the halt file'),
    # fix round 5: a run that goes on with a window counts its survivors
    ("g_hand_run_leaves_a_short_window_open", "            if short:\n                self._step1_search_id = sel", "            if False:\n                self._step1_search_id = sel"),
    ("g_hand_run_counts_step3", "_lb_hand = self._loopback_hand_check(step, _lb_hand, _lb_on)", "pass"),
    ("g_hand_run_counts_step3", 'if step not in (3, min(window["end_step"], 5)):', "if step != 5:"),
    ("g_hand_run_counts_step3", "short = self._loopback_why_short(window, (1, 3) if step >= 3 else (1,), policy)", "short = self._loopback_why_short(window, (1,), policy)"),
    ("g_hand_run_counts_step3", 'or window.get("step3_counted", False)', ""),
    ("g_hand_run_counts_step3", 'if window.get("step3_counted") or (passed', "if (passed"),
    ("g_uncountable_window_not_settled_by_hand", 'return f"its own survivors could not be counted: {type(e).__name__}: {e}"', "return None"),
    ("g_hand_run_on_older_survivors", "if unpublished:  # this run", "if False:  # this run"),
    # fix round 5: whose run, which search, which note
    ("g_halt_of_another_run", "self._step1_search_id = None  # [B109] what this process does next", "pass  # [B109] what this process does next"),
    ("g_two_searches_in_one_process", "if not here and action", "if False and action"),
    ("g_two_searches_in_one_process", 'rec["new_search_id"] == search_id\n', "True\n"),
    ("g_take_over_names_its_note", 'if root and root != (found or {}).get("root"):', "if False:"),
    ("g_refusal_without_a_writer", 'refused = rec["watcher"]', "refused = rec.get('watcher') or owner"),
    ("g_own_note_is_not_written_twice", 'if window["watcher"] != self._lb_writer:\n            self._log_window', 'if True:\n            self._log_window'),
    ("g_retry_after_a_take_over", NOTE_IS_OURS, 'if lb["noted"] == self._step1_search_id:'),
    # fix round 5: a second start while a failed window is dealt with; a refused start is not a run
    ("g_second_start_during_a_loop_back", 'found["handler"] = rec["watcher"]', "pass"),
    ("g_second_start_during_a_loop_back", "                else:\n                    self._loopback_note_failed(window)\n            if lb.get", "            if lb.get"),
    ("g_stopped_loop_back_does_not_refuse", 'found.pop("handler", None)', "pass"),
    ("g_refused_start_is_not_a_run", "_lb_refused = results\n", "pass\n"),
    ("g_refused_start_is_not_a_run", 'if request_id in getattr(self, "_lb_refused_requests", ()):', "if False:"),
    ("g_refused_start_is_not_a_run", NOT_RUN + '\\nThe request stays pending.")\n            sys.exit(3)', "pass"),
    ("g_refused_start_is_not_a_run", NOT_RUN + '")\n            sys.exit(3)', "pass"),
    ("g_system_error_is_named", 'the run ended" if files else', 'the run ended" if True else'),
    # fix round 5: a person lifts the block, nobody else does
    ("g_block_lifted_by_hand", "if not owner or name is None:", "if True:"),
    ("g_block_lifted_by_hand", 'if "end_step" in window:\n                        self._loopback_take_over(window)', 'if False:\n                        pass'),
    ("g_block_lifted_by_hand", "return self._loopback_other_running(w if", "return None and self._loopback_other_running(w if"),
    ("g_block_lifted_by_hand", "--run-pipeline --take-over-window {owner} (the", "--run-pipeline (the"),
    ("g_block_lifted_by_hand", 'own = owner is not None and rec.get("watcher") == owner', "own = True"),
    ("g_failed_window_lifted_by_hand", "else:  # a failed window stays failed\n                        self._loopback_note_failed(window)", "else:\n                        pass"),
    ("g_failed_window_lifted_by_hand", 'else {"watcher": w.get("handler", "")}', 'else {"watcher": ""}'),
    ("g_take_over_comes_from_the_command_line", '{"_operator_take_over": args.take_over_window}', "{}"),
    ("g_take_over_comes_from_the_command_line", '{"_operator_take_over": args.take_over_window}', '{"_operator_take_over": True}'),
    # fix round 5: missing gates the fifth attack found (its other three mutants are above)
    ("g_unwritable_files_in_a_late_run", "if self._lb_writer:  # [B109] a full disk", "if _lb:  # [B109] a full disk"),
    ("g_switch_works_in_a_daemon", "_lb = _lb_policy and {", "_lb = (None if getattr(self, '_daemon_state', None) else _lb_policy) and {"),
    # fix round 5: a window finished with the switch off
    ("g_passed_by_hand_with_the_switch_off", "                if passed:\n", "                if False:\n"),
    ("g_passed_by_hand_with_the_switch_off", "or (passed and last >= 3) else (1,)", "else (1,)"),
    ("g_passed_by_hand_with_the_switch_off", "if proceeds.get(step, -1) <= proceeds.get(step - 1, -1) or step not in proceeds:", "if step not in proceeds:"),
    ("g_passed_by_hand_with_the_switch_off", "passed = last in window[\"passed_steps\"]", "passed = True"),
    ("g_passed_by_hand_with_the_switch_off", 'if action == "window_settled":\n                    found = None', 'if action == "window_settled":\n                    pass'),
    ("g_lines_before_the_note_do_not_count", 'found["root"], proceeds = rec["record_sha256"], {}', 'found["root"] = rec["record_sha256"]'),
]


# (gate, anchor in utils/step1_search_ledger.py, replacement)
LEDGER_MUTANTS = [
    ("g_unregistered_reason_closes_nothing", "if opened_reason not in OPEN_REASONS:", "if False:"),
    ("g_one_winner", 'if now_open != ([replaces] if state == "open" else []) or state not in (\n'
                     '                            "open", EV_COMPLETED):',
     # both layers: close_search inside the transaction also refuses a search already closed
     'state = state if state == "open" else EV_COMPLETED\n                    if False:'),
    ("g_settings", 'if state != EV_COMPLETED:\n                        self.close', 'if True:\n                        self.close'),
]


def mutated_ledger(anchor, replacement, mp):
    """open_search and close_search of the ledger class, from a mutated copy of its source."""
    source = Path(ledger_mod.__file__).read_text()
    assert source.count(anchor) == 1, f"{source.count(anchor)} matches: {anchor!r}"
    mod = types.ModuleType("step1_search_ledger_b109_mutant")
    sys.modules[mod.__name__] = mod
    exec(compile(source.replace(anchor, replacement), mod.__name__, "exec"), mod.__dict__)
    for name in ("open_search", "close_search"):
        mp.setattr(ledger_mod.Step1SearchLedger, name, getattr(mod.Step1SearchLedger, name))


def mutated(anchor, replacement):
    assert SOURCE.count(anchor) == 1, f"{SOURCE.count(anchor)} matches: {anchor!r}"
    name = "agents.watcher_agent_b109_mutant"
    mod = types.ModuleType(name)
    mod.__file__, mod.__package__ = str(REPO / "agents" / "watcher_agent.py"), "agents"
    sys.modules[name] = mod
    exec(compile(SOURCE.replace(anchor, replacement), name, "exec"), mod.__dict__)
    return mod


@pytest.mark.parametrize("gate", sorted(GATES))
def test_gate(gate, tmp_path, monkeypatch):
    GATES[gate](WA, tmp_path, monkeypatch)


@pytest.mark.parametrize("gate,anchor,replacement", MUTANTS,
                         ids=[f"{i:02d}-{m[0]}" for i, m in enumerate(MUTANTS)])
def test_mutant_is_red(gate, anchor, replacement, tmp_path, monkeypatch):
    module = mutated(anchor, replacement)
    # IndexError: the child was asked for an extra run. Failed: an error that must come out did not.
    # OSError, RuntimeError: an error that the code must catch came out (round 4's except clauses).
    caught = (OSError, RuntimeError) if "ZeroDivisionError" in replacement else ()
    with pytest.raises((AssertionError, IndexError, pytest.fail.Exception, *caught)):
        GATES[gate](module, tmp_path, monkeypatch)


@pytest.mark.parametrize("gate,anchor,replacement", LEDGER_MUTANTS, ids=[m[0] for m in LEDGER_MUTANTS])
def test_ledger_mutant_is_red(gate, anchor, replacement, tmp_path, monkeypatch):
    mutated_ledger(anchor, replacement, monkeypatch)
    with pytest.raises((AssertionError, pytest.fail.Exception)):    # fail: "DID NOT RAISE"
        GATES[gate](WA, tmp_path, monkeypatch)


def test_every_gate_has_a_mutant():
    assert {m[0] for m in MUTANTS + LEDGER_MUTANTS} == set(GATES)


def _racer(agent, failed, gate, q):
    opened = ledger_mod.Step1SearchLedger.open_search

    def together(self, **kw):       # both processes have selected the same open search
        gate.wait(30)
        return opened(self, **kw)
    ledger_mod.Step1SearchLedger.open_search = together
    agent._pipeline_running = True
    try:
        q.put(("won", WA.open_loopback_search(agent, dict(PARAMS), failed, RANGE[0], "race")["new_search_id"]))
    except WA.LoopbackError as e:
        q.put(("refused", str(e)))


def test_two_processes_one_winner(tmp_path, monkeypatch):
    """Ten forced races between two real processes: one new search and one winner every time."""
    import multiprocessing
    ctx = multiprocessing.get_context("fork")
    for i in range(10):
        d = tmp_path / str(i)
        d.mkdir()
        r = Rig(WA, d, monkeypatch, own=[], policy=on(), pins=None)
        gate, q = ctx.Barrier(2), ctx.Queue()
        ps = [ctx.Process(target=_racer, args=(r.agent, r.first.search_id, gate, q)) for _ in "ab"]
        for p in ps:
            p.start()
        got = dict(q.get(timeout=60) for _ in ps)
        for p in ps:
            p.join()
        assert set(got) == {"won", "refused"} and r.chain() == [got["won"]], got
        assert "cannot be replaced" in got["refused"]


def test_shipped_policy_is_on_and_valid():
    path = REPO / "watcher_policies.json"
    section = json.loads(path.read_text())["step1_loopback"]
    assert section["mode"] == "on"
    assert section["step5_all_families_failed_exit_code"] == EXIT
    got = WA.read_loopback_policy(str(path))
    assert got["step1_manifest_pin"] is True
    assert got["min_own_survivors"] == 50 and got["max_loopbacks"] == 3 and got["window_trials"] is None


def test_shipped_policy_turns_off(tmp_path):
    pol = json.loads((REPO / "watcher_policies.json").read_text())
    pol["step1_loopback"]["mode"] = "off"
    path = tmp_path / "p.json"
    path.write_text(json.dumps(pol))
    assert WA.read_loopback_policy(str(path)) is None


def test_open_reasons_pinned():
    """Owner ruling 2026-12-10 07:47: WATCHER may open a Step 1 search with no person present."""
    assert ledger_mod.OPEN_REASONS == ("operator", "regime_shift", "soak", "history_import", "watcher_loopback")
    assert WA.LOOPBACK_OPEN_REASON in ledger_mod.OPEN_REASONS
