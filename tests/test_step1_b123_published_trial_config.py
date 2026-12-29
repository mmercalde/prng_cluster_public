#!/usr/bin/env python3
"""TODO row B123: what optimal_window_config.json says about the published generation.

Owner 2026-12-09 08:46: the file describes the trial whose survivors were published; the latest
trial goes in a separate field. Owner 2026-12-10 07:47: it lists EVERY contributing trial, and the
top-level window fields describe the newest.

CPU only. Real: window_optimizer.run_bayesian_optimization, optimize_window, the Optuna study body,
the S7 credit gate, the checkpoint flush, utils.run_finalizer.finalize_run, the coverage ledger.
Replaced: the coordinator object, `run_bidirectional_test` (a scripted stub that appends canonical
rows) and `_repository_state` (reports a clean tree). Everything is written under tmp_path.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import os
import sqlite3
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import optuna
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import window_optimizer as wo                              # noqa: E402
import window_optimizer_bayesian as wob                    # noqa: E402
import window_optimizer_integration_final as wif           # noqa: E402
from miner import dataset_authority as da                  # noqa: E402
from utils import run_finalizer as rf                      # noqa: E402

A = dict(window_size=12, offset=34, session_idx=0, skip_min=0, skip_max=16,
         forward_threshold=0.50, reverse_threshold=0.55)
B = dict(window_size=39, offset=99, session_idx=1, skip_min=3, skip_max=75,
         forward_threshold=0.66, reverse_threshold=0.68)
C = dict(window_size=20, offset=5, session_idx=0, skip_min=1, skip_max=40,
         forward_threshold=0.40, reverse_threshold=0.45)
WINDOW = ("window_size", "offset", "skip_min", "skip_max")


def _sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _row(seed, ordinal, cfg, mode, counts, score):
    fwd, rev, bidi = counts
    return {
        "seed": seed, "forward_match_rate": score, "reverse_match_rate": score, "score": score,
        "window_size": cfg.window_size, "offset": cfg.offset, "skip_min": cfg.skip_min,
        "skip_max": cfg.skip_max, "skip_range": cfg.skip_max - cfg.skip_min,
        "sessions": list(cfg.sessions), "trial_number": ordinal, "prng_base": "java_lcg",
        "skip_mode": mode, "prng_type": "java_lcg" + ("_hybrid" if mode == "variable" else ""),
        "forward_count": float(fwd), "reverse_count": float(rev),
        "bidirectional_count": float(bidi), "intersection_count": float(bidi),
        "intersection_ratio": 0.5, "forward_only_count": float(max(0, fwd - bidi)),
        "reverse_only_count": float(max(0, rev - bidi)), "survivor_overlap_ratio": 0.5,
        "bidirectional_selectivity": 1.25, "intersection_weight": 0.5,
    }


def _by_the_real_builder(k, config, bidi, var, seed_start, seed_count):
    """(2n, 3n, n) survivors per mode, through window_optimizer_integration_final's own builder."""
    result = {"schema_version": "step1_trial_populations_v2", "pruned": False, "reason": None}
    for mode, n, at in (("constant", bidi, seed_start), ("variable", var, seed_start + 500)):
        both = range(at, at + n)
        result[f"forward_map_{mode}"] = {s: 0.6 for s in range(at, at + 2 * n)}
        result[f"reverse_map_{mode}"] = {s: 0.6 for s in (*both, *range(at + 2 * n, at + 4 * n))}
        result[f"bidirectional_{mode}"] = set(both)
    res = wif._build_test_result_from_pw(result, k["accumulator"], config, k["prng_base"],
                                         k["trial_number"], k["optuna_trial"])
    assert k["accumulator"]["bidirectional"] == []           # the route has flushed
    res.step1_sweep_evidence = {"route": "stub", "source": "test", "swept_intervals": {
        str(p): [seed_start, seed_start + seed_count]
        for p in wif._step1_required_phases(k["prng_base"], k["test_both_modes"])}}
    return res


def _end_of_run_drops_its_locks(held_before):
    """[B123 d4, s409a] Drop the checkpoint-folder locks this process took since `held_before`
    (closing the held fd releases the lock; [s424a] an OFD lock, the module's only fd of it), as
    a process end would. Test harness only."""
    from utils import checkpoint_folder_lock as _cfl
    for key in [k for k in list(_cfl._HELD) if k not in held_before]:
        fd, _real, pid = _cfl._HELD.pop(key)[:3]
        if pid == os.getpid():
            try:            # [s424a] a test may have closed the fd itself: never close a reused number
                _st = os.fstat(fd)
                _same = (_st.st_dev, _st.st_ino) == key
            except OSError:
                _same = False
            if _same:
                os.close(fd)
            # [s414a] the ended "process" also takes its run state with it: the folder is no
            # longer one this process took, and no run is in progress here
            _cfl._TAKEN.pop(_real, None)
    _cfl.set_run_folder(None)


class Root:
    """One run root; each `run` is one Step 1 invocation with scripted trials."""

    def __init__(self, tmp, mp):
        self.tmp, self.mp, self.studies, self.ordinals = tmp, mp, [], []
        self.lottery = str(tmp / "lottery.json")
        Path(self.lottery).write_text(json.dumps(
            # [s935a B2] both sessions, so that every session set A, B and C pin is offered
            [{"draw": (100 + i * 37) % 1000, "date": f"2026-01-{i // 2 + 1:02d}",
              "session": ("midday", "evening")[i % 2]} for i in range(24)]))
        self.out = tmp / "optimal_window_config.json"
        self.legacy_checkpoint = True
        # [B123 d4, s409a] False for a run in a REAL process that stays alive and holds its
        # folder (tests/b123_d4_lock_probe.py)
        self.drop_locks_at_end = True

    def run(self, trials, resume=None, seed_count=1000, seed_start=0, **kw):
        """trials: [(params, bidi)] or [(params, bidi, {options})]; bidi None = pruned."""
        if self.studies and resume is None:
            time.sleep(1.1)                    # a fresh study is named by the second
        script = [(*t, {})[:3] for t in trials]

        class Coord:
            use_range_miner = use_persistent_workers = use_zmq_sqlite = False

            def __init__(self, *a, **k):
                self.config_file = "distributed_config.json"

        def stub(coordinator, config, dataset_path, seed_start, seed_count, **k):
            params, bidi, opt = script.pop(0)
            self.studies.append(k["optuna_trial"].study.study_name)
            self.ordinals.append(k["trial_number"])
            assert {w: getattr(config, w) for w in WINDOW} == {w: params[w] for w in WINDOW}
            if bidi is None:
                raise optuna.TrialPruned("scripted")
            var = opt.get("variable", 0)
            first = opt.get("first_seed", seed_start + 100 * k["optuna_trial"].number)
            if opt.get("builder"):                 # the real PWC/ZMQ route, rows and flush included
                return _by_the_real_builder(k, config, bidi, var, seed_start, seed_count)
            loser = opt.get("same_seeds")          # both modes find the same seeds; it loses them
            for mode, n, at in (("constant", bidi, first),
                                ("variable", var, first + (0 if loser else 50))):
                k["accumulator"]["bidirectional"].extend(
                    _row(at + i, k["trial_number"], config, mode,
                         (opt.get("forward", 2 * n), opt.get("reverse", 3 * n), n),
                         0.5 if mode == loser else opt.get("score", 0.6)) for i in range(n))
            # every real route flushes here, before it returns; a flush empties the accumulator
            wif._flush_npz_incremental(k["accumulator"], label="stub", force=True)
            res = wo.TestResult(config=config, forward_count=opt.get("forward", 2 * bidi),
                                reverse_count=opt.get("reverse", 3 * bidi),
                                bidirectional_count=bidi + var, iteration=k["trial_number"])
            phases = wif._step1_required_phases(k["prng_base"], k["test_both_modes"])
            res.step1_sweep_evidence = {
                "route": "stub", "source": "test",
                "swept_intervals": {str(p): [seed_start, seed_start + seed_count]
                                    for p in phases}}
            return res

        real_optimize = optuna.Study.optimize

        def optimize(study, *a, **k):
            for params, _b, _o in script:
                study.enqueue_trial(params)
            return real_optimize(study, *a, **k)

        # [B123 d4, s409a] each `run` stands for one Step 1 PROCESS: when it returns or raises,
        # the checkpoint-folder locks it took are dropped, as the kernel drops them when a real
        # run's process ends (utils/checkpoint_folder_lock.py). Without this, this pytest process
        # would hold every folder of every earlier "run" for the rest of the test.
        from utils import checkpoint_folder_lock as _cfl
        _held_before = set(_cfl._HELD)
        try:
            return self._run(trials, resume, seed_count, seed_start, script, Coord, stub,
                             optimize, kw)
        finally:
            if self.drop_locks_at_end:
                _end_of_run_drops_its_locks(_held_before)

    def _run(self, trials, resume, seed_count, seed_start, script, Coord, stub, optimize, kw):
        with self.mp.context() as m:
            if self.legacy_checkpoint:
                # d3's named fixtures model checkpoints written with the pre-B160 format.
                prepare = wif._prepare_checkpoint_run_context

                def legacy_context(**kwargs):
                    return prepare(**{**kwargs, "fresh_run_id": ""})

                m.setattr(wif, "_prepare_checkpoint_run_context", legacy_context)
            import coordinator
            m.setattr(coordinator, "MultiGPUCoordinator", Coord)
            m.setattr(wo, "MultiGPUCoordinator", Coord)
            m.setattr(wif, "run_bidirectional_test", stub)
            m.setattr(optuna.Study, "optimize", optimize)
            wo.run_bayesian_optimization(
                lottery_file=self.lottery, trials=len(trials), output_config=str(self.out),
                seed_count=seed_count, seed_start=seed_start, resume_study=bool(resume),
                study_name=resume or "", **kw)
        return self.cfg()

    def cfg(self):
        return json.loads(self.out.read_text())

    @property
    def current(self):
        return (self.tmp / rf.ACCUMULATOR_DIRNAME / rf.CURRENT_POINTER_NAME).resolve()

    def rows_by_window(self):
        with np.load(self.current / rf.BINARY_NPZ_NAME) as z:
            w, n = np.unique(z["window_size"], return_counts=True)
        return {int(a): int(b) for a, b in zip(w, n)}


@pytest.fixture
def root(tmp_path, monkeypatch):
    (tmp_path / "optuna_studies").mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRNG_CHECKPOINT_ROOT", str(tmp_path / "ckpt"))
    monkeypatch.setattr(wob, "_OPTUNA_STORAGE_BASE", str(tmp_path))
    monkeypatch.setattr(wif, "_repository_state", lambda *a, **k: ("0" * 40, True))
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    r = Root(tmp_path, monkeypatch)
    da.clear_frozen_dataset()
    da.freeze_for_run(r.lottery, run_label="b123", allow_unpublished_alias=True)
    yield r
    da.clear_frozen_dataset()


def describes(entry, params, *, counts=None, **run):
    """`entry` (a listed trial, latest_trial, or the top level) carries exactly these settings."""
    want = {k: params[k] for k in WINDOW}
    want["sessions"] = wo.SearchBounds.from_config().session_options[params["session_idx"]]
    if counts is not None:
        want.update(zip(("forward_count", "reverse_count", "bidirectional_count"), counts))
    want.update(run)
    assert {k: entry.get(k) for k in want} == want


def thresholds(params):
    return {k: params[k] for k in ("forward_threshold", "reverse_threshold")}


def listed(cfg):
    return [(t["window_size"], t["rows_in_published_generation"]) for t in cfg["published_trials"]]


def test_signatures_the_harness_relies_on():
    assert {"accumulator", "optuna_trial", "trial_number", "prng_base", "test_both_modes"} <= set(
        inspect.signature(wif.run_bidirectional_test).parameters)
    assert {"seed_start", "resume_study", "study_name", "output_config"} <= set(
        inspect.signature(wo.run_bayesian_optimization).parameters)


# ------------------------------------------------------------- defect 1: published != study best
def test_one_run_worse_latest_trial(root):
    c = root.run([(A, 12), (B, 0)])
    assert listed(c) == [(12, 12)] and root.rows_by_window() == {12: 12}
    describes(c, A, counts=(24, 36, 12), seed_count=1000, test_both_modes=False,
              optimization_score=12.0, window_fields_describe="newest_published_trial",
              this_run_contributed_survivors=True)
    describes(c["published_trials"][0], A, trial_number=0, row_trial_number=1, score=12.0,
              study_name=root.studies[0], settings_source="settings_file", settings_file_problem=None,
              settings_unavailable_reason=None, **thresholds(A))
    describes(c["latest_trial"], B, counts=(0, 0, 0), trial_number=1, state="COMPLETE",
              seed_count=1000, test_both_modes=False)
    assert c["executed_thresholds"] == {
        **thresholds(A), "source": "newest_published_trial",
        "resolver": "window_optimizer_integration_final.resolve_directional_threshold"}
    assert c["agent_metadata"]["suggested_params"]["window_size"] == 12
    assert c["status"] == "complete"


def test_run3_resumed_run_finds_nothing(root):
    root.run([(A, 12)])
    first = root.current
    c = root.run([(B, 0)], resume=root.studies[0], seed_start=1000)
    assert root.current != first and c["published_generation_id"] == root.current.name.split("--")[0]
    assert listed(c) == [(12, 12)] and c["this_run_contributed_survivors"] is False
    describes(c, A, counts=(24, 36, 12))
    describes(c["latest_trial"], B, trial_number=1, seed_start=1000)
    assert c["published_trials"][0]["generation_id"] == first.name.split("--")[0]


def test_fresh_study_without_survivors_keeps_the_generation_on_disk(root):
    root.run([(A, 12)])
    c = root.run([(B, 0)])
    assert len(set(root.studies)) == 2 and root.rows_by_window() == {12: 12}
    assert listed(c) == [(12, 12)] and c["this_run_contributed_survivors"] is False
    describes(c, A, counts=(24, 36, 12))
    assert c["published_trials"][0]["study_name"] == root.studies[0]
    assert c["best_trial_number"] == 0            # the fresh study's own best, as before
    assert {k: c["executed_thresholds"][k] for k in thresholds(A)} == thresholds(A)
    assert c["agent_metadata"]["suggested_params"] == {"window_size": 12, "k_folds": 5,
                                                       **thresholds(A)}


def test_no_survivors_and_no_earlier_generation_says_nothing_is_published(root):
    c = root.run([(B, 0)])
    assert c["published_trials"] == [] and c["this_run_contributed_survivors"] is False
    assert c["window_fields_describe"] == "best_trial_of_run_not_published"
    describes(c, B, counts=(0, 0, 0))


def _refuse(*a, **k):
    raise rf.PublicationError("injected: not published")


def test_the_best_trial_was_never_published(root):
    with root.mp.context() as m:
        m.setattr(rf, "finalize_run", _refuse)
        with pytest.raises(rf.PublicationError):
            root.run([(A, 12)])
    failed = root.cfg()
    assert failed["published_trials"] == [] and failed["published_generation_id"] is None
    assert failed["window_fields_describe"] == "best_trial_of_study_not_published"
    c = root.run([(B, 5)], resume=root.studies[0])
    assert root.rows_by_window() == {39: 5} and listed(c) == [(39, 5)]
    describes(c, B, counts=(10, 15, 5))
    assert c["published_trials"][0]["trial_number"] == 1
    assert (c["best_trial_number"], c["best_value"]) == (0, 12.0)


def test_publication_fails_after_a_new_best(root):
    root.run([(B, 5)])
    with root.mp.context() as m:
        m.setattr(rf, "finalize_run", _refuse)
        with pytest.raises(rf.PublicationError):
            root.run([(A, 12)], resume=root.studies[0])
    c = root.cfg()
    assert root.rows_by_window() == {39: 5} and listed(c) == [(39, 5)]
    describes(c, B, counts=(10, 15, 5), this_run_contributed_survivors=False, **thresholds(B))
    describes(c["latest_trial"], A, trial_number=1)
    assert (c["best_trial_number"], c["best_value"]) == (1, 12.0)


def test_every_contributing_trial_is_listed_newest_first(root):
    root.run([(A, 8), (C, 3)])
    c = root.run([(B, 12)], resume=root.studies[0])
    assert root.rows_by_window() == {12: 8, 20: 3, 39: 12}
    assert listed(c) == [(39, 12), (20, 3), (12, 8)]
    for entry, params, number in zip(c["published_trials"], (B, C, A), (2, 1, 0)):
        describes(entry, params, trial_number=number, **thresholds(params))
    describes(c, B, counts=(24, 36, 12), this_run_contributed_survivors=True)
    # [s935a B1] run 2 numbers its rows above the generation it adds to (before: [1, 2, 1])
    assert [t["row_trial_number"] for t in c["published_trials"]] == [3, 2, 1]


def _numbering_before_s935a(root):
    """[s935a B1] Row numbers as before s935a (from 1 in every run), as a generation published
    before it holds them: the readers' defences against two trials under one row number."""
    root.mp.setattr(wob, "step1_generation_row_floor", lambda *a, **k: 0)


def test_same_settings_in_two_runs_stay_two_trials(root):
    _numbering_before_s935a(root)      # [s947a NIT 2] both runs number from 1: two runs share row 1
    root.run([(A, 4)], seed_start=0)
    c = root.run([(A, 6)], resume=root.studies[0], seed_start=1000)
    assert [(t["trial_number"], t["seed_start"], t["rows_in_published_generation"])
            for t in c["published_trials"]] == [(1, 1000, 6), (0, 0, 4)]


def _rejoin(root, run_trial_numbers):
    """Rewrite the current generation's record the way a process that ran these trials would."""
    class Artifact:
        generation_id = root.current.name.split("--")[0]
        artifact_sha256 = _sha(root.current / rf.BINARY_NPZ_NAME)
        sidecar_sha256 = _sha(root.current / rf.SIDECAR_NAME)
    name = root.studies[-1]
    study = optuna.load_study(study_name=name,
                              storage=f"sqlite:///{root.tmp}/optuna_studies/{name}.db")
    wob.write_published_trials_record(Artifact, study.trials, run_trial_numbers, study_name=name,
                                      checkpoint_run_id=wif._flush_run_id(),
                                      checkpoint_dir=wif._flush_checkpoint_dir())   # s326a
    return wob.describe_published_generation()["published_trials"][0]


def test_rows_join_the_trial_of_the_run_that_published_them(root):
    """Same settings, seed range, row ordinal and survivor counts in two runs of one study."""
    _numbering_before_s935a(root)
    root.run([(A, 4)])
    c = root.run([(A, 4)], resume=root.studies[0])
    assert root.ordinals == [1, 1]
    assert [t["trial_number"] for t in c["published_trials"]] == [1, 0]
    # a process that ran neither (a resumed checkpoint) cannot tell them apart: not guessed
    entry = _rejoin(root, [])
    assert entry["settings_source"] == "unavailable" and entry["trial_number"] is None
    # s326a: the checkpoint binds row 1 to the second run (one hit); the first run's trial names the
    # same id and row number: the id matches two runs (owner 08:25), so still not taken
    assert _found(1) in entry["settings_unavailable_reason"]
    assert MORE_THAN_ONE in entry["settings_unavailable_reason"]


def test_checkpointed_rows_are_not_joined_by_seed_range(root):
    """s285a: both runs' records name the same checkpoint id and row number (one process). The seed
    range no longer picks one of them: the record that describes other rows is a doubt."""
    _numbering_before_s935a(root)
    root.run([(A, 4)], seed_start=0)
    root.run([(A, 6)], resume=root.studies[0], seed_start=1000)
    entry = _rejoin(root, [])
    assert (entry["trial_number"], entry["seed_start"]) == (None, 1000)
    why = _unproven(entry)
    # s326a: the first run's trial is ruled out by its run identity before its rows are compared
    assert _found(1) in why and f"trial 0: {NAMES} names these rows but run " in why
    assert MORE_THAN_ONE in why


def test_rows_replaced_by_a_higher_score_change_owner(root):
    root.run([(A, 4, {"first_seed": 10, "score": 0.5})])
    c = root.run([(B, 3, {"first_seed": 10, "score": 0.7})])
    assert listed(c) == [(39, 3), (12, 1)]
    c = root.run([(C, 4, {"first_seed": 10, "score": 0.1})])          # loses every seed
    assert listed(c) == [(39, 3), (12, 1)] and c["this_run_contributed_survivors"] is False


def test_resumed_run_whose_only_survivor_free_trial_follows_a_pruned_one(root):
    root.run([(A, 12)])
    c = root.run([(B, 0), (C, None)], resume=root.studies[0])
    describes(c, A)
    assert (c["latest_trial"]["state"], c["latest_trial"]["trial_number"]) == ("PRUNED", 2)
    describes(c["latest_trial"], C)


# ------------------------------------------------------------- defect 2: nothing is mixed
def test_resume_with_other_seed_count_and_skip_mode(root):
    root.run([(A, 9, {"variable": 2})], seed_count=2000, test_both_modes=True)
    c = root.run([(B, 0)], resume=root.studies[0], seed_count=1000, test_both_modes=False)
    describes(c, A, counts=(18, 27, 11), seed_count=2000, test_both_modes=True)
    describes(c["latest_trial"], B, seed_count=1000, test_both_modes=False)
    c = root.run([(C, 5)], resume=root.studies[0], seed_count=1500, test_both_modes=False)
    describes(c, C, seed_count=1500, test_both_modes=False)
    newest, oldest = c["published_trials"]
    describes(newest, C, seed_count=1500, test_both_modes=False, rows_by_skip_mode={"constant": 5})
    describes(oldest, A, seed_count=2000, test_both_modes=True, counts=(18, 27, 11),
              rows_by_skip_mode={"constant": 9, "variable": 2})


# ------------------------------------------------------------- files are checked by hash (rule 9)
def test_generation_files_are_recorded_and_checked_by_sha256(root):
    c = root.run([(A, 12)])
    assert c["published_artifact_sha256"] == _sha(root.current / rf.BINARY_NPZ_NAME)
    assert c["published_sidecar_sha256"] == _sha(root.current / rf.SIDECAR_NAME)
    entry = c["published_trials"][0]
    record = (root.tmp / rf.ACCUMULATOR_DIRNAME / wob.PUBLISHED_TRIALS_DIRNAME
              / f"{entry['generation_id']}.json")
    assert entry["settings_record_sha256"] == _sha(record)
    assert entry["generation_artifact_sha256"] == c["published_artifact_sha256"]
    npz = root.current / rf.BINARY_NPZ_NAME
    npz.write_bytes(npz.read_bytes() + b"x")
    with pytest.raises(rf.PriorGenerationError, match="hashes to"):
        wob.describe_published_generation()


# ------------------------------------------------- the per-generation settings file (s190a)
def _settings(root, gid):
    """(settings file, the file holding its sha256) of one generation."""
    acc = root.tmp / rf.ACCUMULATOR_DIRNAME
    return acc / wob.PUBLISHED_TRIALS_DIRNAME / f"{gid}.json", \
        acc / wob.PUBLISHED_TRIALS_SHA_DIRNAME / f"{gid}.json.sha256"


def _rehash(root, gid, data):
    """Replace a settings file AND its recorded sha256: only the checks on its content are left."""
    path, sha = _settings(root, gid)
    path.write_bytes(data)
    sha.write_text(f"{hashlib.sha256(data).hexdigest()}  {path.name}\n")


def _drop_study(root, i=0):
    (root.tmp / "optuna_studies" / f"{root.studies[i]}.db").unlink()


def _generations(root):
    return len(list((root.tmp / rf.ACCUMULATOR_DIRNAME / rf.GENERATIONS_DIRNAME).iterdir()))


def _mkdir_instead(p):
    p.unlink()
    p.mkdir()


def _without_a_trace(p):
    p.unlink()
    (p.parent.with_name(wob.PUBLISHED_TRIALS_SHA_DIRNAME) / f"{p.name}.sha256").unlink()


DAMAGE = {
    "missing": _without_a_trace,
    "lost": lambda p: p.unlink(),
    "empty": lambda p: p.write_bytes(b""),
    "truncated": lambda p: p.write_bytes(p.read_bytes()[:99]),
    "not_text": lambda p: p.write_bytes(b"\xff\x00" * 40),
    "one_byte_more": lambda p: p.write_bytes(p.read_bytes() + b" "),
    "directory": _mkdir_instead,
    "dangling_symlink": lambda p: (p.unlink(), p.symlink_to("nowhere")),
    "unreadable": lambda p: p.chmod(0),
}


@pytest.mark.parametrize("study_kept", [True, False])
@pytest.mark.parametrize("kind", list(DAMAGE))
def test_damaged_settings_file_never_fails_a_published_run(root, kind, study_kept):
    """Break 1: the damaged file belongs to an OLD generation; the new run is healthy. Only a file
    that is missing (and its digest too) is "unavailable" without a look in the studies (owner, 2026-12-11 12:11)."""
    c = root.run([(A, 8)])
    old = c["published_generation_id"]
    DAMAGE[kind](_settings(root, old)[0])
    if not study_kept:
        _drop_study(root)
    (root.tmp / "train_history.json").unlink()
    c = root.run([(B, 12, {"first_seed": 500})])
    assert _generations(root) == 2 and root.rows_by_window() == {12: 8, 39: 12}
    assert c["status"] == "complete" and c["run_id"].startswith("step1_")
    assert (root.tmp / "train_history.json").is_file()
    assert listed(c) == [(39, 12), (12, 8)] and c["this_run_contributed_survivors"] is True
    describes(c, B, counts=(24, 36, 12))
    assert c["published_trials"][0]["settings_source"] == "settings_file"
    entry = c["published_trials"][1]
    assert entry["generation_id"] == old and entry["settings_file_problem"]
    assert entry["settings_record_sha256"] is None
    if True:                        # s285a: a missing file is no longer replaced by the study
        assert entry["settings_source"] == "unavailable" and entry["settings_unavailable_reason"]
        assert (NOT_SEARCHED in entry["settings_unavailable_reason"]) == (kind == "missing")
        assert [entry[k] for k in ("trial_number", "study_name", "score", "sessions",
                                   "forward_threshold", "reverse_threshold")] == [None] * 6
        assert {k: entry[k] for k in WINDOW} == {k: A[k] for k in WINDOW}
        assert ("settings file is damaged" in entry["settings_unavailable_reason"]) == (
            kind != "missing")


def test_damaged_settings_file_of_the_newest_contributor(root):
    """The top level then has the row facts, null settings, and no invented thresholds."""
    c = root.run([(A, 12, {"variable": 2})], seed_count=2000, test_both_modes=True)
    _settings(root, c["published_generation_id"])[0].write_bytes(b"{")
    _drop_study(root)
    c = root.run([(B, 0)], seed_count=1000)
    assert c["published_trials"][0]["settings_source"] == "unavailable"
    assert {k: c[k] for k in WINDOW} == {k: A[k] for k in WINDOW}
    assert (c["seed_count"], c["forward_count"], c["reverse_count"], c["bidirectional_count"]) == (
        2000, 24, 36, 14)
    assert c["test_both_modes"] is True and c["sessions"] is None
    assert "executed_thresholds" not in c          # omitted, never taken from another trial


@pytest.mark.parametrize("case", ["no_sha", "bad_sha"])
def test_a_settings_file_without_its_recorded_sha256_is_not_used(root, case):
    c = root.run([(A, 8)])
    sha = _settings(root, c["published_generation_id"])[1]
    sha.unlink() if case == "no_sha" else sha.write_text("0" * 64)
    entry = wob.describe_published_generation()["published_trials"][0]
    assert "sha256" in entry["settings_file_problem"] and "sha256" in _unproven(entry)


def test_edited_settings_file_is_not_believed(root):
    """Break 2."""
    c = root.run([(A, 8)])
    path, _ = _settings(root, c["published_generation_id"])
    j = json.loads(path.read_text())
    j["trials"][0].update(forward_threshold=0.99, score=1e9, trial_number=41)
    path.write_text(json.dumps(j, indent=2))
    entry = wob.describe_published_generation()["published_trials"][0]
    assert "sha256" in entry["settings_file_problem"] and "sha256" in _unproven(entry)
    _drop_study(root)
    entry = wob.describe_published_generation()["published_trials"][0]
    assert entry["settings_source"] == "unavailable" and entry["forward_threshold"] is None
    assert "sha256" in entry["settings_unavailable_reason"]


def test_settings_file_cannot_supply_row_facts_even_with_a_matching_sha256(root):
    """Break 2: counts, seed range and generation ids come from the generation alone."""
    c = root.run([(A, 8)])
    gid = c["published_generation_id"]
    before = wob.describe_published_generation()["published_trials"][0]
    j = json.loads(_settings(root, gid)[0].read_text())
    facts = {k: v for k, v in before.items() if k not in (
        "trial_number", "study_name", "score", "sessions", "forward_threshold",
        "reverse_threshold", "trial_started_at",
        "settings_study_file_sha256", "row_trial_number", *WINDOW)}
    assert {"rows_in_published_generation", "rows_by_skip_mode", "generation_id", "seed_start",
            "seed_count", "forward_count", "reverse_count", "bidirectional_count",
            "generation_artifact_sha256", "test_both_modes", "settings_source"} <= set(facts)
    j["trials"][0].update(score=3.5)
    _rehash(root, gid, json.dumps(j).encode())
    after = wob.describe_published_generation()["published_trials"][0]
    assert after["score"] == 3.5 and after["settings_source"] == "settings_file"   # it was read
    assert after == {**before, "score": 3.5,
                     "settings_record_sha256": _sha(_settings(root, gid)[0])}
    j["trials"][0].update({k: "forged" for k in facts})
    _rehash(root, gid, json.dumps(j).encode())
    after = wob.describe_published_generation()["published_trials"][0]
    assert "unknown fields" in _unproven(after)         # the writer never puts them there
    assert all(after[k] == before[k] for k in facts if not k.startswith("settings_"))


@pytest.mark.parametrize("change, why", [
    (lambda j: j.update(sidecar_sha256="0" * 64), "another generation"),
    (lambda j: j.update(artifact_sha256="0" * 64), "another generation"),
    (lambda j: j.update(generation_id="gen-x"), "another generation"),
    (lambda j: j.update(schema="v9"), "schema"),
    (lambda j: j.pop("trials"), "trials"),
    (lambda j: j["trials"][0].pop("sessions"), "sessions"),
    (lambda j: j["trials"][0].update(trial_number="7"), "trial_number"),
    (lambda j: j["trials"][0].update(forward_threshold="x"), "forward_threshold"),
    (lambda j: j["trials"][0].update(settings_study_problems=None), "unknown fields"),   # s285a: gone
    (lambda j: j["trials"][0].update(window_size=99), "no entry"),
    (lambda j: j["trials"][0].update(row_trial_number=9), "no entry"),
], ids=["sidecar", "artifact", "id", "schema", "no_trials", "no_sessions", "bad_number",
        "bad_threshold", "bad_warning", "window", "ordinal"])
def test_settings_file_that_does_not_fit_its_generation_is_not_used(root, change, why):
    c = root.run([(A, 8)])
    gid = c["published_generation_id"]
    j = json.loads(_settings(root, gid)[0].read_text())
    change(j)
    _rehash(root, gid, json.dumps(j).encode())
    entry = wob.describe_published_generation()["published_trials"][0]
    assert why in entry["settings_file_problem"] and why in _unproven(entry)
    describes(entry, A, settings_record_sha256=None, sessions=None)         # the row facts stay


def _boom(*a, **k):
    raise RuntimeError("injected death")


def test_settings_file_is_written_before_the_coverage_row(root):
    """Break 3: nothing that can fail stands between the publication and the settings file."""
    import database_system
    with root.mp.context() as m:
        m.setattr(database_system.DistributedPRNGDatabase, "record_certified_coverage", _boom)
        with pytest.raises(RuntimeError, match="injected death"):
            root.run([(A, 12)])
    entry = wob.describe_published_generation()["published_trials"][0]
    describes(entry, A, settings_source="settings_file", trial_number=0, **thresholds(A))


def test_death_before_the_settings_file_reads_unavailable(root):
    """Break 3: Step 1 dies between the publication and the settings file. s285a: no settings file
    and no checkpoint run id, so "unavailable"; the row facts stay."""
    with root.mp.context() as m:
        m.setattr(wif, "_b123_record_published_trials", _boom)
        with pytest.raises(RuntimeError, match="injected death"):
            root.run([(A, 12)])
    gid = root.current.name.split("--")[0]
    assert not _settings(root, gid)[0].exists()
    c = root.run([(B, 0)])                           # another study, finds nothing
    describes(c, A, counts=(24, 36, 12), optimization_score=None, sessions=None)
    assert "executed_thresholds" not in c
    t = c["published_trials"][0]
    describes(t, A, counts=(24, 36, 12), sessions=None, settings_file_problem="no settings file")
    assert NOT_SEARCHED in _unproven(t)


def test_a_failed_settings_write_reads_unavailable(root):
    """s285a: was "is recovered from the study". Attack s273a A1 to A3 went through that branch."""
    with root.mp.context() as m:
        m.setattr(wob, "write_published_trials_record", _refuse)
        c = root.run([(A, 12)])
    assert listed(c) == [(12, 12)] and c["this_run_contributed_survivors"] is True
    assert NOT_SEARCHED in _unproven(c["published_trials"][0]) and c["settings_file_write_error"]


def test_recovery_never_uses_a_trial_that_ran_after_the_publication(root):
    """Same settings, row ordinal and seed range, but in a later study."""
    c = root.run([(A, 4)])
    _lose(root, c["published_generation_id"])
    _drop_study(root)
    c = root.run([(A, 4, {"first_seed": 500})])
    assert [(t["settings_source"], t["study_name"]) for t in c["published_trials"]] == [
        ("settings_file", root.studies[1]), ("unavailable", None)]


def test_without_a_settings_file_no_study_is_opened(root):
    """s285a (owner, 2026-12-11 12:11): no resemblance search of any kind remains. The reader
    opens no study when there is no settings file, whatever lies in optuna_studies/."""
    c = root.run([(A, 4)])
    _lose(root, c["published_generation_id"])
    (root.tmp / "optuna_studies" / "aaa_broken.db").write_bytes(b"not a database" * 99)
    c = root.run([(B, 0)])
    assert c["status"] == "complete"
    with root.mp.context() as m:
        m.setattr(wob, "read_study_snapshot", _boom)
        m.setattr(optuna, "load_study", _boom)
        entry = wob.describe_published_generation()["published_trials"][0]
    assert NOT_SEARCHED in _unproven(entry) and "aaa_broken" not in _unproven(entry)


def test_settings_write_is_atomic_and_synced(root):
    with root.mp.context() as m:
        synced, real = [], rf._write_and_fsync_bytes
        m.setattr(rf, "_write_and_fsync_bytes", lambda p, d: (synced.append(p.name), real(p, d))[1])
        c = root.run([(A, 8)])
    path, sha = _settings(root, c["published_generation_id"])
    assert sum(n.startswith("gen-") for n in synced) == 2
    assert [f.name for f in (*path.parent.iterdir(), *sha.parent.iterdir())] == [path.name, sha.name]
    before = path.read_bytes(), sha.read_bytes()
    with root.mp.context() as m:
        def no(*a):
            raise OSError("no")
        m.setattr(Path, "rename", no)
        with pytest.raises(OSError):
            _rejoin(root, [])
    assert (path.read_bytes(), sha.read_bytes()) == before


def test_unreadable_generation_after_publication_is_stated_not_raised(root):
    """The last guard: whatever goes wrong while describing, the config is still written."""
    with root.mp.context() as m:
        m.setattr(wob, "_b123_row_groups", _boom)
        c = root.run([(A, 8)])
    assert c["status"] == "complete" and (root.tmp / "train_history.json").is_file()
    assert "injected death" in c["published_generation_error"]
    assert c["window_fields_describe"] == "best_trial_of_run_published_generation_unreadable"
    assert c["this_run_contributed_survivors"] is None and c["published_trials"] == []


# ------------------------------------------------------------- "newest" = LAST PUBLISHED
def test_newest_is_the_last_published_not_the_last_run(root):
    """Trial 0 is checkpointed but not published; trial 1 publishes; a third run then publishes
    trial 0's rows from the checkpoint. Trial 0 is the newest: the owner ruled "last published"
    (2026-12-10 08:57); a run is not on the record until it is published."""
    with root.mp.context() as m:
        m.setattr(wif, "_flush_run_id", lambda: "crashed_run")
        m.setattr(rf, "finalize_run", _refuse)
        with pytest.raises(rf.PublicationError):
            root.run([(A, 8)])
    with root.mp.context() as m:
        m.setattr(wif, "_flush_run_id", lambda: "second_run")
        root.run([(B, 3)], resume=root.studies[0])
    c = root.run([(C, 0)], resume=root.studies[0], resume_checkpoint="crashed_run")
    assert [(t["trial_number"], t["window_size"]) for t in c["published_trials"]] == [
        (0, 12), (1, 39)]
    describes(c, A)
    started = [t["trial_started_at"] for t in c["published_trials"]]
    assert started[0] < started[1]                   # what "last run" would sort by


def test_a_queued_trial_that_never_ran_is_not_the_latest(root):
    root.run([(A, 8)])
    name = root.studies[0]
    real = optuna.Study.optimize

    def then_queue_one(study, *a, **k):
        real(study, *a, **k)
        study.enqueue_trial(C)
    with root.mp.context() as m:
        m.setattr(optuna.Study, "optimize", then_queue_one)
        c = root.run([(B, 0)], resume=name)
    assert (c["latest_trial"]["trial_number"], c["latest_trial"]["state"]) == (1, "COMPLETE")


# ------------------------------------------------- which trial the rows belong to (s193b)
A2 = {**A, "forward_threshold": 0.31, "reverse_threshold": 0.33}      # A's window, other thresholds


def _entry():
    return wob.describe_published_generation()["published_trials"][0]


def _lose(root, gid):
    """No settings file and no record of its sha256, as before the writer ran. (A digest without
    its file is damage: test_s248_a_digest_without_its_file_is_damage.)"""
    for p in _settings(root, gid):
        p.unlink(missing_ok=True)


def _lose_file(root):
    _lose(root, root.current.name.split("--")[0])


def _checkpoint_only(root, trials, run_id="crashed", **kw):
    """The trials run and are checkpointed, but the publication fails."""
    with root.mp.context() as m:
        if root.legacy_checkpoint:
            m.setattr(wif, "_flush_run_id", lambda: run_id)
        else:
            m.setenv("PRNG_CHECKPOINT_RUN_ID", run_id)
        m.setattr(rf, "finalize_run", _refuse)
        with pytest.raises(rf.PublicationError):
            root.run(trials, **kw)


def _assert_cross_study_refusal(root, trials, *, resume, resume_checkpoint):
    # B160 and the owner's 2026-12-15 20:53 ruling require a refusal
    # before the objective or any checkpoint, study or publication write.
    def snapshot():
        # [B123 d4, s409a] checkpoint.lock is the lock's own file, not checkpoint data: compared
        # by its inode only (still there, not replaced), never opened (closing an fd of it drops
        # a POSIX lock of this process; owner 2026-12-18 O1). The refused run takes the folder's
        # lock before B160's wall refuses it, and taking writes the holder record there.
        def fingerprint(p):
            if p.name == "checkpoint.lock":
                return ("lock", p.stat().st_ino)
            return _sha(p)
        return {p.relative_to(root.tmp): fingerprint(p) for p in root.tmp.rglob("*")
                if p.is_file()}

    before = snapshot()
    ordinals = root.ordinals.copy()
    with pytest.raises(wob.CheckpointStudyBindingRefusal,
                       match="has no binding to checkpoint run") as error:
        root.run(trials, resume=resume, resume_checkpoint=resume_checkpoint)
    assert resume in str(error.value)
    assert root.ordinals == ordinals
    assert snapshot() == before


def _check_modern_refusal_for_legacy_collision(root):
    """Exercise B160's cross-study wall before probing legacy row attribution."""
    tmp = root.tmp / "modern-cross-study"
    (tmp / "optuna_studies").mkdir(parents=True)
    with root.mp.context() as m:
        m.chdir(tmp)
        m.setenv("PRNG_CHECKPOINT_ROOT", str(tmp / "ckpt"))
        m.setattr(wob, "_OPTUNA_STORAGE_BASE", str(tmp))
        modern = Root(tmp, root.mp)
        modern.legacy_checkpoint = False
        _checkpoint_only(modern, [(A2, 8)])
        optuna.create_study(study_name="rival", storage=f"sqlite:///{tmp}/optuna_studies/rival.db")
        _assert_cross_study_refusal(modern, [(C, 0)], resume="rival",
                                    resume_checkpoint="crashed")


@pytest.mark.parametrize("own_bidi", [0, 5])
def test_checkpointed_rows_are_not_given_to_the_resuming_studys_own_trial(root, own_bidi):
    root.legacy_checkpoint = False
    _checkpoint_only(root, [(A2, 8)])
    _checkpoint_only(root, [(A, own_bidi)], run_id="other")
    _assert_cross_study_refusal(root, [(C, 0)], resume=root.studies[-1], resume_checkpoint="crashed")


def test_equal_counts_in_two_studies_are_told_apart_by_the_checkpoint(root):
    root.legacy_checkpoint = False
    _checkpoint_only(root, [(A2, 8)])
    _checkpoint_only(root, [(A, 8)], run_id="other")
    _assert_cross_study_refusal(root, [(C, 0)], resume=root.studies[-1], resume_checkpoint="crashed")


def test_one_checkpoint_id_used_by_two_runs_is_not_guessed_at(root):
    root.legacy_checkpoint = False
    _checkpoint_only(root, [(A2, 8)])
    _checkpoint_only(root, [(A, 8)])
    ids = sorted(p.name for p in (root.tmp / "ckpt" / ".s172_checkpoint").glob("crashed--step1_*"))
    assert len(ids) == 2
    before = root.ordinals.copy()
    with pytest.raises(wif.CheckpointResumeError, match="multiple unfinished checkpoints") as error:
        root.run([(C, 0)], resume=root.studies[-1], resume_checkpoint="crashed")
    assert all(run_id in str(error.value) for run_id in ids)
    assert root.ordinals == before


def test_writer_takes_no_unproven_trial_while_a_study_is_unreadable(root):
    root.legacy_checkpoint = False
    _checkpoint_only(root, [(A2, 8)])
    (root.tmp / "optuna_studies" / f"{root.studies[0]}.db").write_bytes(b"not a database" * 99)
    _checkpoint_only(root, [(A, 8)], run_id="other")
    _assert_cross_study_refusal(root, [(C, 2)], resume=root.studies[-1], resume_checkpoint="crashed")


@pytest.mark.parametrize("both", [False, True])
def test_counts_are_stored_when_a_real_route_builds_the_rows(root, both):
    """The route's own builder appends the rows and flushes them away before it returns."""
    trial = (A, 4, {"builder": True, **({"variable": 3} if both else {})})
    root.run([trial, (B, 0, {"builder": True})], test_both_modes=both)
    t = _rejoin(root, [])                          # s285a: by the checkpoint id, not by resemblance
    describes(t, A, counts=(8, 12, 7 if both else 4), settings_source="settings_file", **thresholds(A))
    name = root.studies[0]
    stored = [x.user_attrs[wob.STEP1_RUN_RECORD_ATTR]["mode_counts"] for x in optuna.load_study(
        study_name=name, storage=f"sqlite:///{root.tmp}/optuna_studies/{name}.db").trials]
    constant = dict(forward_count=8, reverse_count=12, bidirectional_count=4)
    variable = dict(forward_count=6, reverse_count=9, bidirectional_count=3)
    assert stored == [{"constant": constant, **({"variable": variable} if both else {})}, {}]


def test_counts_stay_per_trial_when_the_flush_leaves_rows_in_memory(root):
    with root.mp.context() as m:
        m.setattr(wif, "_FLUSH_CLEAR_IN_MEMORY", False)
        c = root.run([(A, 5), (B, 3)])
    for t, p in zip(c["published_trials"], (B, A)):
        describes(t, p, settings_source="settings_file", **thresholds(p))


@pytest.mark.parametrize("gone", ["variable", "constant"])
def test_a_skip_mode_without_rows_left_does_not_hide_the_trial(root, gone):
    """A default run tries both skip modes and a seed keeps one row, so one mode can lose all its
    rows. The counts of the mode that is left still name the trial, and only that trial."""
    kept = {"variable": "constant", "constant": "variable"}[gone]
    decoy = (A, 5, {"variable": 6}) if kept == "constant" else (A, 6, {"variable": 5})
    _checkpoint_only(root, [decoy], run_id="x", test_both_modes=True)
    c = root.run([(A2, 6, {"variable": 6, "same_seeds": gone})], test_both_modes=True)
    assert c["published_trials"][0]["rows_by_skip_mode"] == {kept: 6}
    describes(c["published_trials"][0], A2, settings_source="settings_file", **thresholds(A2))
    describes(_rejoin(root, []), A2, settings_source="settings_file", **thresholds(A2))


def test_counts_are_compared_as_the_rows_store_them(root):
    """The generation stores counts as float32: 2**24 + 1 is read back as 2**24."""
    root.run([(A, 4, {"forward": 2 ** 24 + 1})])
    describes(_rejoin(root, []), A, settings_source="settings_file", **thresholds(A))


def _malformed_study(root, *bad, window_size=13):
    """Study "other": one finished trial per malformed record, each with another window than A's
    (None: no window stored at all, so nothing proves that the trial is unrelated)."""
    st = optuna.create_study(study_name="other",
                             storage=f"sqlite:///{root.tmp}/optuna_studies/other.db")
    for record in bad:
        t = st.ask()
        if window_size is not None:
            t.suggest_int("window_size", window_size, window_size)
            t.set_user_attr("result_dict", {"config": {"window_size": window_size}})
        t.set_user_attr(wob.STEP1_RUN_RECORD_ATTR, record)
        st.tell(t, 1.0)


# ------------------------------------------------- order inside one generation (s193b)
def _counts_never_stored(root, trials, **kw):
    """The rows reach the checkpoint, the counts never reach the study, nothing is published."""
    real = optuna.trial.Trial.set_user_attr

    def attr(trial, key, value):
        if not (key == wob.STEP1_RUN_RECORD_ATTR and "mode_counts" in value):
            real(trial, key, value)
    with root.mp.context() as m:
        m.setattr(optuna.trial.Trial, "set_user_attr", attr)
        _checkpoint_only(root, trials, **kw)


def _set_trial(root, study, number, **columns):
    """Change columns of one stored trial, as a killed process would have left them."""
    with sqlite3.connect(root.tmp / "optuna_studies" / f"{study}.db") as con:
        for column, value in columns.items():
            con.execute(f"UPDATE trials SET {column} = ? WHERE number = ?", (value, number))


@pytest.mark.parametrize("rival", [False, True], ids=["alone", "look_alike"])
def test_a_trial_without_stored_counts_makes_a_match_unproven(root, rival):
    """Break 6, through the writer and through recovery: the rows' own trial has no counts."""
    if rival:
        _checkpoint_only(root, [(A2, 8)], run_id="other")
    _counts_never_stored(root, [(A, 8)])
    own = root.studies[-1]
    c = root.run([(C, 0)], resume=own, resume_checkpoint="crashed")
    for t in (c["published_trials"][0], _entry()):
        assert (t["settings_source"], t["study_name"], t["forward_threshold"]) == (
            "unavailable", None, None)
        assert f"{own} trial 0: {NAMES} names these rows but has no stored" in t["settings_unavailable_reason"]
        assert _found(0) in t["settings_unavailable_reason"]   # the rival: other checkpoint
    _lose_file(root)
    assert NOT_SEARCHED in _unproven(_entry())


def test_a_trial_killed_after_its_counts_were_stored_is_a_doubt_too(root):
    root.legacy_checkpoint = False
    _checkpoint_only(root, [(A2, 8)], run_id="other")
    _checkpoint_only(root, [(A, 8)])
    killed = root.studies[-1]
    _set_trial(root, killed, 0, state="RUNNING", datetime_complete=None)
    _delete_result(root, killed)            # Optuna's own result comes after the counts
    _assert_cross_study_refusal(root, [(C, 0)], resume=root.studies[0], resume_checkpoint="crashed")


@pytest.mark.parametrize("state", ["RUNNING", "FAIL"])
def test_the_state_a_kill_or_an_error_leaves_is_a_doubt(root, state):
    root.legacy_checkpoint = False
    _checkpoint_only(root, [(A2, 8)], run_id="other")
    _counts_never_stored(root, [(A, 8)])
    dead = root.studies[-1]
    _set_trial(root, dead, 0, state=state,
               **({"datetime_complete": None} if state == "RUNNING" else {}))
    _delete_result(root, dead)
    _assert_cross_study_refusal(root, [(C, 0)], resume=root.studies[0], resume_checkpoint="crashed")


def test_a_doubt_in_the_look_alikes_own_study_counts(root):
    """Mutant Y8 (s212a): the look-alike that finished and the rows' own trial share one study."""
    _checkpoint_only(root, [(A2, 8)], run_id="other")
    study = root.studies[0]
    _counts_never_stored(root, [(A, 8)], resume=study)
    t = root.run([(C, 0)], resume=study, resume_checkpoint="crashed")["published_trials"][0]
    assert (t["settings_source"], t["forward_threshold"]) == ("unavailable", None)
    assert f"{study} trial 1: {NAMES} names these rows but has no stored" in t["settings_unavailable_reason"]


@pytest.fixture
def zone():
    """Set this process's time zone; the old one comes back afterwards."""
    old = os.environ.get("TZ")

    def to(name):
        os.environ["TZ"] = name
        time.tzset()
    yield to
    os.environ.pop("TZ") if old is None else os.environ.__setitem__("TZ", old)
    time.tzset()


UTC, WEST = "UTC", "America/Los_Angeles"


@pytest.mark.parametrize("ran, read", [(UTC, WEST), (WEST, UTC), (WEST, WEST)])
def test_a_killed_run_in_another_time_zone_is_still_a_doubt(root, zone, ran, read):
    root.legacy_checkpoint = False
    zone(read)
    _checkpoint_only(root, [(A2, 8)], run_id="other")
    zone(ran)
    _counts_never_stored(root, [(A, 8)])
    zone(read)
    _assert_cross_study_refusal(root, [(C, 0)], resume=root.studies[0], resume_checkpoint="crashed")


def test_order_inside_a_generation_comes_from_the_rows(root):
    root.legacy_checkpoint = False
    _checkpoint_only(root, [(C, 0), (C, 0), (A, 8)])
    root.run([(C, 0)])
    _assert_cross_study_refusal(root, [(B, 3, {"first_seed": 500})], resume=root.studies[-1], resume_checkpoint="crashed")


def test_order_inside_a_generation_comes_from_the_rows_on_a_legacy_checkpoint(root):
    """Not from the Optuna number: it means nothing across studies, may be unknown, and comes
    from a side file."""
    _checkpoint_only(root, [(C, 0), (C, 0), (A, 8)])
    root.run([(C, 0)])
    c = root.run([(B, 3, {"first_seed": 500})], resume=root.studies[-1],
                 resume_checkpoint="crashed")
    assert [(t["window_size"], t["trial_number"]) for t in c["published_trials"]] == [
        (39, 1), (12, 2)]
    gid = c["published_generation_id"]
    j = json.loads(_settings(root, gid)[0].read_text())
    next(t for t in j["trials"] if t["window_size"] == 12)["trial_number"] = 41
    _rehash(root, gid, json.dumps(j).encode())
    c = root.run([(C, 0)])
    assert [(t["window_size"], t["trial_number"]) for t in c["published_trials"]] == [
        (39, 1), (12, 41)]
    describes(c, B)
    _lose(root, gid)                               # s285a: both unavailable, order kept
    assert [(t["window_size"], t["trial_number"]) for t in
            wob.describe_published_generation()["published_trials"]] == [(39, None), (12, None)]


# ------------------------------------------------- settings-file checks nothing covered (s193b)
def test_an_empty_sha256_record_is_not_accepted(root):
    root.run([(A, 8)])
    _settings(root, root.current.name.split("--")[0])[1].write_bytes(b"")
    t = _entry()
    assert "nothing" in t["settings_file_problem"] and "nothing" in _unproven(t)


def test_the_parsed_settings_are_the_hashed_bytes(root):
    """The file is replaced as soon as it has been read once."""
    root.run([(A, 8)])
    path, _ = _settings(root, root.current.name.split("--")[0])
    j = json.loads(path.read_text())
    j["trials"][0]["forward_threshold"] = 0.99
    real = Path.read_bytes

    def swap(p):
        data = real(p)
        if p.name == path.name:
            path.write_text(json.dumps(j))
        return data
    with root.mp.context() as m:
        m.setattr(Path, "read_bytes", swap)
        describes(_entry(), A, settings_source="settings_file", **thresholds(A))


def test_two_entries_for_the_same_rows_are_not_accepted(root):
    root.run([(A, 8)])
    gid = root.current.name.split("--")[0]
    j = json.loads(_settings(root, gid)[0].read_text())
    j["trials"].append({**j["trials"][0], "forward_threshold": 0.99})
    _rehash(root, gid, json.dumps(j).encode())
    t = _entry()
    assert "2 entries" in t["settings_file_problem"] and "2 entries" in _unproven(t)


# ================================================= Team Beta review R1 (s236a)
def _as_main_would(root, trials, publish=False, **kw):
    """The code before B123: the same run, but no run record is ever stored, and (s313a) the
    study is never marked as one whose trials store run records: main writes neither."""
    real = optuna.trial.Trial.set_user_attr
    real_study = optuna.study.Study.set_user_attr
    with root.mp.context() as m:
        m.setattr(optuna.trial.Trial, "set_user_attr", lambda t, k, v: (
            None if k == wob.STEP1_RUN_RECORD_ATTR else real(t, k, v)))
        m.setattr(optuna.study.Study, "set_user_attr", lambda st, k, v: (
            None if k == wob.STEP1_RUN_RECORDS_FROM_ATTR else real_study(st, k, v)))
        # s326a: nor a binding of its row numbers to its run in the checkpoint folder
        m.setattr(wif, "_b123_bind_row_number", lambda *a, **k: None)
        root.run(trials, **kw) if publish else _checkpoint_only(root, trials, **kw)


def _edit_record(root, study, change, number=0, seal=True):
    """Apply `change` to one trial's stored run record. `seal`: the record's own sha256 is made to
    fit again (a wrong write), so that the checks behind it are tested and not only the sha256."""
    with sqlite3.connect(root.tmp / "optuna_studies" / f"{study}.db") as con:
        rid, raw = con.execute(
            "SELECT a.trial_user_attribute_id, a.value_json FROM trial_user_attributes a "
            "JOIN trials t USING (trial_id) WHERE a.key = ? AND t.number = ?",
            (wob.STEP1_RUN_RECORD_ATTR, number)).fetchone()
        rec = json.loads(raw)
        rec = change(rec) or rec
        if seal and isinstance(rec, dict) and "record_sha256" in rec:
            rec = wob._b123_sealed(rec)
        con.execute("UPDATE trial_user_attributes SET value_json = ? WHERE "
                    "trial_user_attribute_id = ?", (json.dumps(rec), rid))


# s285a (owner, 2026-12-11 12:11): no settings file and no checkpoint run id = "unavailable"
NOT_SEARCHED = "no checkpoint run id is known: the studies are not searched"
NAMES = "its run record"            # how a doubt in the checkpoint lookup begins


def _found(n):
    """The reason text of a checkpoint lookup that found `n` whole records naming the rows."""
    return f"in the studies on disk: {n}"


def _unproven(t):
    assert (t["settings_source"], t["trial_number"], t["study_name"], t["score"], t["sessions"],
            t["forward_threshold"], t["reverse_threshold"]) == ("unavailable",) + (None,) * 6
    return t["settings_unavailable_reason"]


# ---- Q2: rows of a checkpoint that main wrote
@pytest.mark.parametrize("mixed", [False, True], ids=["own_study", "mixed_study"])
def test_q2_rows_of_mains_checkpoint_are_not_given_to_a_rival(root, mixed):
    _checkpoint_only(root, [(A2, 8, {"first_seed": 500})], run_id="other")
    rival = root.studies[-1]
    _as_main_would(root, [(A, 8)], **({"resume": rival} if mixed else {}))
    source = root.studies[-1]
    c = root.run([(C, 0)], resume=source, resume_checkpoint="crashed")
    why = _unproven(c["published_trials"][0])
    # s326a: main's run wrote no binding of its row numbers: nothing is looked up
    assert NO_BINDING in why and "studies on disk" not in why
    describes(c["published_trials"][0], A, counts=(16, 24, 8), sessions=None)   # row facts stay
    # the file records the refusal: deleting the old study later does not turn it into a guess
    if not mixed:
        _drop_study(root, -1)
    later = _entry()
    assert later == c["published_trials"][0] and later["settings_file_problem"] is None
    assert later["settings_record_sha256"] == _sha(_settings(root, c["published_generation_id"])[0])


@pytest.mark.parametrize("from_main", [False, True])
def test_q2_a_study_unreadable_for_the_writer_is_looked_up_again_by_the_checkpoint(root, from_main):
    """Once everything can be read, the rows' own trial is found; a rival never is."""
    _checkpoint_only(root, [(A2, 8, {"first_seed": 500})], run_id="other")
    (_as_main_would if from_main else _checkpoint_only)(root, [(A, 8)])
    source = root.studies[-1]
    stray = root.tmp / "optuna_studies" / "stray.db"
    stray.write_bytes(b"x")
    c = root.run([(C, 0)], resume=source, resume_checkpoint="crashed")
    if from_main:       # s326a: main wrote no binding: no lookup, so no retry either
        assert NO_BINDING in _unproven(c["published_trials"][0])
        assert "looked up again" not in c["published_trials"][0]["settings_unavailable_reason"]
        stray.unlink()
        assert NO_BINDING in _unproven(_entry())
        _drop_study(root, -1)
        assert NO_BINDING in _unproven(_entry())
        return
    assert "stray.db unreadable" in _unproven(c["published_trials"][0])
    assert "looked up again" in c["published_trials"][0]["settings_unavailable_reason"]
    stray.unlink()
    t = _entry()
    # s313a (Beta R2 Finding 2): the digest of the settings file that asked for the look-up
    # is kept, and every study file read to prove the match the only one is recorded
    gid = t["generation_id"]
    describes(t, A, settings_source="study", study_name=source,
              settings_record_sha256=_sha(_settings(root, gid)[0]), **thresholds(A))
    assert "stray.db unreadable" in t["settings_file_problem"]
    studies = root.tmp / "optuna_studies"
    assert t["settings_lookup_study_files_sha256"] == {
        p.name: _sha(p) for p in sorted(studies.glob("*.db"))} != {}


@pytest.mark.parametrize("entry", [{"reason": 7}, {"retry_checkpoint_run_id": 7}, {"window_size": 5}])
def test_q2_a_malformed_refusal_is_not_used(root, entry):
    _as_main_would(root, [(A, 8)])
    c = root.run([(C, 0)], resume=root.studies[-1], resume_checkpoint="crashed")
    gid = c["published_generation_id"]
    j = json.loads(_settings(root, gid)[0].read_text())
    j["unavailable"][0].update(entry)
    _rehash(root, gid, json.dumps(j).encode())
    t = _entry()
    assert "settings file is damaged" in _unproven(t) and t["settings_file_problem"]


@pytest.mark.parametrize("mixed", [False, True], ids=["own_study", "mixed_study"])
def test_q2_a_lost_file_is_unavailable_also_beside_a_look_alike(root, mixed):
    """s285a: was "a trial without a run record is a doubt". Without a file nothing is looked up."""
    _checkpoint_only(root, [(A2, 8, {"first_seed": 500})], run_id="other")
    _as_main_would(root, [(A, 8)], publish=True, **({"resume": root.studies[0]} if mixed else {}))
    _lose_file(root)
    assert NOT_SEARCHED in _unproven(_entry())


# ---- Q4: a run record that cannot be stored
def _failing_write(root, point):
    real = optuna.trial.Trial.set_user_attr

    def attr(trial, key, value):
        if key == wob.STEP1_RUN_RECORD_ATTR and trial.number == 0 and point == (
                "after_flush" if "mode_counts" in value else "before_sieve"):
            raise optuna.exceptions.StorageInternalError("injected")
        real(trial, key, value)
    m = root.mp.context()
    ctx = m.__enter__()
    ctx.setattr(optuna.trial.Trial, "set_user_attr", attr)
    return m


def _credit(root):
    """What S7 was given and what it decided, for the last run."""
    return [(c["requested_interval"], c["required_phases"], c["trial_states"],
             c["evidence_by_trial"]) for c in root.credit]


@pytest.fixture
def credit(root):
    from utils import step1_search_ledger as led
    real, root.credit = led.credit_decision, []
    root.mp.setattr(led, "credit_decision", lambda **k: (root.credit.append(k), real(**k))[1])
    return root


@pytest.mark.parametrize("rival", [False, True], ids=["alone", "rival"])
@pytest.mark.parametrize("point", ["control", "before_sieve", "after_flush"])
def test_q4_a_failed_run_record_write_does_not_stop_the_run(credit, point, rival, capsys):
    root = credit
    if rival:
        _checkpoint_only(root, [(A2, 8, {"first_seed": 500})], run_id="other")
        root.credit.clear()
    m = _failing_write(root, point)
    try:
        c = root.run([(A, 8), (B, 3)])
    finally:
        m.__exit__(None, None, None)
    own = root.studies[-1]
    # published, described and credited exactly as without the failure
    assert c["status"] == "complete" and root.rows_by_window() == {12: 8, 39: 3}
    assert listed(c) == [(39, 3), (12, 8)] and c["this_run_contributed_survivors"] is True
    (interval, _phases, states, evidence), = _credit(root)
    assert interval == (0, 1000) and states == {0: "COMPLETE", 1: "COMPLETE"}
    assert sorted(evidence) == [0, 1] and evidence[0] == evidence[1]
    describes(c["published_trials"][0], B, settings_source="settings_file", **thresholds(B))
    t = c["published_trials"][1]
    if point == "control":
        describes(t, A, settings_source="settings_file", study_name=own, **thresholds(A))
        return
    why = _unproven(t)
    assert f"study trial 0 (row number 1) could not be stored: StorageInternalError: injected" in why
    assert "could not be stored" in capsys.readouterr().out
    record = json.loads(_settings(root, c["published_generation_id"])[0].read_text())
    assert record["run_record_failures"] == {"1": why}
    assert _entry()["window_size"] == 39
    # and not guessed at either once the settings file is gone
    _lose_file(root)
    why = _unproven(wob.describe_published_generation()["published_trials"][1])
    assert NOT_SEARCHED in why


def test_q4_a_failure_without_published_rows_is_still_recorded(root):
    m = _failing_write(root, "after_flush")
    try:
        c = root.run([(B, 0), (A, 8)])
    finally:
        m.__exit__(None, None, None)
    record = json.loads(_settings(root, c["published_generation_id"])[0].read_text())
    assert list(record["run_record_failures"]) == ["1"] and record["unavailable"] == []
    describes(c, A)


# ---- Q5: counts after a skip mode has lost its rows
@pytest.mark.parametrize("gone", ["constant", "variable"])
def test_q5_execution_counts_when_one_mode_lost_its_rows(root, gone):
    """The trial counted 5 + 5; the constant counts are 10 and 15, the variable ones 20 and 30."""
    kept = {"variable": "constant", "constant": "variable"}[gone]
    real = _row

    def row(seed, ordinal, cfg, mode, counts, score):
        return real(seed, ordinal, cfg, mode, (20, 30, 5) if mode == "variable" else counts, score)
    with root.mp.context() as m:
        m.setattr(sys.modules[__name__], "_row", row)
        c = root.run([(A, 5, {"variable": 5, "same_seeds": gone})], test_both_modes=True)
    assert c["latest_trial"]["bidirectional_count"] == 10
    t = c["published_trials"][0]
    for e in (t, c):
        describes(e, A, counts=(10, 15, 10))
    # exact retained counts keep their own fields
    assert (t["rows_in_published_generation"], t["rows_by_skip_mode"]) == (5, {kept: 5})
    assert (t["counts_source"], t["counts_unavailable_reason"]) == ("trial_record", None)
    describes(_rejoin(root, []), A, counts=(10, 15, 10), settings_source="settings_file")
    _lose_file(root)
    # nothing proven is left: what the rows still say is kept, the rest is null, never a part
    t = _entry()
    describes(t, A, counts=((10, 15, None) if kept == "constant" else (None, None, None)),
              settings_source="unavailable", counts_source="unavailable", sessions=None)
    assert f"skip mode {gone}" in t["counts_unavailable_reason"]
    assert t["rows_by_skip_mode"] == {kept: 5}


def test_q5_complete_rows_need_no_trial_record(root):
    c = root.run([(A, 9, {"variable": 2})], test_both_modes=True)
    _lose_file(root)
    _drop_study(root)
    describes(_entry(), A, counts=(18, 27, 11), settings_source="unavailable", sessions=None,
              counts_source="published_rows", counts_unavailable_reason=None)
    assert c["published_trials"][0]["counts_source"] == "published_rows"


def test_q5_a_mode_without_survivors_is_not_taken_for_zero_without_proof(root):
    c = root.run([(A, 9)], test_both_modes=True)
    describes(c, A, counts=(18, 27, 9))
    assert c["published_trials"][0]["counts_source"] == "trial_record"
    _lose_file(root)
    _drop_study(root)
    describes(_entry(), A, counts=(18, 27, None), counts_source="unavailable", sessions=None)


def test_q5_impossible_trial_totals_are_not_used(root):
    c = root.run([(A, 6, {"variable": 6, "same_seeds": "constant"})], test_both_modes=True)
    gid = c["published_generation_id"]
    j = json.loads(_settings(root, gid)[0].read_text())
    j["trials"][0]["execution_counts"]["bidirectional_count"] = 5       # fewer than the rows' 6
    _rehash(root, gid, json.dumps(j).encode())
    describes(_entry(), A, counts=(None, None, None), counts_source="unavailable")


# ---- Q7: the standalone --config-file reader
def _reuse(root, config):
    """run_with_config on `config`, stopped at the sieve call: what the sieve would be given."""
    seen = {}

    class Stop(Exception):
        pass

    class Coord:
        def __init__(self, *a, **k):
            seen["coordinator"] = True

    def stop(**k):
        seen.update(k)
        raise Stop
    path = root.tmp / "reuse.json"
    path.write_text(json.dumps(config))
    root.seen = seen
    with root.mp.context() as m:
        m.setattr(wo, "MultiGPUCoordinator", Coord)
        m.setattr(wo, "COORDINATOR_AVAILABLE", True)
        m.setattr(wif, "run_bidirectional_test", stop)
        with pytest.raises(Stop):
            wo.run_with_config(
                config_file=str(path), lottery_file=root.lottery, max_seeds=1000, iterations=1,
                output_survivors=str(root.tmp / "mine.json"), output_train=str(root.tmp / "t.json"),
                output_holdout=str(root.tmp / "h.json"))
    return seen


def test_q7_the_reader_replays_the_recorded_thresholds(root):
    c = root.run([(B, 8)])
    seen = _reuse(root, c)
    assert (seen["forward_threshold"], seen["reverse_threshold"]) == (0.66, 0.68)
    assert {k: getattr(seen["config"], k) for k in thresholds(B)} == thresholds(B)
    assert seen["config"].sessions == c["sessions"] and seen["config"].description()
    # 0.0 is a threshold, and one written into the config by hand comes first
    c["executed_thresholds"]["forward_threshold"] = 0.0
    assert _reuse(root, c)["forward_threshold"] == 0.0
    assert _reuse(root, {**c, "forward_threshold": 0.7})["forward_threshold"] == 0.7


def test_q7_unavailable_settings_are_refused_before_a_coordinator_exists(root):
    _checkpoint_only(root, [(A2, 8)], run_id="other")
    _as_main_would(root, [(A, 8)])
    c = root.run([(C, 0)], resume=root.studies[-1], resume_checkpoint="crashed")
    assert c["sessions"] is None and "executed_thresholds" not in c     # the file stays truthful
    with pytest.raises(wo.IncompletePublishedSettingsError) as e:
        _reuse(root, c)
    assert root.seen == {}
    for text in ("reuse.json", "sessions", "executed forward_threshold",
                 "executed reverse_threshold", NO_BINDING, "Nothing was started"):   # s326a: main wrote no binding
        assert text in str(e.value)
    # completed by hand, as the text says
    seen = _reuse(root, {**c, "sessions": ["midday"], **thresholds(A)})
    assert (seen["config"].sessions, seen["forward_threshold"]) == (["midday"], 0.50)


@pytest.mark.parametrize("change, named", [
    ({"sessions": []}, "sessions"), ({"sessions": "midday"}, "sessions"),
    ({"window_size": None}, "window_size"),
    ({"executed_thresholds": None}, "executed_thresholds record is damaged"),       # s285a
    ({"executed_thresholds": {"forward_threshold": 0.5, "source": "newest_published_trial",
                              "resolver": wo._B123_EXECUTED_RESOLVER}}, "executed reverse_threshold"),
    ({"executed_thresholds": {"forward_threshold": True, "reverse_threshold": 0.5}},
     "executed_thresholds record is damaged")])
def test_q7_any_missing_setting_is_named(root, change, named):
    c = root.run([(A, 8)])
    with pytest.raises(wo.IncompletePublishedSettingsError, match=named):
        _reuse(root, {**c, **change})
    assert root.seen == {}


def test_q7_a_config_without_a_threshold_record_is_read_as_before(root):
    """A config without the B123 fields and without executed_thresholds: the governed defaults of
    S178 D-4. (s285a: one WITH an executed_thresholds record is point 6, tests below.)"""
    plain = {"window_size": 12, "offset": 3}
    seen, bounds = _reuse(root, plain), wo.SearchBounds.from_config()
    assert (seen["forward_threshold"], seen["reverse_threshold"]) == (
        bounds.default_forward_threshold, bounds.default_reverse_threshold)
    assert seen["config"].sessions == ["midday", "evening"]


# ---- Q3: the offset changes during a trial
def _shift_times(root, study, start, complete, started, finished, offsets):
    """Los Angeles, 2026-11-01: 01:59 PDT is followed by 01:00 PST (09:00 UTC)."""
    _set_trial(root, study, 0, datetime_start=start, datetime_complete=complete)
    _edit_record(root, study, lambda r: r.update(
        started_at_utc=started, finished_at_utc=finished,
        utc_offset_seconds=offsets[0] * 3600, finished_utc_offset_seconds=offsets[1] * 3600))


@pytest.mark.parametrize("made, expected", [("08:50", "doubt"), ("09:05", "doubt"), ("09:15", "hit")])
def test_q3_fall_back_during_a_trial(root, made, expected):
    """Start 01:55 PDT = 08:55 UTC, end 01:10 PST = 09:10 UTC. One offset for both would put the
    end at 08:10 UTC, before the start, and admit the trial for a generation of 08:50."""
    root.run([(A, 8)])
    study = root.studies[0]
    _shift_times(root, study, "2026-11-01 01:55:00.000000", "2026-11-01 01:10:00.000000",
                 "2026-11-01T08:55:01+00:00", "2026-11-01T09:09:59+00:00", (-7, -8))
    group, = wob._b123_row_groups()[2]
    at = datetime.fromisoformat(f"2026-11-01T{made}:00+00:00")
    trial, = wob.read_study_snapshot(root.tmp / "optuna_studies" / f"{study}.db")[2]
    identity = trial.user_attrs[wob.STEP1_RUN_RECORD_ATTR]["run_identity"]       # s326a
    assert (wob._b123_judge(group, trial, {}, at, wif._flush_run_id(), identity)
            or (None,))[0] == expected


def test_q3_both_events_are_recorded_in_utc(root, zone):
    zone(WEST)
    before = datetime.now(timezone.utc)
    root.run([(A, 8)])
    trial, = wob.read_study_snapshot(
        root.tmp / "optuna_studies" / f"{root.studies[0]}.db")[2]
    r = trial.user_attrs[wob.STEP1_RUN_RECORD_ATTR]
    started, finished = (datetime.fromisoformat(r[k]) for k in ("started_at_utc", "finished_at_utc"))
    assert before <= started <= finished <= datetime.now(timezone.utc)
    here = int(datetime.now().astimezone().utcoffset().total_seconds())
    assert r["utc_offset_seconds"] == r["finished_utc_offset_seconds"] == here != 0


@pytest.mark.parametrize("event, named", [("start", "its start is not the trial's"),
                                          ("end", "the trial ends before its record does")])
def test_q3_one_time_after_the_publication_is_enough_to_refuse(root, event, named):
    """Each event is checked by the record's own UTC time too, not only by Optuna's local one."""
    root.run([(A, 8)])
    late = (datetime.now(timezone.utc) + timedelta(hours=3)).isoformat()
    _edit_record(root, root.studies[0], lambda r: r.update(
        {"started_at_utc" if event == "start" else "finished_at_utc": late}))
    assert named in _unproven(_rejoin(root, []))                    # s285a: by the checkpoint id


# ---- Q9 and Q6: a damaged record that may be the rows' own
DAMAGED_RECORD = {
    "no_offset": lambda r: r.pop("utc_offset_seconds") and None,
    "offset_text": lambda r: r.update(utc_offset_seconds="-28800"),
    "offset_huge": lambda r: r.update(utc_offset_seconds=10 ** 15),
    "offset_25_hours": lambda r: r.update(utc_offset_seconds=25 * 3600),
    "offset_nan": lambda r: r.update(finished_utc_offset_seconds=float("nan")),
    "no_start": lambda r: r.update(started_at_utc=None),
    "start_without_zone": lambda r: r.update(started_at_utc="2026-01-01T00:00:00"),
    "count_text": lambda r: r["mode_counts"]["constant"].update(forward_count="16"),
    "count_bool": lambda r: r["mode_counts"]["constant"].update(forward_count=True),
    "count_negative": lambda r: r["mode_counts"]["constant"].update(reverse_count=-1),
    "count_missing": lambda r: r["mode_counts"]["constant"].pop("reverse_count") and None,
    "count_other_total": lambda r: r["mode_counts"]["constant"].update(bidirectional_count=9),
    "counts_lost": lambda r: r.update(mode_counts={}),
    "mode_null": lambda r: r.update(mode_counts={"constant": None}),
    "mode_name": lambda r: r["mode_counts"].update(x=r["mode_counts"].pop("constant")),
    "window": lambda r: r["config"].update(window_size="12"),
    "ordinal": lambda r: r.update(record_trial_number=None),
    "list": lambda r: [r],
}


@pytest.mark.parametrize("how", list(DAMAGED_RECORD))
def test_q9_a_damaged_record_that_may_own_the_rows_blocks_a_rival(root, how):
    """s285a: restated on the checkpoint lookup (two runs given one checkpoint id)."""
    own, t = _with_a_look_alike(root, "checkpoint", lambda study: _edit_record(
        root, study, DAMAGED_RECORD[how]))
    why = _unproven(t)
    assert _found(0) in why and f"{own} trial 0: {NAMES}" in why and MORE_THAN_ONE in why   # s326a: the look-alike (another run) is a doubt, no longer a hit


def test_q9_a_record_about_nothing_known_blocks_too(root):
    _checkpoint_only(root, [(A, 8)])
    _malformed_study(root, {"half": 1}, window_size=None)
    t = root.run([(C, 0)], resume=root.studies[0], resume_checkpoint="crashed")["published_trials"][0]
    assert f"other trial 0: {NAMES} cannot be read: it does not match its own sha256" in _unproven(t)


@pytest.mark.parametrize("change", [
    {"checkpoint_run_id": 7}, {"mode_counts": 7}, {"utc_offset_seconds": None}],
    ids=["checkpoint", "counts", "offset"])
def test_q9_a_damaged_record_blocks_the_rows_of_its_checkpoint_too(root, change):
    """Two runs used one checkpoint id; the record of one of them is damaged."""
    _check_modern_refusal_for_legacy_collision(root)
    _checkpoint_only(root, [(A2, 8)])
    _checkpoint_only(root, [(A, 8)])
    _edit_record(root, root.studies[-1], lambda r: r.update(change))
    c = root.run([(C, 0)], resume=root.studies[0], resume_checkpoint="crashed")
    assert f"{root.studies[1]} trial 0: {NAMES}" in _unproven(c["published_trials"][0])


@pytest.mark.parametrize("damaged", [False, True, "resealed"], ids=["whole", "damaged", "resealed"])
def test_q9_only_a_whole_record_shows_that_a_trial_is_of_another_checkpoint(root, damaged):
    """Restated in s248a: the checkpoint id inside a damaged record is not believed.
    s285a: "resealed" (a wrong write: the sha256 fits, the counts are junk) is damaged too, by its
    own fields alone (attack s246a 2c)."""
    _checkpoint_only(root, [(A2, 8)])
    _checkpoint_only(root, [(A, 8)], run_id="other")
    if damaged:
        _edit_record(root, root.studies[-1], lambda r: r.update(mode_counts=7),
                     seal=damaged == "resealed")
    t = root.run([(C, 0)], resume=root.studies[0], resume_checkpoint="crashed")["published_trials"][0]
    if damaged:
        assert f"{root.studies[1]} trial 0: {NAMES} cannot be read" in _unproven(t)
    else:
        describes(t, A2, settings_source="settings_file", study_name=root.studies[0],
                  **thresholds(A2))


# ---- Finding 2: the sha256 of the study the settings came from
def test_f2_the_study_digest_is_kept(root):
    root.legacy_checkpoint = False
    _checkpoint_only(root, [(A, 8)])
    _checkpoint_only(root, [(B, 0)], run_id="empty")
    _assert_cross_study_refusal(root, [(C, 2)], resume=root.studies[-1], resume_checkpoint="crashed")


def test_f2_the_study_digest_is_kept_on_a_legacy_checkpoint(root):
    studies = root.tmp / "optuna_studies"
    real, read = wob.read_study_snapshot, {}

    def snapshot(db, *a):
        out = real(db, *a)
        read[Path(db).stem] = (out[0], _sha(db))
        return out
    _checkpoint_only(root, [(A, 8)])
    _checkpoint_only(root, [(B, 0)], run_id="empty")
    with root.mp.context() as m:
        m.setattr(wob, "read_study_snapshot", snapshot)
        c = root.run([(C, 2)], resume=root.studies[-1], resume_checkpoint="crashed")
    own, recovered = c["published_trials"]
    for t, name in ((own, root.studies[1]), (recovered, root.studies[0])):
        assert (t["settings_source"], t["study_name"]) == ("settings_file", name)
        assert t["settings_study_file_sha256"] == read[name][0] == read[name][1]
    record = json.loads(_settings(root, c["published_generation_id"])[0].read_text())
    assert record["lookup_study_files_sha256"] == {f"{n}.db": _sha(studies / f"{n}.db")
                                                   for n in sorted(set(root.studies))}
    c = root.run([(B, 1, {"first_seed": 700})])
    record = json.loads(_settings(root, c["published_generation_id"])[0].read_text())
    assert record["lookup_study_files_sha256"] is None                  # nothing was looked up


def test_f2_digest_and_trials_come_from_the_same_bytes(root):
    """The study file changes right after it was read: a later write is in neither of the two."""
    root.run([(A, 8)])
    db = root.tmp / "optuna_studies" / f"{root.studies[0]}.db"
    before, real = _sha(db), optuna.load_study

    def late(*a, **k):
        _set_trial(root, root.studies[0], 0, state="FAIL")
        return real(*a, **k)
    with root.mp.context() as m:
        m.setattr(optuna, "load_study", late)
        sha, _attrs, trials, _sides = wob.read_study_snapshot(db)
    assert sha == before != _sha(db) and trials[0].state.name == "COMPLETE"


def test_f2_a_file_that_keeps_changing_is_unreadable(root):
    root.run([(A, 8)])
    db, real, n = root.tmp / "optuna_studies" / f"{root.studies[0]}.db", Path.read_bytes, [0]

    def torn(p):
        n[0] += p.name == db.name
        return real(p) + (bytes([n[0]]) if p.name == db.name else b"")
    with root.mp.context() as m:                   # s285a: read directly, no lookup without an id
        m.setattr(Path, "read_bytes", torn)
        with pytest.raises(RuntimeError, match="kept changing"):
            wob.read_study_snapshot(db)
    assert n[0] == 6


# ================================================= owner ruling 2026-12-10 23:55 (s243a)
# "A damaged matching record makes the entry "unavailable". Never guess past damage."
def _with_valid_digest(root, edit):
    """Damaged before its sha256 was recorded: only the checks on the content are left."""
    path, _ = _settings(root, root.current.name.split("--")[0])
    _rehash(root, root.current.name.split("--")[0], edit(path.read_bytes()))


def _edit_entry(edit):
    def change(raw):
        j = json.loads(raw)
        edit((j["trials"] or j["unavailable"])[0])
        return json.dumps(j).encode()
    return lambda root: _with_valid_digest(root, change)


def _tip_files(root):
    return _settings(root, root.current.name.split("--")[0])


SETTINGS_DAMAGE = {
    "truncated": lambda root: DAMAGE["truncated"](_tip_files(root)[0]),
    "bad_digest": lambda root: _tip_files(root)[1].write_text("0" * 64),
    "no_digest": lambda root: _tip_files(root)[1].unlink(),
    "invalid_json": lambda root: _with_valid_digest(root, lambda b: b"{" + b),
    "a_list": lambda root: _with_valid_digest(root, lambda b: b"[" + b + b"]"),
    "wrong_type": _edit_entry(lambda e: e.update(sessions=7, reason=7)),
    "missing_field": _edit_entry(lambda e: (e.pop("sessions", 0), e.pop("reason", 0))),
}


@pytest.mark.parametrize("kind", list(SETTINGS_DAMAGE))
@pytest.mark.parametrize("wrote", ["settings", "refusal"])
def test_s243_a_damaged_settings_file_is_never_replaced_by_a_study(root, kind, wrote):
    """"refusal": the file says "unavailable" for rows of main's checkpoint, whose study is deleted;
    a look-alike with other thresholds is left. No study may even be opened."""
    if wrote == "refusal":
        _checkpoint_only(root, [(A2, 8, {"first_seed": 500})], run_id="other")
        _as_main_would(root, [(A, 8)])
        root.run([(C, 0)], resume=root.studies[-1], resume_checkpoint="crashed")
        _drop_study(root, -1)
        _unproven(_entry())
    else:
        root.run([(A, 8)])
    SETTINGS_DAMAGE[kind](root)
    with root.mp.context() as m:
        m.setattr(wob, "read_study_snapshot", _boom)
        t = _entry()
    why = _unproven(t)
    assert "settings file is damaged" in why and t["settings_file_problem"] in why
    assert "studies" not in why and t["settings_record_sha256"] is None
    c = root.run([(B, 0)])                                  # and no run is refused for it
    assert c["status"] == "complete" and c["sessions"] is None and "executed_thresholds" not in c
    assert _unproven(c["published_trials"][0]) == why


def test_s243_damage_to_one_file_leaves_the_other_generations_alone(root):
    root.run([(A, 8)])
    SETTINGS_DAMAGE["truncated"](root)
    root.run([(C, 2, {"first_seed": 500})])
    c = root.run([(B, 3, {"first_seed": 700})])
    _lose_file(root)                                        # the newest is missing: unavailable
    assert [(t["window_size"], t["settings_source"]) for t in
            wob.describe_published_generation()["published_trials"]] == [
                (39, "unavailable"), (20, "settings_file"), (12, "unavailable")]
    assert c["status"] == "complete"


@pytest.mark.parametrize("nth, source", [(1, "unavailable"), (2, "unavailable")],
                         ids=["before_the_file", "between_the_two_writes"])
def test_s243_a_writer_that_dies_between_its_two_writes_leaves_a_damaged_file(
        root, nth, source, capsys):
    """Without a digest nothing proves that the file is whole. Without a file: unavailable (s285a)."""
    real, n = rf._write_and_fsync_bytes, [0]

    def write(path, data):
        if sys._getframe(1).f_code.co_name == "write_published_trials_record":
            n[0] += 1
            if n[0] == nth:
                raise OSError("injected death")
        return real(path, data)
    with root.mp.context() as m:
        m.setattr(rf, "_write_and_fsync_bytes", write)
        c = root.run([(A, 8)])
    assert n[0] == nth and c["status"] == "complete"
    assert [p.exists() for p in _tip_files(root)] == [nth == 2, False]
    assert "NOT written completely (OSError: injected death)" in capsys.readouterr().out
    t = c["published_trials"][0]
    assert t["settings_source"] == source
    if nth == 2:
        assert "no sha256 was recorded" in _unproven(t)


NO_CHECKPOINT_SHOWN = {
    "list": lambda r: [r], "half": lambda r: {"half": 1}, "text": lambda r: "x",
    "number": lambda r: 7,
    "two_fields": lambda r: {**r, "checkpoint_run_id": None, "mode_counts": 7},
    "id_empty": lambda r: {**r, "checkpoint_run_id": "", "mode_counts": 7},
    "id_only": lambda r: {**r, "checkpoint_run_id": None},
}


@pytest.mark.parametrize("how", [*NO_CHECKPOINT_SHOWN, "null", "{}"])
def test_s243_a_record_that_does_not_show_its_checkpoint_blocks_the_rival(root, how):
    """Two runs used one checkpoint id; the rows' own record is damaged past that id."""
    _check_modern_refusal_for_legacy_collision(root)
    _checkpoint_only(root, [(A2, 8)])
    _checkpoint_only(root, [(A, 8)])
    own = root.studies[-1]
    if how not in NO_CHECKPOINT_SHOWN:
        with sqlite3.connect(root.tmp / "optuna_studies" / f"{own}.db") as con:
            con.execute("UPDATE trial_user_attributes SET value_json = ? WHERE key = ?",
                        (how, wob.STEP1_RUN_RECORD_ATTR,))
    else:
        _edit_record(root, own, NO_CHECKPOINT_SHOWN[how])
    c = root.run([(C, 0)], resume=root.studies[0], resume_checkpoint="crashed")
    why = _unproven(c["published_trials"][0])
    assert _found(0) in why and f"{own} trial 0: {NAMES}" in why and MORE_THAN_ONE in why   # s326a: the look-alike (another run) is a doubt, no longer a hit


def test_s285_a_damaged_record_in_any_study_blocks_a_checkpoint_lookup(root):
    """s285a: was "something else excludes it": its window, stored apart from its record, proved it
    unrelated. That was resemblance. Whom a damaged record names cannot be read: it blocks."""
    _checkpoint_only(root, [(A, 8)])
    _malformed_study(root, {"half": 1}, [1])
    t = root.run([(C, 0)], resume=root.studies[0], resume_checkpoint="crashed")["published_trials"][0]
    why = _unproven(t)
    assert _found(1) in why
    assert all(f"other trial {n}: {NAMES} cannot be read: it does not match its own sha256" in why for n in (0, 1))


# ---- no B123 message can stop a run
@pytest.mark.parametrize("error", [BrokenPipeError("x"), UnicodeEncodeError("ascii", "⚠", 0, 1, "x")],
                         ids=["closed_pipe", "encoding"])
@pytest.mark.parametrize("scene", ["record_write", "settings_file", "settings_write", "description"])
def test_s243_a_failing_print_does_not_stop_the_run(root, scene, error):
    import builtins
    real, refused = print, []

    def no_b123_print(*a, **k):
        if a and "[B123]" in str(a[0]):
            refused.append(a[0])
            raise error
        real(*a, **k)
    ctx = _failing_write(root, "after_flush") if scene == "record_write" else None
    try:
        with root.mp.context() as m:
            m.setattr(builtins, "print", no_b123_print)
            if scene == "settings_write":
                m.setattr(wob, "write_published_trials_record", _boom)
            if scene == "description":
                m.setattr(wob, "describe_published_generation", _boom)
            c = root.run([(A, 8)])
    finally:
        if ctx is not None:
            ctx.__exit__(None, None, None)
    said = {"record_write": "could not be stored", "settings_file": "settings file: ",
            "settings_write": "NOT written completely", "description": "could not be described"}
    assert sum(said[scene] in r for r in refused) == 1
    assert c["status"] == "complete" and root.rows_by_window() == {12: 8}
    assert (root.tmp / "train_history.json").is_file()


# ---- WATCHER's fallback evaluation and a count that is null
COUNTS = {"seed_count": 1000, "forward_count": 300, "reverse_count": 300, "bidirectional_count": 10}


@pytest.mark.parametrize("null", [("forward_count",), ("reverse_count",), ("bidirectional_count",),
                                  ("seed_count",), tuple(COUNTS)[1:]], ids="+".join)
def test_s243_a_null_count_is_not_proven_and_escalates(null):
    from agents.contexts.window_optimizer_context import WindowOptimizerContext
    ctx = WindowOptimizerContext(results={**COUNTS, **dict.fromkeys(null)})
    assert ctx.get_overall_success() == (False, 0.0)
    d = ctx.get_heuristic_decision()
    assert (d["decision"], d["suggested_params"], d["warnings"]) == (
        "escalate", None, ["counts_not_proven"]) and "not proven" in d["reasoning"]
    text = ctx.interpret_results()
    assert "not proven" in text and "rate=" not in text and ctx.get_retry_suggestions() == []
    with pytest.raises(ValueError, match="not proven"):
        ctx.to_context_dict()


def test_s243_known_and_absent_counts_are_judged_as_before():
    from agents.contexts.window_optimizer_context import WindowOptimizerContext
    ctx = WindowOptimizerContext(results=dict(COUNTS))
    assert ctx.get_unproven_counts() == [] and ctx.get_heuristic_decision()["decision"] == "proceed"
    assert "bidirectional_rate=0.0100" in ctx.interpret_results() and ctx.to_context_dict()
    for results in ({**COUNTS, "bidirectional_count": 0}, {"window_size": 12}):     # zero, absent
        ctx = WindowOptimizerContext(results=results)
        assert ctx.get_overall_success() == (False, 0.1)
        assert ctx.get_heuristic_decision()["warnings"] == ["zero_survivors"]


@pytest.mark.parametrize("llm", [False, True], ids=["heuristic", "a_model_that_says_proceed"])
def test_s243_watcher_escalates_a_null_count_when_the_manifest_is_missing(root, llm):
    """The real evaluate_results on the file that the package itself wrote; no step is started."""
    import agents.watcher_agent as W
    import requests
    from types import SimpleNamespace
    root.run([(A, 6, {"variable": 6, "same_seeds": "constant"})], test_both_modes=True)
    _lose_file(root)
    _drop_study(root)
    c = root.run([(B, 0)])
    assert c["bidirectional_count"] is None and c["status"] == "complete"
    asked = []
    yes = {"decision": "proceed", "recommended_action": "proceed", "success_condition_met": True,
           "confidence": 1.0, "checks": {"used_rates": True, "mentioned_data_source": True}}
    say = lambda *a, **k: (asked.append(a), yes)[1]                                # noqa: E731
    root.mp.setattr(requests, "post", say)
    agent = W.WatcherAgent.__new__(W.WatcherAgent)
    agent.config = W.WatcherConfig(use_llm=llm, manifests_dir=str(root.tmp / "none"))
    agent.history, agent.retry_counts = None, {}
    agent.llm_router = SimpleNamespace(evaluate_watcher_decision=say, evaluate_decision=say)
    d, _ = agent.evaluate_results(1, c, 1)
    assert (d.recommended_action, d.success_condition_met, d.parse_method) == (
        "escalate", False, "heuristic") and "not proven" in d.reasoning
    assert asked == []


# ================================================= round 3 (s248a), after attack s246a
# A study may supply settings only when every stored fact about the trial agrees. Damage proves
# nothing, also not that the damaged trial is unrelated.
def _link_to_nowhere(folder):
    folder.rename(folder.with_name(folder.name + "_moved"))
    folder.symlink_to("nowhere")


def _a_file_instead(folder):
    folder.rename(folder.with_name(folder.name + "_moved"))
    folder.write_bytes(b"junk")


LOST = {
    "file_gone": lambda p, s: p.unlink(),
    "folder_gone": lambda p, s: p.parent.rename(p.parent.with_name("moved")),
    "folder_is_a_file": lambda p, s: _a_file_instead(p.parent),
    "folder_is_a_file_and_no_digest": lambda p, s: (_a_file_instead(p.parent), s.unlink()),
    "file_is_a_dead_link_and_no_digest": lambda p, s: (p.unlink(), p.symlink_to("nowhere"),
                                                       s.unlink()),
    "folder_is_a_dead_link": lambda p, s: _link_to_nowhere(p.parent),
    "folder_is_a_dead_link_and_no_digest": lambda p, s: (_link_to_nowhere(p.parent), s.unlink()),
    "file_gone_and_digest_folder_is_a_dead_link": lambda p, s: (p.unlink(),
                                                                _link_to_nowhere(s.parent)),
}


@pytest.mark.parametrize("how", list(LOST))
def test_s248_a_digest_without_its_file_is_damage(root, how):
    """Owner, 2026-12-11 07:10: the digest proves that a file was lost."""
    root.run([(A, 8)])
    LOST[how](*_tip_files(root))
    with root.mp.context() as m:
        m.setattr(wob, "read_study_snapshot", _boom)
        why = _unproven(_entry())
    assert "settings file is damaged" in why and "studies" not in why


def test_s248_without_file_and_digest_the_entry_is_unavailable(root):
    """s285a: was "the study is used" (owner, 2026-12-11 12:11)."""
    root.run([(A, 8)])
    for p in _tip_files(root):
        p.unlink()
        p.parent.rmdir()
    with root.mp.context() as m:
        m.setattr(wob, "read_study_snapshot", _boom)
        t = _entry()
    describes(t, A, settings_file_problem="no settings file", sessions=None)
    assert NOT_SEARCHED in _unproven(t)


def _with_a_look_alike(root, lookup, change):
    """The rows' own trial (A) is damaged by `change(study)`; A2 fits the rows too. Returns the
    entry, found by checkpoint id (two runs were given one id) or without a settings file."""
    if lookup == "checkpoint":
        _check_modern_refusal_for_legacy_collision(root)
    _checkpoint_only(root, [(A2, 8)], run_id="crashed" if lookup == "checkpoint" else "other")
    if lookup == "checkpoint":
        _checkpoint_only(root, [(A, 8)])
        own = root.studies[-1]
        change(own)
        root.run([(C, 0)], resume=root.studies[0], resume_checkpoint="crashed")
    else:
        root.run([(A, 8)])
        own = root.studies[-1]
        change(own)
        _lose_file(root)
    return own, _entry()


def _refused(own, t, lookup, *named, number=0):
    """s285a: without a settings file nothing is looked up; by checkpoint id the damaged trial of
    the rows is named, with what is wrong."""
    why = _unproven(t)
    if lookup == "no_file":
        assert NOT_SEARCHED in why
    else:
        assert f"{own} trial {number}: {NAMES}" in why and all(n in why for n in named), why


LATER = "2099-01-01T00:00:00+00:00"
ONE_VALUE = {           # every one is well-formed; only the record's own sha256 can show the first five
    "ordinal": lambda r: r.update(record_trial_number=7),
    "checkpoint": lambda r: r.update(checkpoint_run_id="cra"),
    "both_modes": lambda r: r.update(test_both_modes=True),
    "later": lambda r: r.update(started_at_utc=LATER, finished_at_utc=LATER),
    "counts_gone": lambda r: [r.pop(k) for k in ("mode_counts", "finished_at_utc",
                                                 "finished_utc_offset_seconds")] and None,
    "seed_start": lambda r: r.update(seed_start=5),
    "seed_count": lambda r: r.update(seed_count=999),
    "window": lambda r: r["config"].update(skip_max=17),
    "sessions": lambda r: r["config"].update(sessions=["evening"]),
    "forward_threshold": lambda r: r["config"].update(forward_threshold=0.71),
    "count": lambda r: r["mode_counts"]["constant"].update(reverse_count=25),
}


@pytest.mark.parametrize("lookup", ["checkpoint", "no_file"])
@pytest.mark.parametrize("how", list(ONE_VALUE))
def test_s248_one_damaged_value_in_the_record_is_never_evidence(root, how, lookup):
    own, t = _with_a_look_alike(root, lookup, lambda study: _edit_record(
        root, study, ONE_VALUE[how], seal=False))
    _refused(own, t, lookup, "does not match its own sha256")


def _edit_attr(root, study, key, change, table="trial_user_attributes"):
    with sqlite3.connect(root.tmp / "optuna_studies" / f"{study}.db") as con:
        raw, = con.execute(f"SELECT value_json FROM {table} WHERE key = ?", (key,)).fetchone()
        v = json.loads(raw)
        v = change(v) or v
        con.execute(f"UPDATE {table} SET value_json = ? WHERE key = ?", (json.dumps(v), key))


def _param(name, value):
    def change(root, study):
        with sqlite3.connect(root.tmp / "optuna_studies" / f"{study}.db") as con:
            con.execute("UPDATE trial_params SET param_value = ? WHERE param_name = ?", (value, name))
    return change


def _record(change):
    return lambda root, study: _edit_record(root, study, change)


def _result(change):
    return lambda root, study: _edit_attr(root, study, "result_dict", change)


DISAGREE = {            # the record's sha256 fits in all of these
    "record_window": (_record(lambda r: r["config"].update(offset=1)), "window"),
    "record_threshold": (_record(lambda r: r["config"].update(forward_threshold=0.71)),
                         "forward_threshold is not the trial's parameter"),
    "record_sessions": (_record(lambda r: r["config"].update(sessions=["evening"])), "settings"),
    "record_seed_range": (_record(lambda r: r.update(seed_start=5)), "seed range"),
    "record_nan": (_record(lambda r: r["config"].update(reverse_threshold=float("nan"))),
                   "damaged inside"),
    "record_no_checkpoint": (_record(lambda r: r.update(checkpoint_run_id="")), "damaged inside"),
    "record_counts_null": (_record(lambda r: r.update(mode_counts=None)), "damaged inside"),
    "param_threshold": (_param("reverse_threshold", 0.31), "reverse_threshold is not the trial's"),
    "param_window": (_param("window_size", 13), "disagree about window_size"),
    "result_threshold": (_result(lambda v: v["config"].update(forward_threshold=0.31)), "settings"),
    "result_window": (_result(lambda v: v["config"].update(offset=1)), "disagree about offset"),
    "result_forward": (_result(lambda v: v.update(forward_count=99)), "totals are not the trial's"),
    "result_total": (_result(lambda v: v.update(bidirectional_count=1)), "totals are not the trial's"),
    "result_count_text": (_result(lambda v: v.update(reverse_count="24")), "unusable counts"),
    "state": (lambda root, study: _set_trial(root, study, 0, state="PRUNED"), "PRUNED"),
    "study_seed_range": (lambda root, study: _edit_attr(
        root, study, wob._STUDY_IDENTITY_ATTR, lambda v: v.update(seed_start=5),
        "study_user_attributes"), "seed range"),
}


def _delete_result(root, study):
    with sqlite3.connect(root.tmp / "optuna_studies" / f"{study}.db") as con:
        con.execute("DELETE FROM trial_user_attributes WHERE key = 'result_dict'")


DISAGREE["result_lost"] = (_delete_result, "result is lost")
DISAGREE["no_result_and_record_window"] = (lambda root, study: (       # an error ended the trial
    _delete_result(root, study), _set_trial(root, study, 0, state="FAIL"),
    DISAGREE["record_window"][0](root, study)), "its window is not the trial's")
DISAGREE["no_result_and_pruned"] = (lambda root, study: (
    _delete_result(root, study), DISAGREE["state"][0](root, study)), "has survivor counts")



def _sql(text, *args):
    def change(root, study):
        with sqlite3.connect(root.tmp / "optuna_studies" / f"{study}.db") as con:
            assert con.execute(text, args).rowcount > 0
    return change


def _trial(**columns):
    return lambda root, study: _set_trial(root, study, 0, **columns)


def _ident(change):
    return lambda root, study: _edit_attr(root, study, wob._STUDY_IDENTITY_ATTR, change,
                                          "study_user_attributes")


_NO_SCORE, _NO_RANGE = "its score is not the one", "seed range is unusable"
DISAGREE.update({           # s254a, after attack s251a
    "score": (_sql("UPDATE trial_values SET value = 9"), _NO_SCORE),
    "score_lost": (_sql("DELETE FROM trial_values"), _NO_SCORE),
    "number": (_sql("UPDATE trials SET number = number + 7"), "trial number is not the result's"),
    "iteration_is_true": (_result(lambda v: v.update(iteration=False)), "trial number is not"),
    "start_1999": (_trial(datetime_start="1999-01-01 00:00:00.000000"), "its start is not the trial's"),
    "start_later": (_trial(datetime_start="2099-01-01 00:00:00.000000"), "its start is not the trial's"),
    "start_lost": (_trial(datetime_start=None), "start is lost"),
    "end_lost": (_trial(datetime_complete=None), "end is lost"),
    "end_before_start": (_trial(datetime_complete="1999-01-01 00:00:00.000000"), "ends before"),
    "state_fail": (_trial(state="FAIL"), "is FAIL but has a result"),
    "state_running": (_trial(state="RUNNING", datetime_complete=None), "is RUNNING but has a result"),
    "study_range_text": (_ident(lambda v: v.update(seed_start="0")), _NO_RANGE),
    "study_range_half": (_ident(lambda v: v.pop("seed_end_exclusive") and None), _NO_RANGE),
    "study_range_list": (_ident(lambda v: [1]), _NO_RANGE),
    **{f"lost_{k}": (_sql("DELETE FROM trial_params WHERE param_name = ?", k), "parameter of the trial")
       for k in (*WINDOW, "session_idx", "forward_threshold", "reverse_threshold")},
})


@pytest.mark.parametrize("lookup", ["checkpoint", "no_file"])
@pytest.mark.parametrize("how", list(DISAGREE))
def test_s248_stored_facts_that_disagree_make_the_entry_unavailable(root, how, lookup):
    change, named = DISAGREE[how]
    own, t = _with_a_look_alike(root, lookup, lambda study: change(root, study))
    _refused(own, t, lookup, named, number=7 if how == "number" else 0)


@pytest.mark.parametrize("what, named", [("result", "settings are not the trial's result's"),
                                         ("study", "seed range is not the study's")])
def test_s248_the_writer_does_not_use_its_own_run_s_trial_when_its_facts_disagree(root, what, named):
    """Nothing is lost: the damage is there when the run itself writes the settings file."""
    real = wob.read_study_snapshot

    def snapshot(db, *a):
        sha, attrs, trials, sides = real(db, *a)
        if what == "study":
            attrs = {**attrs, wob._STUDY_IDENTITY_ATTR: {
                **attrs[wob._STUDY_IDENTITY_ATTR], "seed_start": 5}}
        for t in trials if what == "result" else []:
            t.user_attrs["result_dict"]["config"]["forward_threshold"] = 0.71
        return sha, attrs, trials, sides
    with root.mp.context() as m:
        m.setattr(wob, "read_study_snapshot", snapshot)
        c = root.run([(A, 8)])
    assert named in _unproven(c["published_trials"][0])


def _delete_record(root, study):
    with sqlite3.connect(root.tmp / "optuna_studies" / f"{study}.db") as con:
        con.execute("DELETE FROM trial_user_attributes WHERE key = ?", (wob.STEP1_RUN_RECORD_ATTR,))


ONE_OUTSIDE_FACT = ["result_total", "result_forward", "result_window", "param_window", "state",
                    "study_seed_range"]


@pytest.mark.parametrize("how", ONE_OUTSIDE_FACT)
def test_s248_one_outside_fact_does_not_rule_out_a_damaged_trial(root, how):
    def change(study):
        _edit_record(root, study, lambda r: {"half": 1})
        DISAGREE[how][0](root, study)
    own, t = _with_a_look_alike(root, "checkpoint", change)
    assert f"{own} trial 0: {NAMES}" in _unproven(t)


def test_s248_a_damaged_trial_whose_result_is_lost_too_is_not_ruled_out_by_one_parameter(root):
    def change(study):
        _edit_record(root, study, lambda r: {"half": 1})
        _delete_result(root, study)
        _param("offset", 35)(root, study)
    _unproven(_with_a_look_alike(root, "checkpoint", change)[1])


def test_s248_a_damaged_trial_whose_window_differs_in_both_places_still_blocks(root):
    """s285a: was a control in which agreeing outside facts proved a damaged trial unrelated. No
    outside fact rules a trial out any more: its damaged record blocks."""
    def change(study):
        _edit_record(root, study, lambda r: {"half": 1})
        _param("offset", 35)(root, study)
        _edit_attr(root, study, "result_dict", lambda v: v["config"].update(offset=35))
    own, t = _with_a_look_alike(root, "checkpoint", change)
    assert f"{own} trial 0: {NAMES} cannot be read: it does not match its own sha256" in _unproven(t)


LOST_RECORD = "it has no run record, but its study stores one for every trial from"


@pytest.mark.parametrize("case", ["gone", "gone_and_window_disagrees",
                                  "gone_and_start_after_end", "gone_and_pruned_with_a_result",
                                  "gone_but_other_counts"])
def test_s248_a_record_that_is_gone_blocks_its_checkpoint_too(root, case):
    """Two runs were given one checkpoint id; the record of the rows' own trial is gone.
    s285a stated this as limit L-B (the other run's trial was taken). s313a closes it (owner,
    2026-12-12 08:25): the study says from which trial on it stores run records, so the trial
    whose record is gone is seen, and the entry reads unavailable, naming it."""
    def change(study):
        _delete_record(root, study)
        if case == "gone_and_window_disagrees":
            _param("offset", 35)(root, study)
        elif case == "gone_and_start_after_end":
            _set_trial(root, study, 0, datetime_start="2099-01-01 00:00:00.000000")
        elif case == "gone_and_pruned_with_a_result":
            _set_trial(root, study, 0, state="PRUNED")
        elif case == "gone_but_other_counts":
            _edit_attr(root, study, "result_dict", lambda v: v.update(reverse_count=99))
    own, t = _with_a_look_alike(root, "checkpoint", change)
    why = _unproven(t)
    assert f"{own} trial 0: {LOST_RECORD} 0" in why and _found(0) in why, why   # s326a: the look-alike (another run) is a doubt, no longer a hit
    assert MORE_THAN_ONE in why


WRONG_WRITE = {
    "nan": (lambda j: j["trials"][0].update(forward_threshold=float("nan")), "forward_threshold"),
    "infinite": (lambda j: j["trials"][0].update(reverse_threshold=float("inf")), "reverse_threshold"),
    "below_0": (lambda j: j["trials"][0].update(forward_threshold=-0.01), "forward_threshold"),
    "above_1": (lambda j: j["trials"][0].update(forward_threshold=1.01), "forward_threshold"),
    "nan_score": (lambda j: j["trials"][0].update(score=float("nan")), "score"),
    "no_sessions": (lambda j: j["trials"][0].update(sessions=[]), "sessions"),
    "negative_trial": (lambda j: j["trials"][0].update(trial_number=-3), "trial_number"),
    "start_without_zone": (lambda j: j["trials"][0].update(trial_started_at="2026-01-01"), "time zone"),
    "extra_entry_field": (lambda j: j["trials"][0].update(junk=1), "unknown fields"),
    "extra_top_field": (lambda j: j.update(junk=1), "unknown fields"),
    "missing_top_field": (lambda j: j.pop("lookup_study_files_sha256"), "missing"),
    "its_own_failure_list": (lambda j: j["run_record_failures"].update({"1": "lost"}), "calls lost"),
}


@pytest.mark.parametrize("how", list(WRONG_WRITE))
def test_s248_impossible_or_unknown_content_is_damage(root, how):
    """The sha256 fits, so this is a wrong write, not decay."""
    root.run([(A, 8)])
    change, named = WRONG_WRITE[how]

    def edit(raw):
        j = json.loads(raw)
        change(j)
        return json.dumps(j).encode()
    _with_valid_digest(root, edit)
    assert named in _unproven(_entry())


@pytest.mark.parametrize("value", [0, 1, 0.0, 1.0])
def test_s248_the_ends_of_the_threshold_range_are_possible(value):
    assert wob.b123_is_threshold(value) and not wob.b123_is_threshold(bool(value))


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -0.5, 1.5, "0.5"])
def test_s248_the_reader_refuses_an_impossible_recorded_threshold(root, value):
    c = root.run([(A, 8)])
    c["executed_thresholds"]["forward_threshold"] = value
    with pytest.raises(wo.IncompletePublishedSettingsError,
                       match="executed_thresholds record is damaged"):          # s285a point 6
        wo._b123_config_for_reuse({**c, "forward_threshold": 0.3}, "x.json")


class _Mute(Exception):
    def __str__(self):
        raise RuntimeError("no text")


@pytest.mark.parametrize("scene", ["record_write", "settings_write", "description"])
def test_s248_an_error_without_text_does_not_stop_the_run(root, scene):
    def mute(*a, **k):
        raise _Mute()
    real = optuna.trial.Trial.set_user_attr
    with root.mp.context() as m:
        if scene == "record_write":
            m.setattr(optuna.trial.Trial, "set_user_attr", lambda t, k, v: (
                mute() if k == wob.STEP1_RUN_RECORD_ATTR else real(t, k, v)))
        else:
            m.setattr(wob, {"settings_write": "write_published_trials_record",
                            "description": "describe_published_generation"}[scene], mute)
        c = root.run([(A, 8)])
    assert c["status"] == "complete" and root.rows_by_window() == {12: 8}
    assert "_Mute" in json.dumps(c) and ("settings_file_write_error" in c) == (
        scene == "settings_write")


def test_s248_the_reason_of_a_failed_settings_write_survives_a_failed_print(root):
    import builtins
    real = print

    def closed(*a, **k):
        if a and "[B123]" in str(a[0]):
            raise BrokenPipeError("x")
        real(*a, **k)
    with root.mp.context() as m:
        m.setattr(builtins, "print", closed)
        m.setattr(wob, "write_published_trials_record", _refuse)
        c = root.run([(A, 8)])
    assert c["settings_file_write_error"] == "PublicationError: injected: not published"
    assert "settings_file_write_error" not in root.run([(B, 3, {"first_seed": 500})])


# ================================================= attack s251a (s254a)
def test_s254_a_study_without_a_run_record_is_not_opened(root):
    """124 studies on disk predate the run record. s285a: one without a run record cannot hold the
    trial a checkpoint id names, so the checkpoint lookup does not open it, whatever its windows."""
    _as_main_would(root, [(A, 4), (C, 5), (C, None)], run_id="old")
    root.run([(A, 8)])
    with root.mp.context() as m:
        opened, real = [], optuna.load_study
        m.setattr(optuna, "load_study", lambda **k: opened.append(k["study_name"]) or real(**k))
        describes(_rejoin(root, []), A, settings_source="settings_file", **thresholds(A))
    assert set(opened) == {root.studies[-1]} != {root.studies[0]}      # _rejoin loads it too


def test_s254_the_published_start_is_the_record_s_own(root):
    """Optuna's start may differ from it by an hour at most; what is published has a sha256."""
    root.run([(A, 8)])
    study = root.studies[0]
    t, = wob.read_study_snapshot(root.tmp / "optuna_studies" / f"{study}.db")[2]
    _set_trial(root, study, 0, datetime_start=str(t.datetime_start - timedelta(minutes=50)))
    before = _entry()["trial_started_at"]
    describes(_rejoin(root, []), A, settings_source="settings_file", trial_started_at=before)
    assert before == t.user_attrs[wob.STEP1_RUN_RECORD_ATTR]["started_at_utc"]
    _set_trial(root, study, 0, datetime_start=str(t.datetime_start - timedelta(minutes=61)))
    assert "its start is not the trial's" in _unproven(_rejoin(root, []))


@pytest.mark.parametrize("key", ["utc_offset_seconds", "finished_utc_offset_seconds"])
def test_s254_an_offset_that_no_place_has_is_named(root, key):
    """-25 h at the end moves the end to a later time, which no comparison of times would refuse."""
    root.run([(A, 8)])
    _edit_record(root, root.studies[0], lambda r: r.update({key: -25 * 3600}))
    assert f"{key} is not a UTC offset" in _unproven(_rejoin(root, []))


def test_s254_a_run_whose_clock_was_set_back_keeps_its_settings(root):
    """No damage: the record and Optuna agree that the trial ended before it began. Without the
    settings file the time of its end proves nothing."""
    from datetime import datetime as real
    back = [timedelta(0)]

    class Clock(real):
        @classmethod
        def now(cls, tz=None):
            return real.now(tz) - back[0]
    make = wob.step1_run_record

    def record(*a, **k):
        r = make(*a, **k)
        back[0] = timedelta(hours=2)
        return r
    with root.mp.context() as m:
        m.setattr(wob, "_patch_datetime", Clock)
        m.setattr(optuna.storages._rdb.storage, "datetime", Clock)
        m.setattr(wob, "step1_run_record", record)
        c = root.run([(A, 8)])
    describes(c["published_trials"][0], A, settings_source="settings_file", **thresholds(A))
    t, = wob.read_study_snapshot(root.tmp / "optuna_studies" / f"{root.studies[0]}.db")[2]
    assert t.datetime_complete < t.datetime_start - timedelta(hours=1)
    assert "had not finished" in _unproven(_rejoin(root, []))       # by the checkpoint id
    _lose_file(root)
    assert NOT_SEARCHED in _unproven(_entry())


# ---- other objectives: the real ScreenScorer with a scripted plan
def _objective(root, value, objective="screen_rank"):
    class Plan:
        def score(self, records, anchor, window_size, sessions):
            return float(value), {"objective": objective, objective: value, "value": float(value)}
    Plan.objective = objective
    root.mp.setattr(wo.TestResult, "screen_records", [], raising=False)
    root.mp.setattr(wo, "BidirectionalCountScorer", lambda: wo.ScreenScorer(Plan()))


SCREEN = {
    "value": _sql("UPDATE trial_values SET value = 8"),                   # = the survivor count
    "copy": lambda r, s: _edit_attr(r, s, "step1_screen", lambda v: v.update(value=2.0)),
    "copy_lost": _sql("DELETE FROM trial_user_attributes WHERE key = 'step1_screen'"),
    "copy_is_a_list": lambda r, s: _edit_attr(r, s, "step1_screen", lambda v: [1]),
}


@pytest.mark.parametrize("how", list(SCREEN))
def test_s254_a_screen_s_score_is_checked_against_its_stored_value(root, how):
    _objective(root, 1.75)
    root.run([(A, 8)])
    SCREEN[how](root, root.studies[0])
    assert f"{NAMES} names these rows but is not whole" in _unproven(_rejoin(root, []))


HEALTHY = []            # (trials, run keywords, objective value or None, the rows' trial, sessions)
for _i in range(20):
    _p = dict(window_size=3 + 2 * _i, offset=5 * _i, session_idx=_i % 3, skip_min=_i % 11,
              skip_max=10 + 12 * _i, forward_threshold=0.40 + 0.0175 * _i,
              reverse_threshold=0.75 - 0.0175 * _i)
    _both = _i % 4 == 1 or _i in (2, 10)
    _opt = {"variable": 1 + _i} if _both else {}
    if _i % 5 == 3:
        _opt["builder"] = True
    HEALTHY.append((
        ([({**_p, "offset": 1}, None)] if _i % 3 == 0 else []) + [(_p, 0 if _i == 10 else 1 + 3 * _i, _opt)],
        {**({"test_both_modes": True} if _both else {}),
         **({"seed_start": 7000 * _i, "seed_count": 5000 + _i} if _i % 4 == 0 else {})},
        (None, -3.25, 0.0, 1 / 3, 1e-300, 300.0, -1e15, 2 ** 53)[_i % 8], _p))


@pytest.mark.parametrize("i", range(20))
def test_s254_a_healthy_run_keeps_its_settings(root, i):
    """Over-refusal: objectives, sessions, skip modes and seed ranges, from the file and by the
    checkpoint id (s285a: the lookup without one is gone; the file lost reads unavailable)."""
    trials, kw, value, p = HEALTHY[i]
    if value is not None:
        _objective(root, value, ("screen_rank", "screen_hits")[i % 2])
    c = root.run(trials, **kw)
    want = {k: round(p[k], 2) for k in thresholds(p)}
    score = float(trials[-1][1] + trials[-1][2].get("variable", 0)) if value is None else float(value)
    assert c["optimization_score"] == score and c["latest_trial"]["forward_threshold"] == want["forward_threshold"]
    describes(_entry(), p, settings_source="settings_file", score=score, **want)
    describes(_rejoin(root, []), p, settings_source="settings_file", score=score, **want)
    _lose_file(root)
    assert NOT_SEARCHED in _unproven(_entry())


# ---- --config-file: the threshold the sieve gets
@pytest.mark.parametrize("key", ["forward_threshold", "reverse_threshold"])
@pytest.mark.parametrize("bad", [5.0, -0.01, float("nan"), float("inf"), True, "0.5", [0.5]], ids=repr)
def test_s254_a_replay_refuses_an_impossible_top_level_threshold(root, key, bad):
    c = root.run([(A, 8)])
    root.seen = {}
    with pytest.raises(wo.IncompletePublishedSettingsError, match=f"top-level {key}"):
        _reuse(root, {**c, key: bad})
    assert root.seen == {}                                      # no coordinator either


def test_s254_a_possible_top_level_threshold_still_wins(root):
    c = root.run([(A, 8)])
    for good in (0, 0.0, 0.31, 1, None):
        assert _reuse(root, {**c, "forward_threshold": good})["forward_threshold"] == (
            0.50 if good is None else good)


HAND = {k: A[k] for k in WINDOW} | {"sessions": ["midday"], "reverse_threshold": 0.5}


@pytest.mark.parametrize("bad", [5.0, "7", -1, float("nan"), True, "default"], ids=repr)
def test_s254_a_config_written_by_hand_is_checked_where_the_sieve_gets_it(root, bad):
    config = {**HAND, "forward_threshold": bad}
    if bad == "default":                                        # the governed default is impossible
        del config["forward_threshold"]
        bounds = wo.SearchBounds.from_config()
        bounds.default_forward_threshold = 72.0
        root.mp.setattr(wo.SearchBounds, "from_config", staticmethod(lambda *a, **k: bounds))
    with pytest.raises(wo.IncompletePublishedSettingsError, match="the sieve would run at forward"):
        _reuse(root, config)
    assert set(root.seen) == {"coordinator"}                    # the sieve was not called


def test_s254_a_good_config_written_by_hand_still_runs(root):
    default = wo.SearchBounds.from_config().default_forward_threshold
    for own, used in ((0.4, 0.4), ("0.5", 0.5), (None, default)):
        assert _reuse(root, {**HAND, "forward_threshold": own})["forward_threshold"] == used


# ---- latest_trial
def _latest(root):
    return wob.latest_trial_record(wob.read_study_snapshot(
        root.tmp / "optuna_studies" / f"{root.studies[-1]}.db")[2][-1])


@pytest.mark.parametrize("how", ["impossible", "impossible_and_resealed", "other_value", "list", "null"])
def test_s254_latest_trial_copies_nothing_from_a_damaged_record(root, how):
    root.run([(A, 8)])
    study, whole = root.studies[0], _latest(root)
    describes(whole, A, counts=(16, 24, 8), seed_start=0, seed_count=1000, **thresholds(A))
    if how in ("list", "null"):
        _sql("UPDATE trial_user_attributes SET value_json = ? WHERE key = ?",
             "[1]" if how == "list" else "null", wob.STEP1_RUN_RECORD_ATTR)(root, study)
    else:
        _edit_record(root, study, lambda r: r["config"].update(
            forward_threshold=0.71 if how == "other_value" else -50.0), seal="resealed" in how)
    got = _latest(root)
    assert got.get("forward_threshold") is None and got["bidirectional_count"] == 8
    assert got.get("reverse_threshold") == (A["reverse_threshold"] if "resealed" in how else None)


def test_s254_latest_trial_without_a_usable_result_or_threshold_parameter(root):
    _as_main_would(root, [(A, 8)], publish=True)
    study = root.studies[0]
    assert _latest(root)["forward_threshold"] == A["forward_threshold"]         # an old trial: its result
    _param("forward_threshold", -50.0)(root, study)
    _result(lambda v: v["config"].update(reverse_threshold=7) or v.update(forward_count="x"))(root, study)
    got = _latest(root)
    assert "forward_threshold" not in got["params"] and got["params"]["window_size"] == 12
    assert "reverse_threshold" not in got and "forward_count" not in got
    for junk in ({"config": 5}, [1]):
        _result(lambda v: junk)(root, study)
        assert "window_size" not in _latest(root)


# ---- two checks of attacks 3j and 3d that their restated versions had lost (from attack s240a)
def test_s243_a_locked_study_neither_delays_nor_stops_coverage(root):
    real, took = wif._b123_record_published_trials, []

    def hook(results, artifact, chunk):
        con = sqlite3.connect(root.tmp / "optuna_studies" / f"{chunk.study_name}.db")
        con.execute("BEGIN EXCLUSIVE")
        t0 = time.perf_counter()
        real(results, artifact, chunk)
        took.append(time.perf_counter() - t0)
        con.rollback()
        con.close()
    with root.mp.context() as m:
        m.setattr(wif, "_b123_record_published_trials", hook)
        c = root.run([(A, 8)])
    rows = []
    for db in root.tmp.glob("*.db"):
        with sqlite3.connect(db) as con:
            if con.execute("SELECT 1 FROM sqlite_master WHERE name='certified_coverage'").fetchone():
                rows += [x[0] for x in con.execute("SELECT generation_id FROM certified_coverage")]
    describes(c, A, this_run_contributed_survivors=True)
    assert took[0] < 1 and rows == [c["published_generation_id"]] and c["status"] == "complete"


def test_s243_a_blocked_entry_stays_and_later_runs_keep_theirs(root):
    _checkpoint_only(root, [(A2, 8, {"first_seed": 500})], run_id="other")
    _as_main_would(root, [(A, 8)])
    root.run([(C, 0)], resume=root.studies[-1], resume_checkpoint="crashed")
    for i in range(3):
        c = root.run([(C, 2, {"first_seed": 500 + 20 * i})])
    assert [(t["window_size"], t["settings_source"]) for t in c["published_trials"]] == [
        (20, "settings_file")] * 3 + [(12, "unavailable")]


# ------------------------------------------------------------- this run's own records
def test_empty_resumed_run_adds_no_trse_confirmed_window(root):
    import trse_context_io as tio
    ctx = root.tmp / "trse_context.json"
    ctx.write_text(json.dumps({"current_regime": 1, "regime_type": "x"}))
    root.run([(A, 12)], trse_context_file=str(ctx))
    root.run([(B, 0)], resume=root.studies[0], trse_context_file=str(ctx))
    history = json.loads(Path(tio.history_path_for(str(ctx))).read_text())["entries"]
    assert [h["window_size"] for h in history] == [12]


# ================================================= s285a: owner 2026-12-11 12:11, after attack s273a
# ---- point 2 (attack s273a B1): a count with no second copy
def _no_constant_rows(root, edit=None):
    """Constant skip finds 0 survivors (24 forward, 36 reverse), variable skip 5; the rows go to
    checkpoint "crashed" and are published by a resumed run, which finds the trial by that id."""
    _checkpoint_only(root, [(A, 0, {"variable": 5, "forward": 24, "reverse": 36})],
                     test_both_modes=True)
    if edit:
        _result(edit)(root, root.studies[0])
    c = root.run([(C, 0)], resume=root.studies[0], resume_checkpoint="crashed", test_both_modes=True)
    return c["published_trials"][0]


def test_s285_counts_without_constant_rows_are_the_ones_the_run_sealed(root):
    t = _no_constant_rows(root)
    assert t["rows_by_skip_mode"] == {"variable": 5}
    describes(t, A, counts=(24, 36, 5), settings_source="settings_file", counts_source="trial_record")
    trial = wob.read_study_snapshot(root.tmp / "optuna_studies" / f"{root.studies[0]}.db")[2][0]
    assert trial.user_attrs[wob.STEP1_RUN_RECORD_ATTR]["result_counts"] == dict(
        forward_count=24, reverse_count=36, bidirectional_count=5)


@pytest.mark.parametrize("key, value", [("forward_count", 99), ("forward_count", 0),
                                        ("reverse_count", 99), ("bidirectional_count", 6)])
def test_s285_a_changed_count_in_the_result_is_never_published(root, key, value):
    """Was: the result's forward or reverse count was published with no second copy (s273a B1)."""
    t = _no_constant_rows(root, lambda v: v.update({key: value}))
    assert t[key] != value
    why = _unproven(t)
    assert "the trial's totals are not the trial's result's" in why
    assert t["counts_source"] == "unavailable" and t["forward_count"] is None


@pytest.mark.parametrize("key", ["forward_count", "reverse_count"])
def test_s285_each_direction_of_the_result_is_compared_with_the_record(root, key):
    """Attack s273a V22: only the reverse count is changed, the total stays."""
    root.run([(A, 8)])
    _result(lambda v: v.update({key: v[key] + 1}))(root, root.studies[0])
    assert "is not whole" in _unproven(_rejoin(root, []))


def test_s285_a_record_without_the_trial_s_totals_is_not_whole(root):
    root.run([(A, 8)])
    _edit_record(root, root.studies[0], lambda r: r.pop("result_counts") and None)
    assert "the trial's totals are not the trial's result's" in _unproven(_rejoin(root, []))


# ---- the two test gaps of attack s273a (V20): a bad reverse threshold in a hand-written config
@pytest.mark.parametrize("bad", [5.0, -0.01, float("nan"), True, "7"], ids=repr)
def test_s285_a_bad_reverse_threshold_written_by_hand_never_reaches_the_sieve(root, bad):
    with pytest.raises(wo.IncompletePublishedSettingsError, match="reverse_threshold"):
        _reuse(root, {**HAND, "forward_threshold": 0.5, "reverse_threshold": bad})
    assert "config" not in root.seen


# ---- point 6: window fields of any --config-file
BAD_WINDOW = {
    "window_text": ({"window_size": "12"}, "window_size"),
    "window_null": ({"window_size": None}, "window_size"),
    "window_nan": ({"window_size": float("nan")}, "window_size"),
    "window_zero": ({"window_size": 0}, "window_size"),
    "window_negative": ({"window_size": -4}, "window_size"),
    "window_fraction": ({"window_size": 12.7}, "window_size"),
    "window_float": ({"window_size": 12.0}, "window_size"),
    "window_true": ({"window_size": True}, "window_size"),
    "offset_negative": ({"offset": -3}, "offset"),
    "offset_nan": ({"offset": float("nan")}, "offset"),
    "skip_min_negative": ({"skip_min": -1}, "skip_min"),
    "skip_max_text": ({"skip_max": "16"}, "skip_max"),
    "skip_reversed": ({"skip_min": 40, "skip_max": 3}, "skip_min=40 is above skip_max=3"),
    "sessions_text": ({"sessions": "midday"}, "sessions"),
    "sessions_unknown": ({"sessions": ["noon"]}, "sessions"),
    "sessions_empty": ({"sessions": []}, "sessions"),
    "sessions_null": ({"sessions": None}, "sessions"),
    "sessions_twice": ({"sessions": ["midday", "midday"]}, "sessions"),
    "sessions_number": ({"sessions": [1]}, "sessions"),
}


@pytest.mark.parametrize("step1_file", [False, True], ids=["by_hand", "step1_file"])
@pytest.mark.parametrize("how", list(BAD_WINDOW))
def test_s285_a_bad_window_field_is_refused_before_any_coordinator(root, how, step1_file):
    change, named = BAD_WINDOW[how]
    base = root.run([(A, 8)]) if step1_file else {**HAND, "forward_threshold": 0.5}
    with pytest.raises(wo.IncompletePublishedSettingsError) as e:
        _reuse(root, {**base, **change})
    assert named in str(e.value) and root.seen == {}


def test_s285_good_window_fields_still_run(root):
    for change in ({"window_size": 1, "offset": 0}, {"skip_min": 7, "skip_max": 7},
                   {"sessions": ["evening", "midday"]}, {"sessions": ["evening"]}):
        seen = _reuse(root, {**HAND, "forward_threshold": 0.5, **change})
        assert {k: getattr(seen["config"], k) for k in change} == change
    seen = _reuse(root, {"forward_threshold": 0.5})                 # absent fields: as before
    assert (seen["config"].window_size, seen["config"].sessions) == (1024, ["midday", "evening"])


# ---- point 6: a Step 1 file written by main (no `window_fields_describe`) that records thresholds
def _mains_file(**executed):
    record = {"forward_threshold": 0.5, "reverse_threshold": 0.55,
              "source": "winning_trial_window_config", "resolver": wo._B123_EXECUTED_RESOLVER}
    record.update(executed)
    return {**{k: v for k, v in HAND.items() if "threshold" not in k},
            "executed_thresholds": {k: v for k, v in record.items() if v is not ...}}


def test_s285_main_s_file_is_replayed_at_its_intact_record(root):
    seen = _reuse(root, _mains_file())
    assert (seen["forward_threshold"], seen["reverse_threshold"]) == (0.5, 0.55)
    seen = _reuse(root, {**_mains_file(), "reverse_threshold": 0.7})   # written in the file: first
    assert (seen["forward_threshold"], seen["reverse_threshold"]) == (0.5, 0.7)
    seen = _reuse(root, {**_mains_file(reverse_threshold=...), "reverse_threshold": 0.7})
    assert (seen["forward_threshold"], seen["reverse_threshold"]) == (0.5, 0.7)


def test_s285_the_real_step1_file_of_main_is_replayed_at_what_it_recorded(root):
    """Attack s273a D4: the file as main writes it (the package's own fields taken out)."""
    c = root.run([(A2, 8)])
    for k in ("window_fields_describe", "published_trials", "forward_threshold", "reverse_threshold"):
        c.pop(k, None)
    c["executed_thresholds"]["source"] = "winning_trial_window_config"
    seen = _reuse(root, c)
    assert (seen["forward_threshold"], seen["reverse_threshold"]) == (0.31, 0.33)


@pytest.mark.parametrize("change", [
    {"source": ...}, {"resolver": ...}, {"source": "by hand"}, {"junk": 1},
    {"forward_threshold": "0.5"}, {"reverse_threshold": float("nan")}, {"forward_threshold": 1.5},
    {"forward_threshold": None}, {"reverse_threshold": True}],
    ids=["no_source", "no_resolver", "other_source", "unknown_key", "text", "nan", "above_1",
         "null", "bool"])
def test_s285_main_s_file_with_a_damaged_record_is_refused(root, change):
    with pytest.raises(wo.IncompletePublishedSettingsError, match="record is damaged"):
        _reuse(root, _mains_file(**change))
    assert root.seen == {}


@pytest.mark.parametrize("record", [None, [0.5, 0.55], "0.5", {}])
def test_s285_main_s_file_whose_record_is_not_a_record_is_refused(root, record):
    with pytest.raises(wo.IncompletePublishedSettingsError, match="record is damaged"):
        _reuse(root, {**_mains_file(), "executed_thresholds": record})


@pytest.mark.parametrize("gone", ["forward_threshold", "reverse_threshold"])
def test_s285_main_s_file_that_does_not_record_a_direction_is_refused(root, gone):
    """Main omits a direction it could not resolve: the code cannot tell what ran."""
    with pytest.raises(wo.IncompletePublishedSettingsError, match=f"has no {gone}"):
        _reuse(root, _mains_file(**{gone: ...}))
    assert root.seen == {}


# ---- the lookup is gone: what is left of it
def test_s285_the_studies_are_searched_only_by_a_checkpoint_run_id(root):
    root.run([(A, 8)])
    group, = wob._b123_row_groups()[2]
    for missing in (None, ""):
        assert wob._B123Studies().settings(group, missing, "a" * 32) == (
            None, "studies not usable (ValueError: no checkpoint run id)")
    assert "_b123_cannot_own" not in dir(wob)
    with pytest.raises(TypeError):
        wob._b123_judge(group, None, {}, datetime.now(timezone.utc))      # the id is required


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))


# ======================================================= s313a: fix round after Beta R2
# Owner, 2026-12-12 08:25: "fix round for Q3 as Beta describes (resolve the skip pair with the
# defaults, validate before the coordinator, dispatch that same pair; tests for the
# missing-maximum case and the equality boundary). Include Finding 2 (hash the journal/WAL
# files; keep the settings-file digest after a reader retry). Close L-B (Q4) in the same round".
NO_SKIP = {k: v for k, v in HAND.items() if k not in ("skip_min", "skip_max")}


@pytest.mark.parametrize("change, named", [
    ({"skip_min": 51}, "skip_min=51 is above skip_max=50 (skip_max absent, so the default 50 was used)"),
    ({"skip_min": 400}, "skip_min=400 is above skip_max=50"),
    ({"skip_max": -1}, "skip_max=-1"),            # below the default minimum 0: not a skip at all
    ({"skip_min": 40, "skip_max": 3}, "skip_min=40 is above skip_max=3"),
], ids=["only_min_above_default_max", "only_min_far_above", "only_max_below_default_min",
        "both_reversed"])
def test_s313_q3_a_skip_pair_resolved_empty_never_reaches_a_coordinator(root, change, named):
    """Beta R2 Q3: the validator compared the bounds only when both keys were there; a lone
    skip_min of 51 went to the sieve as [51, 50]."""
    with pytest.raises(wo.IncompletePublishedSettingsError) as e:
        _reuse(root, {**NO_SKIP, "forward_threshold": 0.5, **change})
    assert named in str(e.value) and root.seen == {}, str(e.value)


@pytest.mark.parametrize("change, pair", [
    ({}, (0, 50)), ({"skip_min": 50}, (50, 50)), ({"skip_max": 0}, (0, 0)),
    ({"skip_min": 7, "skip_max": 7}, (7, 7)), ({"skip_min": 3}, (3, 50)), ({"skip_max": 12}, (0, 12)),
], ids=["both_default", "only_min_equal_default_max", "only_max_equal_default_min", "equal",
        "only_min", "only_max"])
def test_s313_q3_the_dispatched_pair_is_the_resolved_and_validated_one(root, change, pair):
    seen = _reuse(root, {**NO_SKIP, "forward_threshold": 0.5, **change})
    assert (seen["config"].skip_min, seen["config"].skip_max) == pair
    assert wo._b123_resolve_skip_pair({**NO_SKIP, **change}) == pair


@pytest.mark.parametrize("change, pair", [({"skip_min": 50}, [50, 50]), ({"skip_max": 12}, [0, 12])])
def test_s313_q3_the_same_pair_reaches_the_coordinator_s_sieve_jobs(root, change, pair):
    """The legacy route all the way to the job payload: run_with_config -> run_bidirectional_test
    -> its Args -> coordinator.MultiGPUCoordinator._create_sieve_jobs (coordinator.py:2331)."""
    import types
    import coordinator as coordinator_module
    seen = {}

    class Stop(Exception):
        pass

    class Coord:
        def __init__(self, *a, **k):
            pass

        def execute_distributed_analysis(self, target, out, args, *rest):
            fake = types.SimpleNamespace(gpu_workers=[object()], sieve_defaults={})
            jobs = coordinator_module.MultiGPUCoordinator._create_sieve_jobs(fake, args)
            seen["skip_ranges"] = {tuple(j.payload["skip_range"]) for j, _w in jobs}
            raise Stop
    path = root.tmp / "reuse.json"
    path.write_text(json.dumps({**NO_SKIP, "forward_threshold": 0.5, **change}))
    with root.mp.context() as m:
        m.setattr(wo, "MultiGPUCoordinator", Coord)
        m.setattr(wo, "COORDINATOR_AVAILABLE", True)
        with pytest.raises(Stop):
            wo.run_with_config(
                config_file=str(path), lottery_file=root.lottery, max_seeds=1000, iterations=1,
                output_survivors=str(root.tmp / "mine.json"), output_train=str(root.tmp / "t.json"),
                output_holdout=str(root.tmp / "h.json"))
    assert seen["skip_ranges"] == {tuple(pair)}


# ---- Finding 2: the SQLite side files are copied AND hashed
def test_s313_f2_a_wal_only_change_changes_the_recorded_side_file_digest(tmp_path):
    """Beta's reproduction: a committed WAL-only update left the reported sha256 unchanged."""
    db = tmp_path / "s.db"
    con = sqlite3.connect(db)                       # held open: the WAL is not folded back
    try:
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("PRAGMA wal_autocheckpoint=0")
        con.execute("CREATE TABLE t (v INTEGER)")
        con.execute("INSERT INTO t VALUES (1)")
        con.commit()
        con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        con.execute("UPDATE t SET v = 2")
        con.commit()
        values = []
        first = wob.read_study_snapshot(db, lambda c: values.append(
            c.execute("SELECT v FROM t").fetchone()[0]) and False)
        con.execute("UPDATE t SET v = 3")
        con.commit()
        second = wob.read_study_snapshot(db, lambda c: values.append(
            c.execute("SELECT v FROM t").fetchone()[0]) and False)
    finally:
        con.close()
    assert values == [2, 3] and first[0] == second[0]          # the base file did not change
    assert "-wal" in first[3] and first[3]["-wal"] != second[3]["-wal"]
    assert set(first[3]) <= set(wob._B123_STUDY_SIDECARS)


def test_s313_f2_side_files_come_with_the_bytes_that_were_read(tmp_path):
    db = tmp_path / "s.db"
    with closing_db(db) as con:
        con.execute("CREATE TABLE t (v INTEGER)")
    (tmp_path / "s.db-journal").write_bytes(b"")              # an empty journal: nothing to roll back
    sha, attrs, trials, sides = wob.read_study_snapshot(db, lambda c: False)
    assert (attrs, trials) == (None, None) and sha == _sha(db)
    assert sides == {"-journal": _sha(tmp_path / "s.db-journal")}


def closing_db(path):
    from contextlib import closing
    return closing(sqlite3.connect(path, isolation_level=None))


def test_s313_f2_the_writer_records_its_own_study_and_every_side_file(root):
    real = wob.read_study_snapshot
    fake = "ab" * 32

    def snapshot(db, *a):
        sha, attrs, trials, sides = real(db, *a)
        return sha, attrs, trials, {**sides, "-wal": fake}
    _checkpoint_only(root, [(A2, 8)])
    with root.mp.context() as m:
        m.setattr(wob, "read_study_snapshot", snapshot)
        c = root.run([(C, 2)], resume=root.studies[-1], resume_checkpoint="crashed")
    record = json.loads(_settings(root, c["published_generation_id"])[0].read_text())
    name = root.studies[-1]
    db = root.tmp / "optuna_studies" / f"{name}.db"
    assert record["own_study_files_sha256"] == {f"{name}.db": _sha(db), f"{name}.db-wal": fake}
    assert record["lookup_study_files_sha256"][f"{name}.db-wal"] == fake
    assert record["lookup_study_files_sha256"][f"{name}.db"] == _sha(db)
    assert c["published_trials"][-1]["settings_source"] == "settings_file"


def test_s313_f2_a_settings_file_without_the_own_study_record_is_damage(root):
    root.run([(A, 8)])

    def edit(raw):
        j = json.loads(raw)
        j.pop("own_study_files_sha256")
        return json.dumps(j).encode()
    _with_valid_digest(root, edit)
    assert "missing or unknown fields" in _unproven(_entry())


# ---- L-B closed: a trial whose run record was lost blocks the checkpoint lookup
def test_s313_lb_every_run_marks_its_study_before_its_first_record(root):
    _checkpoint_only(root, [(A, 8)])
    study = root.studies[-1]
    attrs = optuna.load_study(study_name=study, storage=f"sqlite:///{root.tmp}/optuna_studies/"
                              f"{study}.db").user_attrs
    assert attrs[wob.STEP1_RUN_RECORDS_FROM_ATTR] == 0
    root.run([(C, 0)], resume=study, resume_checkpoint="crashed")
    attrs = optuna.load_study(study_name=study, storage=f"sqlite:///{root.tmp}/optuna_studies/"
                              f"{study}.db").user_attrs
    assert attrs[wob.STEP1_RUN_RECORDS_FROM_ATTR] == 0               # a resume keeps the lowest


class _Study:
    def __init__(self, attrs, open_numbers=(), fail=False):
        self.user_attrs, self.study_name, self.open, self.fail, self.set = attrs, "s", open_numbers, fail, []

    def get_trials(self, deepcopy, states):
        import types
        return [types.SimpleNamespace(number=n) for n in self.open]

    def set_user_attr(self, k, v):
        if self.fail:
            raise OSError("disk full")
        self.set.append((k, v))


def test_s313_lb_the_mark_is_the_lowest_open_trial_and_failures_stop_the_run():
    s = _Study({}, open_numbers=(4, 3))
    assert wob.b123_mark_study(s, 5) == 3 and s.set == [(wob.STEP1_RUN_RECORDS_FROM_ATTR, 3)]
    s = _Study({wob.STEP1_RUN_RECORDS_FROM_ATTR: 2})
    assert wob.b123_mark_study(s, 9) == 2 and s.set == []
    for bad in ("2", -1, True, 2.0, [2]):
        with pytest.raises(RuntimeError, match="damaged"):
            wob.b123_mark_study(_Study({wob.STEP1_RUN_RECORDS_FROM_ATTR: bad}), 9)
    with pytest.raises(OSError):
        wob.b123_mark_study(_Study({}, fail=True), 0)


def test_s313_lb_a_run_that_cannot_mark_its_study_runs_no_sieve(root):
    def boom(study, n):
        raise RuntimeError("[B123] mark refused for the test")
    with root.mp.context() as m:
        m.setattr(wob, "b123_mark_study", boom)
        with pytest.raises(Exception):
            root.run([(A, 8)])
    assert root.ordinals == []                      # no sieve was called


def _trial(number, state="COMPLETE", record=False):
    import types
    return types.SimpleNamespace(number=number, state=types.SimpleNamespace(name=state),
                                 user_attrs={wob.STEP1_RUN_RECORD_ATTR: {}} if record else {})


def test_s313_lb_which_trials_count_as_lost():
    studies = wob._B123Studies(own=("mine", {7}))
    attrs = {wob.STEP1_RUN_RECORDS_FROM_ATTR: 2}
    trials = [_trial(0), _trial(1, "FAIL"), _trial(2, record=True), _trial(3), _trial(4, "PRUNED"),
              _trial(5, "WAITING"), _trial(6, "RUNNING"), _trial(7)]
    lost = studies._lost_records("other", attrs, trials)
    assert [w.split(":")[0] for w in lost] == ["other trial 3", "other trial 4", "other trial 6",
                                               "other trial 7"]
    assert [w.split(":")[0] for w in studies._lost_records("mine", attrs, trials)] == [
        "mine trial 3", "mine trial 4", "mine trial 6"]          # this run's own are accounted for
    for damaged in ({}, {wob.STEP1_RUN_RECORDS_FROM_ATTR: "2"}, {wob.STEP1_RUN_RECORDS_FROM_ATTR: -1}):
        assert len(studies._lost_records("other", damaged, trials)) == 6     # from the first trial


def test_s313_lb_this_run_s_own_lost_record_does_not_block_a_resumed_checkpoint(root):
    """The writer's own trial whose record could not be stored is in record_failures; its row
    number is this run's, so the resumed checkpoint's rows are still found."""
    _checkpoint_only(root, [(A2, 8)])

    def fail(*a, **k):
        raise OSError("disk full")
    with root.mp.context() as m:
        m.setattr(wob, "step1_run_record", fail)
        c = root.run([(C, 2)], resume=root.studies[-1], resume_checkpoint="crashed")
    by_window = {t["window_size"]: t for t in c["published_trials"]}
    describes(by_window[A2["window_size"]], A2, settings_source="settings_file", **thresholds(A2))
    assert by_window[C["window_size"]]["settings_source"] == "unavailable"


def test_s313_lb_a_lost_record_in_any_study_blocks_and_is_named(root):
    """A third study, unrelated, holds a trial whose record was lost: it may be the rows' own."""
    _checkpoint_only(root, [(B, 3)], run_id="elsewhere")
    stray = root.studies[-1]
    _delete_record(root, stray)
    _checkpoint_only(root, [(A2, 8)])
    c = root.run([(C, 0)], resume=root.studies[-1], resume_checkpoint="crashed")
    t = [e for e in c["published_trials"] if e["window_size"] == A2["window_size"]][0]
    assert f"{stray} trial 0: {LOST_RECORD} 0" in _unproven(t)


def test_s313_f2_side_file_that_changes_while_read_is_read_again(tmp_path):
    db = tmp_path / "s.db"
    with closing_db(db) as con:
        con.execute("CREATE TABLE t (v INTEGER)")
    wal = tmp_path / "s.db-wal"
    wal.write_bytes(b"")
    real, n = Path.read_bytes, [0]

    def torn(p):
        n[0] += p.name == wal.name
        return real(p) + (bytes([n[0]]) if p.name == wal.name else b"")
    with pytest.MonkeyPatch.context() as m:
        m.setattr(Path, "read_bytes", torn)
        with pytest.raises(RuntimeError, match="kept changing"):
            wob.read_study_snapshot(db, lambda c: False)
    assert n[0] == 6


def test_s313_lb_a_refused_start_marks_nothing(root):
    """The study checks of the first trial come before the mark: a run they refuse leaves no
    mark, so its refused trial is not taken for a lost record of a marked study."""
    def refuse(study, on, n):
        raise RuntimeError("refused for the test")
    with root.mp.context() as m:
        m.setattr(wif, "_skip_delivery_study_check", refuse)
        with pytest.raises(RuntimeError, match="refused for the test"):
            root.run([(A, 8)])
    db, = (root.tmp / "optuna_studies").glob("*.db")
    attrs = optuna.load_study(study_name=db.stem, storage=f"sqlite:///{db}").user_attrs
    assert wob.STEP1_RUN_RECORDS_FROM_ATTR not in attrs and root.ordinals == []


# ======================================================= s326a: L-H closed on every route; F5
# Owner, 2026-12-12 09:59: "B123: L-H is not accepted, it breaks my 08:25 ruling. When the run's
# own study file or trial row cannot be found, the settings read "unavailable"; never another
# run's trial. L-G (over-refusal) is accepted as a stated limit."
# The rows of a row number are bound, in the checkpoint folder, to the identity of the run that
# wrote them; a trial is theirs only when its sealed record names that identity too.
MORE_THAN_ONE = "the checkpoint id and row number match more than one run"
NO_BINDING = "the checkpoint holds no record of the run that wrote the rows of row number"


def _bindings(root, ckpt="crashed"):
    return root.tmp / "ckpt" / ".s172_checkpoint" / ckpt / wob.STEP1_ROW_RUNS_DIRNAME


def _run_record_of(root, study, number=0):
    trial, = [t for t in wob.read_study_snapshot(root.tmp / "optuna_studies" / f"{study}.db")[2]
              if t.number == number]
    return trial.user_attrs[wob.STEP1_RUN_RECORD_ATTR]


def _by_row(c, row):
    return [t for t in c["published_trials"] if t["row_trial_number"] == row][0]


def test_s326_each_run_seals_its_own_identity_and_binds_its_row_numbers(root):
    _checkpoint_only(root, [(A2, 8), (B, 3)])
    first = [_run_record_of(root, root.studies[0], n)["run_identity"] for n in (0, 1)]
    c = root.run([(C, 2)], resume=root.studies[0], resume_checkpoint="crashed")
    second = _run_record_of(root, root.studies[0], 2)["run_identity"]
    assert first[0] == first[1] != second and all(wob._b123_is_run_identity(x) for x in first)
    files = {p.name: json.loads(p.read_text()) for p in _bindings(root).glob("*.json")}
    assert sorted(files) == ["1.json", "2.json", "3.json"]
    assert [files[f"{n}.json"]["run_identity"] for n in (1, 2, 3)] == [*first, second]
    assert all(wob._b123_seal_fits(b) and b["checkpoint_run_id"] == "crashed" for b in files.values())
    # a normal resume: the earlier run's trials are proven theirs and published from the file
    describes(_by_row(c, 1), A2, settings_source="settings_file", trial_number=0, **thresholds(A2))
    describes(_by_row(c, 2), B, settings_source="settings_file", trial_number=1, **thresholds(B))
    describes(_by_row(c, 3), C, settings_source="settings_file", trial_number=2, **thresholds(C))


def test_s326_lh_f1_the_rows_own_study_removed_reads_unavailable(root):
    """s320a F1: two runs given one id; the rows are R2's; R2's study file is removed. R1's trial
    names the same id and row number but not R2's run identity: never taken."""
    own, t = _with_a_look_alike(root, "checkpoint",
                                lambda s: (root.tmp / "optuna_studies" / f"{s}.db").unlink())
    why = _unproven(t)
    assert _found(0) in why and MORE_THAN_ONE in why and f"{root.studies[0]} trial 0" in why


def test_s326_lh_f2_a_study_put_back_from_an_older_copy_reads_unavailable(root):
    """s320a F2: one study, put back from a copy taken after R1 and before R2. The checkpoint binds
    row 2 to R2; the copy holds only R1's trial of row 2, sealed with R1's identity."""
    import shutil
    _checkpoint_only(root, [(B, 3)], run_id="ck")
    study = root.studies[0]
    ck, snap = root.tmp / "ckpt", root.tmp / "ckpt_before_r1"
    shutil.copytree(ck, snap, symlinks=True)
    _checkpoint_only(root, [(A2, 8)], resume=study, resume_checkpoint="ck")
    r1 = _run_record_of(root, study, 1)["run_identity"]
    copy = root.tmp / "study_after_r1.db"
    shutil.copy2(root.tmp / "optuna_studies" / f"{study}.db", copy)
    shutil.rmtree(ck)
    shutil.copytree(snap, ck, symlinks=True)                # R1's flush is lost
    _checkpoint_only(root, [(A, 8)], resume=study, resume_checkpoint="ck")
    r2 = _run_record_of(root, study, 2)["run_identity"]
    assert root.ordinals == [1, 2, 2] and r1 != r2
    assert json.loads((_bindings(root, "ck") / "2.json").read_text())["run_identity"] == r2
    shutil.copy2(copy, root.tmp / "optuna_studies" / f"{study}.db")
    c = root.run([(C, 0)], resume=study, resume_checkpoint="ck")
    why = _unproven(_by_row(c, 2))
    assert _found(0) in why and f"run {r2}" in why and MORE_THAN_ONE in why
    describes(_by_row(c, 1), B, settings_source="settings_file", **thresholds(B))   # P0's still found


def _unreadable_then(root):
    """s320a F3 set-up: the writer refuses because R2's study cannot be read, and names a retry."""
    own, t = _with_a_look_alike(
        root, "checkpoint",
        lambda s: (root.tmp / "optuna_studies" / f"{s}.db").write_bytes(b"not a database" * 99))
    assert "unreadable" in _unproven(t)
    j = json.loads(_settings(root, t["generation_id"])[0].read_text())
    return own, t, j


def test_s326_lh_f3_the_reader_s_retry_after_the_unreadable_study_is_removed(root):
    """s363a (owner 2026-12-14 08:13, F1): R1's readable record names the same id and row number
    under another run, so the writer seals NO retry (it sealed one before s363a); the reader looks
    nothing up, also after the unreadable study is removed."""
    own, t, j = _unreadable_then(root)
    refusal, = j["unavailable"]
    bound = json.loads((_bindings(root) / "1.json").read_text())["run_identity"]
    assert refusal["retry_checkpoint_run_id"] is None and refusal["retry_run_identity"] is None
    assert refusal["reason"].startswith(wob.B123_TWO_RUNS_BOUND_ROW + ":") and bound in refusal["reason"]
    assert MORE_THAN_ONE in refusal["reason"]                   # the lookup's own reason is kept
    (root.tmp / "optuna_studies" / f"{own}.db").unlink()
    why = _unproven(_entry())
    assert "looked up again" not in why and why == refusal["reason"]


def test_s326_lh_f3_the_retry_takes_the_rows_own_trial_by_its_run_identity(root):
    """Was (s326a): when the rows' own study can be read again, the retry finds R2's trial by the
    run identity the writer recorded, and once R1's study goes R2's trial is taken.
    s363a (owner 2026-12-14 08:13, F1): R1's record named the same id and row number under another
    run when the writer ran, so no retry is sealed and the rows stay unavailable, also after R1's
    study goes. This late recovery is what the F1 fix gives up (READY_s363a, F1 cost)."""
    import shutil
    saved = root.tmp / "r2_saved.db"

    def unreadable(s):
        db = root.tmp / "optuna_studies" / f"{s}.db"
        shutil.copy2(db, saved)
        db.write_bytes(b"not a database" * 99)
    own, t = _with_a_look_alike(root, "checkpoint", unreadable)
    assert "unreadable" in _unproven(t)
    shutil.copy2(saved, root.tmp / "optuna_studies" / f"{own}.db")
    assert MORE_THAN_ONE in _unproven(_entry())
    _drop_study(root, 0)                                         # R1's study goes
    later = _entry()
    assert later["settings_source"] == "unavailable" and "looked up again" not in _unproven(later)
    assert _unproven(later).startswith(wob.B123_TWO_RUNS_BOUND_ROW + ":")


@pytest.mark.parametrize("value", [None, "x", 7, "G" * 32], ids=["none", "short", "number", "not_hex"])
def test_s326_a_retry_without_a_usable_run_identity_is_damage(root, value):
    own, t, j = _unreadable_then(root)
    # s363a: this set-up no longer seals a retry (F1), so the retry id is written in by hand
    j["unavailable"][0]["retry_checkpoint_run_id"] = "crashed"
    j["unavailable"][0]["retry_run_identity"] = value
    _rehash(root, t["generation_id"], json.dumps(j).encode())
    assert "settings file is damaged" in _unproven(_entry())


def test_s326_a_refusal_without_a_retry_names_no_run_identity(root):
    _checkpoint_only(root, [(A2, 8)])
    (_bindings(root) / "1.json").unlink()
    c = root.run([(C, 0)], resume=root.studies[0], resume_checkpoint="crashed")
    gid = c["published_generation_id"]
    j = json.loads(_settings(root, gid)[0].read_text())
    refusal = [r for r in j["unavailable"] if r["row_trial_number"] == 1][0]
    assert refusal["retry_checkpoint_run_id"] is None and refusal["retry_run_identity"] is None
    refusal["retry_run_identity"] = "a" * 32
    _rehash(root, gid, json.dumps(j).encode())
    assert "settings file is damaged" in _unproven(_by_row(wob.describe_published_generation(), 1))


def test_s326_rows_without_a_binding_read_unavailable_and_nothing_is_looked_up(root):
    _checkpoint_only(root, [(A2, 8)])
    (_bindings(root) / "1.json").unlink()
    c = root.run([(C, 0)], resume=root.studies[0], resume_checkpoint="crashed")
    why = _unproven(_by_row(c, 1))
    assert NO_BINDING in why and "studies on disk" not in why


def _reseal(b, **change):
    return wob._b123_sealed({**{k: v for k, v in b.items() if k != "record_sha256"}, **change})


BINDING_DAMAGE = {
    "identity_edited": lambda b: {**b, "run_identity": "0" * 32},             # seal no longer fits
    "other_row": lambda b: _reseal(b, record_trial_number=2),
    "other_checkpoint": lambda b: _reseal(b, checkpoint_run_id="other"),
    "extra_field": lambda b: _reseal(b, note="x"),
    "field_gone": lambda b: wob._b123_sealed({k: v for k, v in b.items()
                                              if k not in ("record_sha256", "study_name")}),
    "bad_identity": lambda b: _reseal(b, run_identity="z" * 32),
    "other_schema": lambda b: _reseal(b, schema="v0"),
    "not_json": lambda b: "not json",
}


@pytest.mark.parametrize("how", list(BINDING_DAMAGE))
def test_s326_a_damaged_binding_makes_the_rows_unavailable(root, how):
    _checkpoint_only(root, [(A2, 8)])
    path = _bindings(root) / "1.json"
    out = BINDING_DAMAGE[how](json.loads(path.read_text()))
    path.write_text(out if isinstance(out, str) else json.dumps(out))
    c = root.run([(C, 0)], resume=root.studies[0], resume_checkpoint="crashed")
    why = _unproven(_by_row(c, 1))
    assert "the checkpoint's record of the run that wrote these rows is damaged" in why, why


def test_s326_a_well_formed_binding_to_another_run_takes_nothing(root):
    """A binding re-sealed to a run that has no trial on disk: no trial is the rows' own."""
    _checkpoint_only(root, [(A2, 8)])
    path = _bindings(root) / "1.json"
    path.write_text(json.dumps(_reseal(json.loads(path.read_text()), run_identity="0" * 32)))
    c = root.run([(C, 0)], resume=root.studies[0], resume_checkpoint="crashed")
    why = _unproven(_by_row(c, 1))
    assert _found(0) in why and MORE_THAN_ONE in why


def test_s326_a_binding_that_cannot_be_written_is_a_record_failure(root):
    def boom(*a, **k):
        raise OSError("disk full")
    with root.mp.context() as m:
        m.setattr(wob, "write_row_run_binding", boom)
        c = root.run([(A, 8)])
    assert root.ordinals == [1]                                 # the sieve still ran
    why = _unproven(c["published_trials"][0])
    assert "could not be stored" in why and "disk full" in why
    trial, = wob.read_study_snapshot(root.tmp / "optuna_studies" / f"{root.studies[0]}.db")[2]
    assert wob.STEP1_RUN_RECORD_ATTR not in trial.user_attrs   # no record without its binding


@pytest.mark.parametrize("how", ["gone", "not_hex", "other_run"])
def test_s326_a_record_whose_run_identity_is_gone_or_another_is_never_taken(root, how):
    change = {"gone": lambda r: r.pop("run_identity") and None,
              "not_hex": lambda r: r.update(run_identity="z" * 32),
              "other_run": lambda r: r.update(run_identity="0" * 32)}[how]
    own, t = _with_a_look_alike(root, "checkpoint", lambda s: _edit_record(root, s, change))
    why = _unproven(t)
    assert f"{own} trial 0: {NAMES}" in why
    assert (MORE_THAN_ONE if how == "other_run" else "damaged inside") in why


def test_s326_the_lookup_needs_the_rows_run_identity(root):
    root.run([(A, 8)])
    group, = wob._b123_row_groups()[2]
    for missing in (None, "", "x" * 32, 7):
        assert wob._B123Studies().settings(group, "crashed", missing) == (
            None, "studies not usable (ValueError: no run identity of the rows)")
    with pytest.raises(TypeError):
        wob._b123_judge(group, None, {}, datetime.now(timezone.utc), "crashed")   # identity required
    with pytest.raises(ValueError):
        wob.step1_run_record(wo.WindowConfig(**{k: A[k] for k in WINDOW}, sessions=["midday"]),
                             record_trial_number=1, seed_start=0, seed_count=1,
                             test_both_modes=False, forward_threshold=0.5, reverse_threshold=0.5,
                             checkpoint_run_id="c", run_identity=None)


def test_s326_writer_and_reader_apply_one_rule(root):
    """Both go through _B123Studies.settings with the run identity the checkpoint bound."""
    calls, real = [], wob._B123Studies.settings

    def spy(self, group, ckpt, identity):
        calls.append((ckpt, identity))
        return real(self, group, ckpt, identity)
    with root.mp.context() as m:
        m.setattr(wob._B123Studies, "settings", spy)
        own, t, j = _unreadable_then(root)
        bound = json.loads((_bindings(root) / "1.json").read_text())["run_identity"]
        _entry()
    assert calls and set(calls) == {("crashed", bound)}


# ---- F5 (attack s320a): the skip bounds the kernel can hold
@pytest.mark.parametrize("change, named", [
    ({"skip_max": 2 ** 31}, "skip_max=2147483648"),
    ({"skip_max": 2 ** 31 + 5}, "skip_max=2147483653"),
    ({"skip_max": 2 ** 32 + 5}, "skip_max=4294967301"),
    ({"skip_min": 2 ** 31, "skip_max": 2 ** 31}, "skip_min=2147483648"),
    ({"skip_min": 2 ** 32 + 5, "skip_max": 2 ** 32 + 7}, "skip_min=4294967301"),
], ids=["max_2p31", "max_2p31_plus5", "max_2p32_plus5", "both_2p31", "both_2p32"])
def test_s326_f5_a_skip_bound_outside_int32_is_refused_before_any_coordinator(root, change, named):
    with pytest.raises(wo.IncompletePublishedSettingsError) as e:
        _reuse(root, {**NO_SKIP, "forward_threshold": 0.5, **change})
    assert named in str(e.value) and "from 0 to 2147483646" in str(e.value), str(e.value)
    assert root.seen == {}


def test_s326_f5_the_largest_int32_is_dispatched(root):
    """[s367a, owner 2026-12-14 08:53] the --config-file ceiling is now 2^31-2 (the kernel loop does
    not end at 2^31-1): 2^31-2 is dispatched; 2^31-1 is refused before any coordinator."""
    seen = _reuse(root, {**NO_SKIP, "forward_threshold": 0.5, "skip_min": 2 ** 31 - 2,
                         "skip_max": 2 ** 31 - 2})
    assert (seen["config"].skip_min, seen["config"].skip_max) == (2 ** 31 - 2, 2 ** 31 - 2)


def test_s326_f5_the_bound_is_the_worker_s_int32_cast():
    src = (Path(__file__).resolve().parents[1] / "sieve_gpu_worker.py").read_text()
    assert "cp.int32(skip_min), cp.int32(skip_max)," in src
    assert wo._B123_SKIP_INT32_MAX == int(np.iinfo(np.int32).max)


def test_s326_a_run_without_a_checkpoint_folder_binds_nothing_and_reads_unavailable(root):
    """A context without a checkpoint folder (the random screen's stand-in has none): every
    binding fails as a record failure; the sieve runs; the rows read unavailable, named."""
    real = wif._b123_bind_row_number

    def no_folder(chunk, ordinal, trial):
        chunk.checkpoint_dir = None
        return real(chunk, ordinal, trial)
    with root.mp.context() as m:
        m.setattr(wif, "_b123_bind_row_number", no_folder)
        c = root.run([(A, 8)])
    assert root.ordinals == [1]
    why = _unproven(c["published_trials"][0])
    assert "could not be stored" in why and "no checkpoint folder is known" in why
