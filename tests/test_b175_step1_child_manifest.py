"""Synthetic WATCHER handoff and real Step 1 dataset admission for B175."""

from dataclasses import replace
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))  # test_watcher_b109_loopback, imported below

from database_system import DistributedPRNGDatabase
from miner import dataset_authority as da
from test_watcher_b109_round_b import shipped  # noqa: F401  the shipped policy on made-up versions
from utils.step1_search_ledger import compare_configuration

MARKER = "--require-parent-manifest"
ENV_KEY = "TFM_STEP1_PARENT_MANIFEST_SHA256"
RECORD_KEY = "TFM_STEP1_PARENT_FROZEN_DATASET"
ROOT = Path(__file__).resolve().parents[1]

REAL_FLEET_PREFLIGHT = da.fleet_preflight


@pytest.fixture
def publication(tmp_path):
    def publish(day, rows, predecessor):
        payload = json.dumps([{"draw_index": i, "draw": i} for i in range(rows)]).encode()
        digest = hashlib.sha256(payload).hexdigest()
        stamp = f"202612{day:02d}T000000000000Z"
        version = f"daily3-{stamp}-{digest[:12]}"
        filename = f"{version}.json"
        (tmp_path / filename).write_bytes(payload)
        manifest = dict(
            manifest_schema_version=1, version_id=version, filename=filename,
            sha256=digest, size_bytes=len(payload), record_count=rows,
            dataset_lineage_id="synthetic-b175", published_utc=stamp,
            predecessor_sha256=predecessor, first_draw=None, last_draw=None,
        )
        return json.dumps(manifest).encode(), digest

    first, first_sha = publish(1, 2, None)
    second, _ = publish(2, 3, first_sha)
    pointer = tmp_path / da.POINTER_MANIFEST_NAME
    pointer.write_bytes(first)
    alias = tmp_path / da.LEGACY_ALIAS_NAME
    alias.write_text("[]")
    da.clear_frozen_dataset()
    try:
        yield SimpleNamespace(pointer=pointer, first=first, second=second,
                              alias=alias, parent=da.resolve_dataset_path(str(alias)), publish=publish)
    finally:
        da.clear_frozen_dataset()


@pytest.fixture
def watcher_freeze():
    from agents import watcher_agent
    return watcher_agent.p05_freeze_dataset


@pytest.fixture
def watcher(monkeypatch, tmp_path, publication, watcher_freeze):
    from agents import watcher_agent as watcher_module
    from agents.watcher_applied_record import AppliedRecorder
    from agents import watcher_step2_pin
    import database_system
    from utils import step1_search_ledger, step2_config

    monkeypatch.chdir(tmp_path)
    (tmp_path / "run_scorer_meta_optimizer.sh").write_text("--step2-config-mode)\n")
    scorer_params = dict(residue_mod_1=8, residue_mod_2=100, residue_mod_3=1000, max_offset=5,
                         temporal_window_size=60, temporal_num_windows=4, min_confidence_threshold=0.1)
    monkeypatch.setattr(step2_config, "declared_search_space", lambda: {
        key: {"type": "categorical", "choices": [value]} for key, value in scorer_params.items()
    })

    parent = publication.parent
    monkeypatch.setattr(watcher_module, "p05_freeze_dataset", lambda **kw: parent)
    monkeypatch.setattr(da, "_active_execution_set", lambda: None)
    monkeypatch.setattr(da, "load_provisioning_nodes", lambda *a: [object()])
    monkeypatch.setattr(da, "fleet_preflight", lambda *a: [])
    monkeypatch.setattr(da, "write_run_provenance", lambda *a, **kw: None)
    search = SimpleNamespace(search_id="synthetic-search", dataset_version_id=parent.version_id,
                             dataset_sha256=parent.sha256, chunk_seeds=100, range_end_exclusive=100)
    selection = SimpleNamespace(state="ready", search=search, next_seed_start=0)
    monkeypatch.setattr(database_system, "DistributedPRNGDatabase", lambda: SimpleNamespace(
        select_step1_search=lambda *a, **kw: selection))
    monkeypatch.setattr(watcher_module, "step1_presented_configuration", lambda *a: {})
    monkeypatch.setattr(step1_search_ledger, "compare_configuration", lambda *a: [])

    agent = object.__new__(watcher_module.WatcherAgent)
    agent.config = watcher_module.WatcherConfig(
        manifests_dir=str(ROOT / "agent_manifests"), force_steps={1, 2, 3},
    )
    agent._ensure_execution_set = lambda params: None
    agent._run_preflight_check = lambda step: (True, "synthetic")
    agent._hand_down_rig_profile = lambda env, step: env.update(TFM_RIG_PROFILE="synthetic")
    agent._write_progress_atomic = lambda *a, **kw: None
    agent._run_post_step_cleanup = lambda step: None
    agent._find_results = lambda step: None
    agent._n1_record = AppliedRecorder(str(tmp_path / "applied"), 1)
    launches = []

    def popen(cmd, *, env, **kwargs):
        launches.append((list(cmd), env))
        if "run_scorer_meta_optimizer.sh" in cmd:
            step2_config.write_config_and_pin(
                scorer_params, watcher_step2_pin.CONFIG_FILE, producer={},
                inputs={"survivors_npz": {"sha256": "0" * 64}},
            )
        return SimpleNamespace(
            pid=1234, stdout=io.StringIO(), poll=lambda: 0, returncode=0,
        )

    monkeypatch.setattr(watcher_module.subprocess, "Popen", popen)
    return agent, launches


@pytest.fixture
def child(monkeypatch, publication):
    import execution_set
    import window_optimizer as optimizer

    monkeypatch.chdir(publication.pointer.parent)
    calls = []
    node = SimpleNamespace(node_id="synthetic-node")
    xset = SimpleNamespace(
        remote_execution=False, describe=lambda: "synthetic", rig_profile="synthetic",
        partial=False, set_id=lambda: "synthetic", dataset_verification_targets=lambda: [node],
    )
    monkeypatch.setattr(execution_set, "resolve_execution_set", lambda **kw: xset)
    monkeypatch.setattr(execution_set, "freeze_execution_set", lambda value: value)
    monkeypatch.setattr(da, "load_provisioning_nodes", lambda *a: [node])
    monkeypatch.setattr(da, "fleet_preflight", lambda frozen, nodes: calls.append(("fleet", frozen)) or [])
    def record_provenance(label, frozen, records, **kwargs):
        calls.append(("provenance", da.run_provenance_record(
            label, frozen, records, fleet_status=kwargs["fleet_status"],
        )["frozen_dataset"]))

    monkeypatch.setattr(da, "write_run_provenance", record_provenance)
    monkeypatch.setattr(optimizer, "BAYESIAN_AVAILABLE", True)

    actual_bayesian = optimizer.run_bayesian_optimization

    def start(**kwargs):
        calls.append(("study_entry", kwargs["lottery_file"]))
        return {"best_score": 0.0}

    monkeypatch.setattr(optimizer, "run_bayesian_optimization", start)
    monkeypatch.setattr(optimizer, "MultiGPUCoordinator", lambda *a, **kw: pytest.fail("dispatch"))
    monkeypatch.setattr(optimizer, "__file__", str(publication.pointer.parent / "window_optimizer.py"))

    def run(*, marked=True, dataset=publication.parent.path, argv=None):
        options = argv if argv is not None else [
            "window_optimizer.py", "--lottery-file", dataset, "--strategy", "bayesian",
        ]
        if marked and MARKER not in options:
            options = [*options, MARKER]
        monkeypatch.setattr(sys, "argv", options)
        optimizer.main()

    run.actual_bayesian = actual_bayesian
    return run, calls


def test_stable_handoff_and_applied_argv(monkeypatch, tmp_path, watcher, child, publication):
    agent, launches = watcher
    run, calls = child
    agent.config.step1_manifest_pin = True
    monkeypatch.setenv(ENV_KEY, "stale")
    assert agent.run_step(1, {"window_trials": 1})["success"]
    [(argv, env)] = launches
    calls.clear()  # WATCHER's own dataset gate shares the child fixture's stand-ins.
    # On base the captured argv has neither of the new options.
    with monkeypatch.context() as child_env:
        child_env.setenv(ENV_KEY, env[ENV_KEY])
        child_env.setenv(RECORD_KEY, env.get(RECORD_KEY, ""))
        run(marked=False, argv=argv[1:])
    parent_digest = publication.parent.manifest_sha256
    assert calls[1][0] == "provenance"
    assert calls[1][1]["manifest_sha256"] == parent_digest
    assert calls[2][0] == "study_entry"
    assert MARKER in argv
    assert env[ENV_KEY] == parent_digest
    assert json.loads(env[RECORD_KEY]) == publication.parent.to_provenance()
    assert RECORD_KEY not in os.environ
    assert os.environ[ENV_KEY] == "stale"
    argv_digest = hashlib.sha256(json.dumps(
        argv, sort_keys=True, separators=(",", ":"),
    ).encode()).hexdigest()
    rows = [json.loads(line) for line in (
        tmp_path / "applied" / "watcher_applied_params.jsonl"
    ).read_text().splitlines()]
    assert any(row["argv_sha256"] == argv_digest for row in rows)


@pytest.mark.parametrize("step", [1, 2, 3])
def test_off_mode_launch_preserves_inherited_environment(monkeypatch, watcher, step):
    agent, launches = watcher
    if step != 1:
        agent.config.step1_manifest_pin = True
    monkeypatch.setenv(ENV_KEY, "stale")
    monkeypatch.setenv(RECORD_KEY, "stale frozen record")
    expected = dict(os.environ, PYTHONUNBUFFERED="1")
    if step != 1:
        expected["TFM_RIG_PROFILE"] = "synthetic"
    result = agent.run_step(step)
    assert result["success"], result
    [(argv, env)] = launches
    assert MARKER not in argv
    assert env == expected


def test_parent_refuses_alternate_named_version(watcher, publication):
    agent, launches = watcher
    agent.config.step1_manifest_pin = True
    alternate = publication.pointer.parent / json.loads(publication.second)["filename"]
    result = agent.run_step(1, {"lottery_file": str(alternate)})
    assert result["blocked_by"] == "step1_manifest_pin_invalid"
    assert "STEP1_MANIFEST_PIN_INVALID: lottery_file must equal the frozen dataset path" in result["error"]
    assert not launches


def hand_down(monkeypatch, frozen):
    monkeypatch.setenv(ENV_KEY, frozen.manifest_sha256)
    monkeypatch.setenv(RECORD_KEY, json.dumps(frozen.to_provenance()))


@pytest.mark.parametrize(("condition", "code"), [
    ("missing", "STEP1_MANIFEST_VERSION_MISSING"),
    ("damaged", "STEP1_MANIFEST_VERSION_DAMAGED"),
    ("different_sum", "STEP1_MANIFEST_MISMATCH dataset_digest"),
    ("missing_lock", "STEP1_MANIFEST_PIN_INVALID missing_lock"),
    ("malformed_lock", "STEP1_MANIFEST_PIN_INVALID malformed_lock"),
    ("malformed_digest", "STEP1_MANIFEST_PIN_INVALID digest"),
    ("different_manifest", "STEP1_MANIFEST_MISMATCH manifest_digest"),
    ("outside_folder", "STEP1_MANIFEST_PIN_INVALID dataset_folder"),
    ("escaped_link", "STEP1_MANIFEST_PIN_INVALID dataset_folder"),
    ("unversioned", "STEP1_MANIFEST_PIN_INVALID dataset_name"),
    ("different_path", "STEP1_MANIFEST_PIN_INVALID dataset_path"),
])
def test_child_refuses_unusable_pin(monkeypatch, capsys, publication, child, condition, code):
    run, calls = child
    frozen = publication.parent
    dataset = Path(frozen.path)
    publication.pointer.write_bytes(publication.second)
    if condition == "missing":
        dataset.unlink()
    elif condition == "damaged":
        dataset.write_text("{broken")
    elif condition == "different_sum":
        # Same JSON value, size and number of draws. Only the byte digest differs.
        raw = dataset.read_bytes()
        dataset.write_bytes(raw.replace(b": 0", b" :0", 1))
        assert dataset.stat().st_size == frozen.size_bytes
    elif condition in ("outside_folder", "escaped_link"):
        other = dataset.parent / "elsewhere" / dataset.name
        other.parent.mkdir()
        other.write_bytes(dataset.read_bytes())
        if condition == "escaped_link":
            dataset.unlink()
            dataset.symlink_to(other)
        else:
            dataset = other
            frozen = replace(frozen, path=str(other))
    elif condition == "unversioned":
        dataset = dataset.with_name("synthetic.json")
        dataset.write_text("[]")
        frozen = replace(frozen, path=str(dataset), filename=dataset.name)
    elif condition == "different_path":
        dataset = dataset.with_name(json.loads(publication.second)["filename"])
    hand_down(monkeypatch, frozen)
    if condition == "missing_lock":
        monkeypatch.delenv(RECORD_KEY)
    elif condition == "malformed_lock":
        monkeypatch.setenv(RECORD_KEY, "{")
    elif condition == "malformed_digest":
        monkeypatch.setenv(ENV_KEY, frozen.manifest_sha256.upper())
    elif condition == "different_manifest":
        monkeypatch.setenv(ENV_KEY, hashlib.sha256(publication.second).hexdigest())

    with pytest.raises(SystemExit) as refused:
        run(dataset=str(dataset))
    assert refused.value.code == 2
    error = capsys.readouterr().err
    assert f"DATASET_AUTHORITY_P0_5: {code}\n" in error
    assert frozen.manifest_sha256 not in error and str(dataset) not in error
    assert not calls


def test_off_child_admits_immutable_version_after_release(monkeypatch, child, publication):
    run, calls = child
    monkeypatch.setenv(ENV_KEY, "stale")
    publication.pointer.write_bytes(publication.second)
    run(marked=False)
    name, frozen = calls[1]
    assert name == "provenance"
    assert frozen["sha256"] == publication.parent.sha256
    assert frozen["manifest_sha256"] is None
    assert frozen["beside_pointer_status"] == "not_this_version"


@pytest.mark.parametrize("pointer_state", ["new_release", "unreadable", "absent"])
def test_child_runs_on_watcher_version(monkeypatch, child, publication, pointer_state):
    from window_optimizer import _step1_dataset_precheck
    # These optional modules import GPU backends at module initialization.
    for name in ("sieve_filter", "persistent_worker_coordinator", "zmq_sqlite_coordinator"):
        monkeypatch.setitem(sys.modules, name, None)
    from window_optimizer_integration_final import _checkpoint_dataset_identity

    run, calls = child
    frozen = publication.parent
    hand_down(monkeypatch, frozen)
    if pointer_state == "new_release":
        publication.pointer.write_bytes(publication.second)
    elif pointer_state == "unreadable":
        publication.pointer.unlink()
        publication.pointer.mkdir()
    else:
        publication.pointer.unlink()

    real_open = open

    def deny_pointer(path, *args, **kwargs):
        assert os.fspath(path) != str(publication.pointer), "child read the live pointer"
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(da, "open", deny_pointer, raising=False)
    run()
    assert calls == [
        ("fleet", frozen), ("provenance", frozen.to_provenance()),
        ("study_entry", frozen.path),
    ]
    assert da.get_frozen_dataset() == frozen
    raw, actual, expected = _step1_dataset_precheck(frozen.path, "synthetic-output.json")
    assert len(json.loads(raw)) == frozen.record_count
    assert actual == expected == frozen.sha256
    assert _checkpoint_dataset_identity(frozen.path) == (
        frozen.version_id, frozen.filename, frozen.sha256,
    )


def test_watcher_cli_wires_switch_without_launch(monkeypatch, tmp_path):
    from agents import watcher_agent

    monkeypatch.chdir(tmp_path)
    configs = []
    monkeypatch.setattr(watcher_agent, "WatcherAgent", configs.append)
    monkeypatch.setattr(sys, "argv", ["watcher_agent.py", "--step1-manifest-pin"])
    watcher_agent.main()
    assert len(configs) == 1
    assert configs[0].step1_manifest_pin is True


def test_finished_split_and_study_inputs_use_locked_version(
        monkeypatch, tmp_path, publication, child):
    import database_system
    import window_optimizer as optimizer
    from miner.range_miner_worker import load_residue_window
    from utils import gate_reservation
    from utils import checkpoint_folder_lock

    for name in ("sieve_filter", "persistent_worker_coordinator", "zmq_sqlite_coordinator"):
        monkeypatch.setitem(sys.modules, name, None)
    import window_optimizer_integration_final as integration
    import window_optimizer_bayesian as bayesian

    run, calls = child
    monkeypatch.setattr(optimizer, "run_bayesian_optimization", run.actual_bayesian)
    monkeypatch.setattr(optimizer, "COORDINATOR_AVAILABLE", True)
    monkeypatch.setattr(integration, "add_window_optimizer_to_coordinator", lambda: None)
    monkeypatch.setattr(bayesian, "describe_published_generation", lambda: {"published_trials": []})
    monkeypatch.setattr(gate_reservation, "check_range", lambda *a, **kw: None)
    monkeypatch.setattr(checkpoint_folder_lock, "guard_run_write", lambda *a, **kw: None)
    monkeypatch.setattr(database_system, "DistributedPRNGDatabase", lambda: SimpleNamespace(
        update_exhaustive_progress=lambda **kw: None,
    ))

    frozen = publication.parent
    config = dict(window_size=2, offset=0, skip_min=0, skip_max=0, sessions=[])

    def synthetic_study(**kwargs):
        assert kwargs["dataset_path"] == frozen.path
        assert kwargs["resume_study"] and kwargs["study_name"] == "synthetic-study"
        assert kwargs["step1_search_id"] == "synthetic-search"
        assert integration._checkpoint_dataset_identity(kwargs["dataset_path"]) == (
            frozen.version_id, frozen.filename, frozen.sha256,
        )
        assert integration._miner_residues_for_config(
            SimpleNamespace(**config), kwargs["dataset_path"],
        ) == load_residue_window(frozen.path, 2, [], 0) == [0, 1]
        return {"best_config": config, "best_score": 0.0}

    monkeypatch.setattr(optimizer, "MultiGPUCoordinator", lambda **kw: SimpleNamespace(
        optimize_window=synthetic_study,
    ))
    hand_down(monkeypatch, frozen)
    publication.pointer.write_bytes(publication.second)
    output = tmp_path / "finished.json"
    run(argv=["window_optimizer.py", "--lottery-file", frozen.path, "--strategy", "bayesian",
              "--output", str(output), "--resume-study", "--study-name", "synthetic-study",
              "--step1-search-id", "synthetic-search", "--max-seeds", "100"])
    assert calls[-1] == ("provenance", frozen.to_provenance())
    metadata = json.loads(output.read_text())["agent_metadata"]
    [source] = metadata["inputs"]
    assert source["file"] == frozen.path
    assert source["hash"] == source["split_read_hash"] == "sha256:" + frozen.sha256
    assert json.loads((tmp_path / "train_history.json").read_text()) == [0]
    assert json.loads((tmp_path / "holdout_history.json").read_text()) == [1]


@pytest.fixture
def restart_search(monkeypatch, tmp_path, watcher, watcher_freeze, publication):
    import database_system
    from agents import watcher_agent as wa
    from utils import step1_search_ledger as ledger

    template, launches = watcher
    monkeypatch.setattr(wa, "REPO_ROOT", str(tmp_path))
    monkeypatch.setattr(wa, "p05_freeze_dataset", watcher_freeze)
    monkeypatch.setattr(database_system, "DistributedPRNGDatabase",
                        DistributedPRNGDatabase)
    monkeypatch.setattr(ledger, "compare_configuration", compare_configuration)
    monkeypatch.setattr(ledger, "_utc_now", lambda: "2026-12-01T00:00:00Z")
    monkeypatch.setattr(ledger.uuid, "uuid4", lambda: SimpleNamespace(hex="synthetic-id"))
    monkeypatch.setattr(wa, "step1_presented_configuration", lambda params, pin:
                        ledger.presented_configuration(params, pin, {}, [["midday"]]))
    preflights, fleets, provenance, given = [], [], [], []
    monkeypatch.setattr(da, "fleet_preflight",
                        lambda frozen, nodes: fleets.append(frozen.path) or [])
    monkeypatch.setattr(da, "write_run_provenance",
                        lambda label, frozen, *a, **kw: provenance.append((label, frozen.path))
                        or given.append(kw["extra"]["dataset_files"]))

    knobs = dict(prng_type="java_lcg", test_both_modes=True, window_trials=2,
                 max_seeds=10, study_name="synthetic-study")

    def new_agent(*, on=True):
        agent = object.__new__(wa.WatcherAgent)
        agent.__dict__.update(template.__dict__)
        agent._n1_record = None
        agent.config = replace(template.config)
        if hasattr(agent.config, "step1_manifest_pin"):
            agent.config.step1_manifest_pin = on
        else:
            assert not on
        agent._run_preflight_check = lambda step: preflights.append(
            (step, getattr(da.get_frozen_dataset(), "path", None))) or (True, "synthetic")
        return agent

    def open_search(frozen=publication.parent, *, family="java_lcg", both_modes=True, **changes):
        final = wa._step1_cli_final_params(
            template, {**knobs, "prng_type": family, "test_both_modes": both_modes}, None)
        cfg = wa.step1_presented_configuration(final, None)
        search, _ = ledger.Step1SearchLedger().open_search(
            configuration=cfg, range_start=0, range_end_exclusive=25,
            dataset=dict(dataset_version_id=frozen.version_id,
                         dataset_sha256=frozen.sha256,
                         input_manifest_sha256=frozen.manifest_sha256,
                         dataset_lineage_id=frozen.dataset_lineage_id),
            opened_reason="operator", opened_by_ref="synthetic", repository_commit="synthetic")
        if changes:
            # Inject an impossible-on-open record while restoring the exact append-only schema.
            import sqlite3
            with sqlite3.connect("prng_analysis.db") as conn:
                conn.execute(f"DROP TRIGGER {ledger.T_SEARCH}_no_update")
                conn.execute(f"UPDATE {ledger.T_SEARCH} SET "
                             + ", ".join(f"{key}=?" for key in changes)
                             + " WHERE search_id=?", (*changes.values(), search.search_id))
                conn.execute(ledger._trigger_sql(ledger.T_SEARCH, "UPDATE"))
        return search

    return SimpleNamespace(agent=new_agent, open=open_search, knobs=knobs, launches=launches,
                           fleets=fleets, preflights=preflights, provenance=provenance, given=given,
                           root=tmp_path, ledger=ledger)


def _ledger_rows(ledger):
    import sqlite3
    with sqlite3.connect("prng_analysis.db") as conn:
        return {table: conn.execute(f"SELECT * FROM {table} ORDER BY rowid").fetchall()
                for table in ledger.ALL_TABLES}


def _credit_synthetic_chunk(ledger, argv):
    def arg(flag):
        return argv[argv.index(flag) + 1]

    search_id = arg("--step1-search-id")
    start = int(arg("--seed-start"))
    end = start + int(arg("--max-seeds"))
    study = arg("--study-name")
    assert "--resume-study" in argv
    db = ledger.Step1SearchLedger()
    db.chunk_open(search_id=search_id, seed_start=start, seed_end_exclusive=end,
                  study_name=study, study_trials_at_open=start // 5, budget_target=2,
                  checkpoint_run_id=f"synthetic-{start}")
    chunk = db.chunk_id_for(search_id, start, end)
    db._insert_idempotent(ledger.T_LINK, "coverage_id", db._link_row(
        search_id=search_id, chunk_id=chunk, coverage_id=f"synthetic-{start}",
        prng_base="java_lcg", modes=["constant", "variable"], iv=(start, end),
        generation_id=f"synthetic-{start}",
        counts=dict(complete=2, pruned=0, fail=0, other=0)))
    return start, end, study, search_id, chunk


@pytest.mark.parametrize("release_at", [(1,), (0, 1, 2, 3), (1, 2, 3)])
def test_open_search_restart_by_chunk(monkeypatch, restart_search, publication, release_at):
    import multiprocessing

    h = restart_search
    parent = publication.parent
    monkeypatch.setattr(da, "_utc_now_iso", lambda: "2026-12-01T00:00:00Z")
    ctx = multiprocessing.get_context("fork")

    (h.root / "agent_manifests").mkdir()
    manifest = ROOT / "agent_manifests" / "trse.json"
    (h.root / "agent_manifests" / manifest.name).write_bytes(manifest.read_bytes())

    def start(agent, step):
        from trse_context_io import build_context_identity, dataset_identity, load_accepted_context

        agent.config.force_steps = {0, 1, 2, 3, 6}
        if step != 1:
            assert agent.run_step(step, h.knobs)["success"]
            argv, _ = h.launches[-1]
            if step == 0:
                assert parent.path in argv
            if step == 6:  # the run's own version: the newest published one
                assert da.resolve_pointer(str(publication.pointer)).path in argv
            if step == 0:
                def value(flag):
                    return argv[argv.index(flag) + 1]

                identity = build_context_identity(dataset_identity(value("--lottery-data")),
                                                  int(value("--k-clusters")),
                                                  int(value("--recommended-window-size")),
                                                  "1.15.0", "synthetic")
                context = {"trse_version": "1.15.0", "context_identity": identity}
                output = Path(value("--output"))
                output.write_text(json.dumps(context))
                assert load_accepted_context(str(output)) == context

    def play(releases):
        agent = h.agent()
        chunks = []

        def advance(agent, i):
            result = agent.run_step(1, h.knobs)
            if i == 3:
                assert result["blocked_by"] == "step1_search_complete", result
                return result
            assert result["success"], result
            argv, env = h.launches[-1]
            locked = json.loads(env[RECORD_KEY])
            assert argv[argv.index("--lottery-file") + 1] == parent.path
            assert (locked["version_id"], locked["sha256"], env[ENV_KEY]) == (
                parent.version_id, parent.sha256, parent.manifest_sha256)
            assert h.fleets[-1] == parent.path
            credit = _credit_synthetic_chunk(h.ledger, argv)
            return credit, argv, locked, env[ENV_KEY], env.get("TFM_RIG_PROFILE")

        def restarted(send, i):
            da.clear_frozen_dataset()
            fresh = h.agent()
            start(fresh, (0, 1, 2, 6)[i])
            send.send(advance(fresh, i))

        for i in range(4):
            if i in releases:
                previous = json.loads(publication.pointer.read_bytes())
                released, _ = publication.publish(2 + i, 3 + i, previous["sha256"])
                publication.pointer.write_bytes(released)
                read, send = ctx.Pipe(duplex=False)
                proc = ctx.Process(target=restarted, args=(send, i))
                proc.start()
                send.close()
                proc.join(15)
                if proc.is_alive():
                    proc.kill()
                    proc.join()
                assert proc.exitcode == 0
                chunks.append(read.recv())
                read.close()
            else:
                start(agent, (0, 1, 2, 6)[i] if not releases else 1)
                chunks.append(advance(agent, i))
        return chunks, _ledger_rows(h.ledger)

    (h.root / "baseline").mkdir()
    (h.root / "baseline" / "run_scorer_meta_optimizer.sh").write_text("--step2-config-mode)\n")
    monkeypatch.chdir(h.root / "baseline")
    h.open()
    baseline = play(())
    da.clear_frozen_dataset()
    (h.root / "restarted").mkdir()
    (h.root / "restarted" / "run_scorer_meta_optimizer.sh").write_text("--step2-config-mode)\n")
    monkeypatch.chdir(h.root / "restarted")
    h.open()
    assert play(release_at) == baseline


@pytest.mark.parametrize("condition,reason", [
    ("missing", "VERSION_MISSING"),
    ("damaged", "VERSION_DAMAGED"),
    ("digest", "DIGEST_MISMATCH"),
    ("no_version", "VERSION_UNRECORDED"),
    ("no_sum", "DIGEST_UNRECORDED"),
    ("no_manifest", "MANIFEST_UNRECORDED"),
    ("outside", "VERSION_OUTSIDE_DATASET_FOLDER"),
    ("outside_link", "VERSION_OUTSIDE_DATASET_FOLDER"),
    ("bad_name", "VERSION_NAME_INVALID"),
])
def test_restart_refuses_invalid_search_version(restart_search, publication, condition, reason):
    h = restart_search
    path = Path(publication.parent.path)
    changes = {}
    if condition == "missing":
        path.unlink()
    elif condition == "damaged":
        path.write_bytes(b"{")
    elif condition == "digest":
        changes["dataset_sha256"] = publication.parent.sha256[:12] + "0" * 52
    elif condition == "no_version":
        changes["dataset_version_id"] = ""
    elif condition == "no_sum":
        changes["dataset_sha256"] = ""
    elif condition == "no_manifest":
        changes["input_manifest_sha256"] = ""
    elif condition == "outside":
        changes["dataset_version_id"] = "../" + path.stem
    elif condition == "outside_link":
        outside = h.root / "other"
        outside.mkdir()
        target = outside / path.name
        path.rename(target)
        path.symlink_to(target)
    elif condition == "bad_name":
        changes["dataset_version_id"] = "not-a-published-version"
    h.open(**changes)
    publication.pointer.write_bytes(publication.second)
    before = _ledger_rows(h.ledger)
    result = h.agent().run_step(1, h.knobs)
    assert result == {"success": False, "blocked_by": "dataset_authority_p0_5",
                      "error": f"DATASET_AUTHORITY_P0_5: STEP1_SEARCH_{reason}"}
    assert not (h.launches or h.preflights or h.fleets or h.provenance)
    assert da.get_frozen_dataset() is None
    assert _ledger_rows(h.ledger) == before


def test_later_steps_use_the_runs_own_version(restart_search, publication, caplog):
    h = restart_search
    search = h.open()
    publication.pointer.write_bytes(publication.second)
    agent = h.agent()
    current = da.resolve_pointer(str(publication.pointer))
    assert agent.run_step(1, h.knobs)["success"]
    assert h.preflights == [(1, publication.parent.path)]
    # Stage 2 normally receives the two split files. Give its synthetic manifest
    # a full-dataset input as well to exercise the common alias dispatch route.
    source = ROOT / "agent_manifests" / "scorer_meta.json"
    manifest = json.loads(source.read_text())
    manifest["default_params"]["lottery_file"] = "daily3.json"
    (h.root / source.name).write_text(json.dumps(manifest))
    agent.config.manifests_dir = str(h.root)
    assert agent.run_step(2)["success"]
    assert h.preflights[-1] == (2, current.path) != (2, publication.parent.path)
    assert da.get_frozen_dataset().path == current.path
    assert ("watcher_step2", current.path) in h.provenance
    # Step 6 predicts from the version that was the newest when the run began, not from a later one.
    released, _ = publication.publish(3, 4, current.sha256)
    publication.pointer.write_bytes(released)
    agent.config.manifests_dir = str(ROOT / "agent_manifests")
    agent.config.force_steps = {1, 6}
    assert agent.run_step(6)["success"]
    argv, _ = h.launches[-1]
    assert argv[argv.index("--lottery-history") + 1] == current.path
    # Back at Step 1, the same search still runs on its own version.
    assert agent.run_step(1, h.knobs)["success"]
    argv, _ = h.launches[-1]
    assert argv[argv.index("--lottery-file") + 1] == publication.parent.path
    said = [m for m in caplog.messages if "keeps its own dataset version" in m]
    assert said and all(search.dataset_version_id in m and current.version_id in m for m in said)
    assert len(said) == 2  # once each time Step 1 is prepared


def test_restart_off_refuses_new_pointer(restart_search, publication):
    h = restart_search
    h.open()
    current = json.loads(publication.second)
    publication.pointer.write_bytes(publication.second)
    result = h.agent(on=False).run_step(1, h.knobs)
    base = publication.parent
    assert result["blocked_by"] == "step1_search_mismatch"
    assert result["error"] == (
        "STEP1_SEARCH_MISMATCH: refusing Step 1 for search "
        + h.ledger.Step1SearchLedger().select("java_lcg", ["constant", "variable"]).search.search_id
        + f" before dispatch: dataset presented={current['version_id']} ({current['sha256']}) "
        + f"recorded={base.version_id} ({base.sha256}); the current pointer is not the "
          "version this search was opened on")
    assert not h.launches
    assert da.get_frozen_dataset().sha256 == current["sha256"]


def test_restart_configuration_still_refuses(restart_search, publication):
    h = restart_search
    h.open()
    publication.pointer.write_bytes(publication.second)
    result = h.agent().run_step(1, {**h.knobs, "window_trials": 3})
    assert result["blocked_by"] == "step1_search_mismatch"
    assert result["error"].endswith("trials_per_chunk: presented=3 recorded=2")
    assert not h.launches


@pytest.mark.parametrize("step", [1, 6])
def test_no_search_freezes_current(restart_search, publication, step):
    h = restart_search
    current = json.loads(publication.second)
    publication.pointer.write_bytes(publication.second)
    closed = h.open()
    h.ledger.Step1SearchLedger().close_search(closed.search_id, "synthetic closed")
    agent = h.agent()
    agent.config.force_steps = {step}
    result = agent.run_step(step, h.knobs if step == 1 else None)
    if step == 1:
        assert result["blocked_by"] == "step1_no_open_search"
        assert not h.launches
    else:
        assert result["success"], result
    assert da.get_frozen_dataset().version_id == current["version_id"]
    assert h.provenance[-1] == (f"watcher_step{step}", str(h.root / current["filename"]))


def test_two_searches_keep_one_version_per_watcher(restart_search, publication):
    h = restart_search
    older = h.open()
    publication.pointer.write_bytes(publication.second)
    current = da.resolve_dataset_path(str(publication.alias))
    newer = h.open(current, family="lcg32")
    agent = h.agent()
    assert agent.run_step(1, h.knobs)["success"]
    assert agent._step1_search_id == older.search_id
    second_params = {**h.knobs, "prng_type": "lcg32"}
    result = agent.run_step(1, second_params)
    assert result["blocked_by"] == "step1_search_mismatch"
    assert da.get_frozen_dataset().path == publication.parent.path
    da.clear_frozen_dataset()
    fresh = h.agent()
    assert fresh.run_step(1, second_params)["success"]
    assert fresh._step1_search_id == newer.search_id
    assert da.get_frozen_dataset().path == current.path


def test_restart_rig_with_only_new_version_refuses(monkeypatch, restart_search, publication):
    h = restart_search
    h.open()
    publication.pointer.write_bytes(publication.second)
    current = da.resolve_dataset_path(str(publication.alias))
    monkeypatch.setattr(da, "fleet_preflight", REAL_FLEET_PREFLIGHT)

    def verify(frozen, node, **kwargs):
        assert frozen.path == publication.parent.path != current.path
        return SimpleNamespace(status="ABSENT", message="synthetic rig has only the newer file")

    monkeypatch.setattr(da, "verify_node_dataset", verify)
    result = h.agent().run_step(1, h.knobs)
    assert result["blocked_by"] == "dataset_authority_p0_5"
    assert "[ABSENT] synthetic rig has only the newer file" in result["error"]
    assert not h.launches and not h.provenance


@pytest.mark.parametrize("marked", [True, False])
@pytest.mark.parametrize("fleet_flag", ["--use-range-miner", "--use-persistent-workers"])
def test_child_fleet_flags_and_failure_reason(
        monkeypatch, capsys, publication, child, marked, fleet_flag):
    import execution_set
    run, calls = child
    frozen = publication.parent
    hand_down(monkeypatch, frozen)
    base_resolver = execution_set.resolve_execution_set

    def remote_set(**kwargs):
        result = base_resolver(**kwargs)
        result.remote_execution = True
        return result

    monkeypatch.setattr(execution_set, "resolve_execution_set", remote_set)
    monkeypatch.setattr(da, "load_provisioning_nodes", lambda *args: None)
    monkeypatch.setattr(da, "default_provisioning_manifest_path",
                        lambda *args: str(publication.pointer.parent / "synthetic-nodes.json"))

    def absent(nodes, *, miner_backed, require_fleet, remote_execution, **kw):
        assert miner_backed is (fleet_flag == "--use-range-miner")
        assert require_fleet is (fleet_flag == "--use-persistent-workers")
        assert remote_execution
        raise da.DatasetAuthorityError("synthetic gate reason")

    monkeypatch.setattr(da, "resolve_absent_fleet_status", absent)
    argv = ["window_optimizer.py", "--lottery-file", frozen.path, "--strategy", "bayesian", fleet_flag]
    with pytest.raises(SystemExit) as refused:
        run(marked=marked, argv=argv)
    assert refused.value.code == 2
    error = capsys.readouterr().err
    prefix = "STEP1_MANIFEST_UNVERIFIED gate_error: " if marked else ""
    assert error.splitlines()[-1] == (
        f"window_optimizer.py: error: DATASET_AUTHORITY_P0_5: {prefix}synthetic gate reason")
    assert not calls


def test_child_local_fleet_still_verifies_without_manifest(monkeypatch, publication, child):
    run, calls = child
    hand_down(monkeypatch, publication.parent)
    monkeypatch.setattr(da, "load_provisioning_nodes", lambda *args: None)
    run()
    assert calls[0] == ("fleet", publication.parent)


@pytest.mark.parametrize("condition", ["search_id", "no_dataset"])
def test_restart_keeps_main_search_guards(restart_search, publication, condition):
    h = restart_search
    record = h.open()
    publication.pointer.write_bytes(publication.second)
    agent = h.agent()
    params = dict(h.knobs)
    if condition == "search_id":
        params["step1_search_id"] = "synthetic-invalid-id"
        expected = f"step1_search_id presented=synthetic-invalid-id open search={record.search_id}"
    else:
        source = ROOT / "agent_manifests" / "window_optimizer.json"
        manifest = json.loads(source.read_text())
        manifest["default_params"].pop("lottery_file")
        (h.root / source.name).write_text(json.dumps(manifest))
        agent.config.manifests_dir = str(h.root)
        expected = (f"dataset: no dataset is frozen for this run; the search was opened on "
                    f"{record.dataset_version_id} ({record.dataset_sha256})")
    result = agent.run_step(1, params)
    assert result["blocked_by"] == "step1_search_mismatch"
    assert expected in result["error"]
    if condition == "no_dataset":
        assert da.get_frozen_dataset() is None
    assert not h.launches


def test_step6_reads_the_newest_version_after_an_older_search(restart_search, publication):
    h = restart_search
    h.open()
    publication.pointer.write_bytes(publication.second)
    current = da.resolve_dataset_path(str(publication.alias))
    agent = h.agent()
    agent.config.force_steps = {1, 6}
    assert agent.run_step(1, h.knobs)["success"]
    for params in (None, {"lottery_history": current.path}):
        assert agent.run_step(6, params)["success"]
        argv, _ = h.launches[-1]
        assert argv[argv.index("--lottery-history") + 1] == current.path


@pytest.mark.parametrize("step,flag", [(3, "--train-history"), (5, "--lottery-data")])
@pytest.mark.parametrize("restarted", [False, True])
def test_steps_3_and_5_take_the_searchs_histories(restart_search, publication, step, flag, restarted):
    """Step 1 split the search's version into the two history files. A version published before Step 3 or
    Step 5 starts, in the same run or in a new one, is not handed to them in the place of those files."""
    h = restart_search
    h.open()
    agent = h.agent()
    assert agent.run_step(1, h.knobs)["success"]
    publication.pointer.write_bytes(publication.second)
    if restarted:
        da.clear_frozen_dataset()
        agent = h.agent()
    agent.config.force_steps = {step}
    assert agent.run_step(step)["success"]
    argv, _ = h.launches[-1]
    assert argv[argv.index(flag) + 1] == "train_history.json"
    versions = {json.loads(raw)["filename"] for raw in (publication.first, publication.second)}
    assert not any(Path(arg).name in versions | {da.LEGACY_ALIAS_NAME} for arg in argv)
    if step == 5:  # WATCHER's own note names the file that the step got
        assert h.given[-1] == {"lottery_data": "train_history.json"}


@pytest.mark.parametrize("restarted", [False, True, "already frozen"])
@pytest.mark.parametrize("corrected", [True, False])
def test_only_a_corrected_history_stops_an_open_search(restart_search, publication, corrected, restarted):
    """A corrected draw history is a new lineage: the open search on the old one is refused, at the start of a
    run and at a restart. An ordinary new version of the same lineage stops nothing."""
    h = restart_search
    search = h.open()
    if restarted is True:
        assert h.agent().run_step(1, h.knobs)["success"]
        da.clear_frozen_dataset()
    released = publication.second
    if corrected:
        released = json.dumps({**json.loads(publication.publish(2, 4, None)[0]),
                               "dataset_lineage_id": "synthetic-b175-corrected"}).encode()
    publication.pointer.write_bytes(released)
    if restarted == "already frozen":  # the run's version was looked up before Step 1 is prepared
        da.freeze_for_run(str(publication.alias), run_label="synthetic")
    before, launched, agent = _ledger_rows(h.ledger), len(h.launches), h.agent()
    result = agent.run_step(1, h.knobs)
    if not corrected:
        assert result["success"], result
        argv, _ = h.launches[-1]
        assert len(h.launches) == launched + 1
        assert argv[argv.index("--lottery-file") + 1] == publication.parent.path
        return
    assert result["blocked_by"] == "dataset_authority_p0_5"
    assert result["error"].startswith("DATASET_AUTHORITY_P0_5: STEP1_SEARCH_VERSION_CORRECTED: ")
    assert "--step1-search-close" in result["error"][:200] and "--step1-search-open" in result["error"][:200]
    assert "--step1-search-status" in result["error"] and search.search_id in result["error"]
    assert "start at Step 1" in result["error"][:200]  # what the halt text shows
    assert agent._loopback_resume({"params": h.knobs, "pins": None}) == result  # the way of a whole run
    assert da.get_frozen_dataset() is None
    assert len(h.launches) == launched
    assert _ledger_rows(h.ledger) == before


@pytest.mark.parametrize("back_before", [2, 4, 6, None])
@pytest.mark.parametrize("corrected", [True, False])
@pytest.mark.parametrize("fault", ["gone", "garbage", "read error"])
def test_pointer_unreadable_at_the_start_hides_no_correction(
        restart_search, publication, monkeypatch, fault, corrected, back_before):
    """The pointer cannot be read when Step 1 begins. The search finishes Step 1 on its own version; the first later
    step that can read it refuses a corrected history, with the text of the start. An ordinary new draw goes on.
    Step 4 needs the pointer itself: a whole run halts there while it is away. Step 6 is then called alone."""
    from agents import watcher_agent as wa

    h = restart_search
    h.open()
    released = publication.second
    if corrected:
        released = json.dumps({**json.loads(publication.publish(2, 4, None)[0]),
                               "dataset_lineage_id": "synthetic-b175-corrected"}).encode()
    resolve, error = da.resolve_dataset_path, OSError(5, "synthetic")
    if fault == "gone":
        publication.pointer.unlink()
    elif fault == "garbage":
        publication.pointer.write_text("{")
    else:
        def broken(*a, **kw):
            raise error
        monkeypatch.setattr(da, "resolve_dataset_path", broken)

    def restore():
        publication.pointer.write_bytes(released)
        monkeypatch.setattr(da, "resolve_dataset_path", resolve)

    agent = h.agent()
    agent.config.force_steps = {1, 2, 4, 6}
    assert agent.run_step(1, h.knobs)["success"]
    argv, _ = h.launches[-1]
    assert argv[argv.index("--lottery-file") + 1] == publication.parent.path
    before = _ledger_rows(h.ledger)
    results = {}
    for step in (2, 4, 6):
        if step == back_before:
            restore()
        away = step == 4 and back_before in (6, None)
        if away and fault == "read error":  # Step 4's own look: the word of the real reader
            error = da.PointerResolutionError("synthetic")
        launched = len(h.launches)
        results[step] = agent.run_step(step)
        if away:
            assert results[4]["blocked_by"] == "dataset_authority_p0_5" and len(h.launches) == launched
            assert "STEP1_SEARCH_VERSION_CORRECTED" not in results[4]["error"]
            assert wa._step_to_start_after_halt(agent, 4, results[4]["error"]) == 1  # nothing compared yet
            error = OSError(5, "synthetic")
            continue
        if not results[step]["success"]:
            assert len(h.launches) == launched
            break
        if step == back_before:  # from here on it is the run's version; a later release does not replace it
            assert da.get_frozen_dataset().path == da.resolve_pointer(str(publication.pointer)).path
    if back_before is None:  # never readable: Step 6 is refused, as without the switch
        assert step == 6 and results[6]["blocked_by"] == "dataset_authority_p0_5"
        return
    if not corrected:
        assert results[2]["success"] and results[6]["success"], results
        argv, _ = h.launches[-1]
        assert argv[argv.index("--lottery-history") + 1] == da.resolve_pointer(str(publication.pointer)).path
        return
    assert step == back_before and not results[step]["success"], results
    assert da.get_frozen_dataset() is None
    assert _ledger_rows(h.ledger) == before
    assert h.agent().run_step(1, h.knobs) == results[step]  # the same word and text as at a start


@pytest.mark.parametrize("shared", [True, False])
@pytest.mark.parametrize("word, step, freeze, start", [
    ("STEP1_SEARCH_VERSION_CORRECTED", 2, None, 1), ("STEP1_SEARCH_VERSION_CORRECTED", 6, None, 1),
    ("the newest dataset version cannot be read", 6, ("search", None, "id"), 1),
    ("any other reason", 3, ("search", None, "id"), 1), ("any other reason", 3, ("search", "own", "id"), 3),
    ("any other reason", 0, ("search", None, "id"), 0), ("STEP2_PIN_NOT_ROUTED", 2, None, 2)])
def test_halt_for_a_corrected_history_names_step_1(watcher, monkeypatch, capsys, shared, word, step, freeze, start):
    """The Next line of the text and the printed block say Step 1 after a corrected history, and while this run's
    version is not compared with its search's; else the halted step."""
    from agents import watcher_agent as wa

    agent, texts = watcher[0], []
    agent.retry_counts, agent._lb_writer, agent._step1_freeze = {}, None, freeze
    agent.kill_switch = SimpleNamespace(create_halt_file=lambda reason: None)
    agent._write_shared_halt = lambda reason: (True, "pipeline HALTED (synthetic)")
    monkeypatch.setattr(wa, "configured_halt", lambda: shared)
    monkeypatch.setattr(wa, "notify_telegram", lambda message: texts.append(message) or True)
    results = {"success": False, "error": f"DATASET_AUTHORITY_P0_5: {word}: synthetic"}
    decision, context = agent.evaluate_results(step, results, 1)
    capsys.readouterr()
    assert agent._handle_escalate(step, decision, context) is False
    assert re.findall(r"--start-step (\d)", texts[0]) == [str(start)]
    assert re.findall(r"--start-step (\d)", capsys.readouterr().out) == [str(start)]
    assert f"\nStep {step}: " in texts[0]


@pytest.mark.parametrize("away", [False, True])
def test_a_run_forgets_its_search_and_an_unjudged_window_names_its_start(shipped, tmp_path, away):
    """Whole runs. The first ends after Step 1, before its window is judged, and leaves no search behind. The next
    one halts; its reason names Step 2, but Step 1 while the pointer is away and nothing could be compared."""
    r = shipped([60])
    child, held = r.child, []

    def ends_after_step_1(cmd, step):
        held.append(r.agent._step1_freeze)
        if step == 2:
            raise KeyboardInterrupt
        return child(cmd, step)

    r.child, first = ends_after_step_1, r.agent
    with pytest.raises(KeyboardInterrupt):
        r.run(end=6)
    assert held[0][2] == r.first.search_id and first._step1_freeze is None
    da.clear_frozen_dataset()
    r.restart()
    r.texts.clear()
    if away:
        (tmp_path / da.POINTER_MANIFEST_NAME).unlink()
    r.run(end=6)
    assert r.halted and r.steps == [1] and r.agent._step1_freeze is None
    assert re.findall(r"--start-step (\d)", r.texts[0]) == ["1" if away else "2", "1"]


def test_loopback_restart_proves_lock_before_select_can_repair(restart_search, publication):
    h = restart_search
    h.open()
    Path(publication.parent.path).unlink()
    publication.pointer.write_bytes(publication.second)
    agent = h.agent()
    agent._loopback_selected = lambda params: pytest.fail("selection could repair the ledger")
    before = _ledger_rows(h.ledger)
    result = agent._loopback_resume({"params": h.knobs, "pins": None})
    assert result == {"success": False, "blocked_by": "dataset_authority_p0_5",
                      "error": "DATASET_AUTHORITY_P0_5: STEP1_SEARCH_VERSION_MISSING"}
    assert _ledger_rows(h.ledger) == before
    assert not (h.launches or h.preflights or h.fleets or h.provenance)


def test_failed_preview_never_freezes_current(restart_search, publication, capsys):
    h = restart_search
    (h.root / "prng_analysis.db").write_text("synthetic invalid database")
    publication.pointer.write_bytes(publication.second)
    result = h.agent().run_step(1, h.knobs)
    from agents import watcher_agent as wa

    assert result["blocked_by"] == "step1_search_lookup_failed"
    assert result[wa.STEP1_SEARCH_RESULT_KEY] == wa._s1_result_lookup_failed()
    assert result["error"] in capsys.readouterr().out
    assert da.get_frozen_dataset() is None
    assert not (h.launches or h.preflights or h.fleets or h.provenance)


def test_bad_step1_settings_match_off(restart_search, caplog):
    from agents import watcher_agent as wa

    h = restart_search
    settings = h.root / "agent_manifests"
    settings.mkdir()
    (settings / wa.STEP_MANIFESTS[1]).write_text("{")
    outcomes = []
    for on in (False, True):
        agent = h.agent(on=on)
        agent.config.manifests_dir = str(settings)
        outcomes.append((agent.run_step(1, h.knobs),
                         agent._loopback_resume({"params": h.knobs})))
    assert outcomes[0] == outcomes[1]
    assert "JSONDecodeError" in outcomes[1][1]["error"]
    assert "Could not load manifest defaults" in caplog.text
    assert not h.launches
    assert da.get_frozen_dataset() is None


def test_successor_uses_the_new_release_in_the_same_process(restart_search, publication, monkeypatch):
    from agents import watcher_agent as wa

    h = restart_search
    agent = h.agent()
    old = h.open()
    assert agent.run_step(1, h.knobs)["success"]
    publication.pointer.write_bytes(publication.second)
    assert da.get_frozen_dataset().version_id == old.dataset_version_id
    agent._step1_search_id = old.search_id
    agent._lb_writer = "synthetic-watcher"
    monkeypatch.setattr(wa, "notify_telegram", lambda message: True)
    agent._loopback_refuse_if_stopped = lambda: None
    agent._loopback_stop = lambda: None
    agent._loopback_trigger = lambda *a: {"seed_start": 0, "why": "synthetic failure"}
    agent._pipeline_running = True
    monkeypatch.setattr(wa.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout="synthetic"))
    lb = {"params": h.knobs, "policy": {"max_loopbacks": 3, "window_trials": None,
                                      "policy_file": "synthetic"},
          "work": {"searches_replaced": []}}
    decision = object()
    assert agent._try_loopback(1, {}, decision, SimpleNamespace(run_number=1), lb) == (True, decision)
    assert agent._pipeline_running
    assert da.get_frozen_dataset() is None
    ledger = h.ledger.Step1SearchLedger()
    assert ledger.search_state(old.search_id) == h.ledger.EV_CLOSED
    assert len(_ledger_rows(h.ledger)[h.ledger.T_SEARCH]) == 2
    selected = DistributedPRNGDatabase().select_step1_search("java_lcg", test_both_modes=True).search
    assert selected.dataset_version_id == json.loads(publication.second)["version_id"]
    assert selected.configuration() == old.configuration()
    assert lb["work"]["searches_replaced"] == [[old.search_id, selected.search_id]]
    assert agent.run_step(1, lb["params"])["success"]
    assert da.get_frozen_dataset().version_id == selected.dataset_version_id


def test_preview_connection_is_read_only(restart_search, monkeypatch):
    import sqlite3
    from agents import watcher_agent as wa

    h = restart_search
    opened = h.open()
    connect = sqlite3.connect
    observed = []

    def check(*args, **kwargs):
        conn = connect(*args, **kwargs)
        try:
            conn.execute("CREATE TABLE preview_write_probe (value INTEGER)")
        except sqlite3.OperationalError as exc:
            observed.append(exc.sqlite_errorcode if hasattr(exc, "sqlite_errorcode") else str(exc))
        else:
            observed.append("writable")
        return conn

    monkeypatch.setattr(sqlite3, "connect", check)
    assert wa._step1_search_before_freeze(h.knobs) == opened
    assert observed in ([getattr(sqlite3, "SQLITE_READONLY", 8)],
                        ["attempt to write a readonly database"])


def test_preview_selects_requested_mode_set(restart_search, publication):
    h = restart_search
    publication.pointer.write_bytes(publication.second)
    current = da.resolve_dataset_path(str(publication.alias))
    h.open(current, both_modes=True)
    h.open(both_modes=False)
    result = h.agent().run_step(1, {**h.knobs, "test_both_modes": False})
    assert result["success"], result
    assert da.get_frozen_dataset().path == publication.parent.path


@pytest.mark.parametrize("on", [False, True])
def test_named_later_step_is_not_rewritten(restart_search, publication, on):
    h = restart_search
    h.open()
    publication.pointer.write_bytes(publication.second)
    current = da.resolve_dataset_path(str(publication.alias))
    agent = h.agent(on=on)
    agent.config.force_steps = {6}
    # Supply an existing explicit freeze so the switch is the only difference.
    da.freeze_run_dataset(replace(publication.parent, resolution_source="explicit_version"))
    for history, expected in ((current.path, current.path),
                              ("train_history.json", "train_history.json")):
        result = agent.run_step(6, {"lottery_history": history})
        assert result["success"], result
        argv, _ = h.launches[-1]
        assert argv[argv.index("--lottery-history") + 1] == expected


@pytest.mark.parametrize("defect", ["multiple", "schema"])
def test_preview_refuses_invalid_ledger(restart_search, defect):
    import sqlite3

    h = restart_search
    h.open()
    with sqlite3.connect("prng_analysis.db") as conn:
        if defect == "multiple":
            conn.execute(f"INSERT INTO {h.ledger.T_EVENT} "
                         "(event_id, search_id, selector_key, event_type, reason, recorded_utc, seq) "
                         f"SELECT 'synthetic-extra', search_id, selector_key, event_type, reason, "
                         f"recorded_utc, seq + 1 "
                         f"FROM {h.ledger.T_EVENT} WHERE event_type=?", (h.ledger.EV_OPENED,))
        else:
            conn.execute(f"DROP TABLE {h.ledger.T_LINK}")
    result = h.agent().run_step(1, h.knobs)
    assert result["blocked_by"] == "step1_search_lookup_failed"
    assert ("multiple open searches" if defect == "multiple" else h.ledger.T_LINK) in result["error"]
    assert da.get_frozen_dataset() is None
    assert not h.preflights


def test_preview_carries_search_lineage(restart_search, publication):
    h = restart_search
    h.open(dataset_lineage_id="recorded-lineage")
    publication.pointer.unlink()  # only the record can name it; a pointer with another lineage refuses
    assert h.agent().run_step(1, h.knobs)["success"]
    assert json.loads(h.launches[-1][1][RECORD_KEY])["dataset_lineage_id"] == "recorded-lineage"


def test_unreadable_search_version_prints_refusal(restart_search, publication, monkeypatch, capsys):
    h = restart_search
    h.open()
    publication.pointer.write_bytes(publication.second)

    def unreadable(*args):
        raise PermissionError("synthetic unreadable version")

    monkeypatch.setattr(da, "_open_named_version", unreadable)
    result = h.agent().run_step(1, h.knobs)
    assert result["error"] == "DATASET_AUTHORITY_P0_5: STEP1_SEARCH_VERSION_DAMAGED"
    assert result["error"] in capsys.readouterr().out
    assert da.get_frozen_dataset() is None
    assert not h.preflights


def test_missing_step1_settings_match_off(restart_search):
    h = restart_search
    outcomes = []
    for on in (False, True):
        agent = h.agent(on=on)
        agent.config.manifests_dir = str(h.root)
        outcomes.append((agent.run_step(1, h.knobs),
                         agent._loopback_resume({"params": h.knobs})))
    assert outcomes[0] == outcomes[1]
    assert "FileNotFoundError" in outcomes[1][1]["error"]
    assert da.get_frozen_dataset() is None


def test_off_child_propagates_ordinary_io_error(monkeypatch, child):
    run, calls = child
    problem = OSError("synthetic read error")

    def fail(*args, **kwargs):
        raise problem

    monkeypatch.setattr(da, "run_start_dataset_gate", fail)
    with pytest.raises(OSError) as raised:
        run(marked=False)
    assert raised.value is problem
    assert not calls


def test_child_marker_requires_full_name(child, capsys):
    run, calls = child
    with pytest.raises(SystemExit) as refused:
        run(marked=False, argv=["window_optimizer.py", "--lottery-file", "synthetic.json", "--req"])
    assert refused.value.code == 2
    assert "--require-parent-manifest must be spelled in full" in capsys.readouterr().err
    assert not calls


def test_step1_rejects_an_explicit_version_other_than_the_lock(restart_search, publication):
    h = restart_search
    h.open()
    publication.pointer.write_bytes(publication.second)
    current = da.resolve_dataset_path(str(publication.alias))
    result = h.agent().run_step(1, {**h.knobs, "lottery_file": current.path})
    assert result["blocked_by"] == "step1_manifest_pin_invalid"
    assert result["error"] == "STEP1_MANIFEST_PIN_INVALID: lottery_file must equal the frozen dataset path."
    assert not h.launches


def test_step0_refuses_unreadable_search_settings_before_freezing(restart_search, publication):
    from agents import watcher_agent as wa

    h = restart_search
    h.open()
    publication.pointer.write_bytes(publication.second)
    settings = h.root / "agent_manifests"
    settings.mkdir()
    (settings / wa.STEP_MANIFESTS[1]).write_text("{")
    agent = h.agent()
    agent.config.manifests_dir = str(settings)
    result = agent.run_step(0, h.knobs)
    assert result["blocked_by"] == "step1_search_lookup_failed"
    assert "JSONDecodeError" in result["error"]
    assert da.get_frozen_dataset() is None
    assert not (h.preflights or h.launches)


def test_marked_remote_child_warns_when_fleet_check_does_not_run(
        monkeypatch, publication, child, caplog):
    import execution_set

    run, calls = child
    hand_down(monkeypatch, publication.parent)
    execution_set.resolve_execution_set().remote_execution = True
    monkeypatch.setattr(da, "load_provisioning_nodes", lambda *args: None)
    monkeypatch.setattr(da, "default_provisioning_manifest_path",
                        lambda: str(publication.pointer.parent / "synthetic-fleet.json"))
    run()
    assert "per-node dataset verification did NOT run" in caplog.text
    assert [key for key, _ in calls] == ["provenance", "study_entry"]


@pytest.mark.parametrize("label", ["filename", "version_id", "dataset_logical_name",
                                    "size_bytes", "record_count", "manifest_path"])
def test_child_refuses_wrong_dataset_label(monkeypatch, publication, child, capsys, label):
    run, calls = child
    wrong = str(publication.pointer.with_name("wrong.json")) if label == "manifest_path" else "wrong"
    if label in {"size_bytes", "record_count"}:
        wrong = -1
    hand_down(monkeypatch, replace(publication.parent, **{label: wrong}))
    with pytest.raises(SystemExit) as refused:
        run()
    assert refused.value.code == 2
    assert "STEP1_MANIFEST_MISMATCH dataset_" in capsys.readouterr().err
    assert not calls


def test_step6_alone_does_not_need_the_searchs_version(restart_search, publication):
    h = restart_search
    h.open()
    publication.pointer.write_bytes(publication.second)
    Path(publication.parent.path).unlink()
    agent = h.agent()
    agent.config.force_steps = {6}
    current = da.resolve_pointer(str(publication.pointer))
    assert agent.run_step(6, h.knobs)["success"]
    argv, _ = h.launches[-1]
    assert argv[argv.index("--lottery-history") + 1] == current.path == da.get_frozen_dataset().path


def test_step0_reports_named_version_replaced(restart_search, publication, caplog):
    import logging
    import shutil

    h = restart_search
    manifests = h.root / "agent_manifests"
    manifests.mkdir()
    shutil.copyfile(ROOT / "agent_manifests" / "trse.json", manifests / "trse.json")
    agent = h.agent()
    agent.config.force_steps = {0}
    h.open()
    publication.pointer.write_bytes(publication.second)
    newer = da.resolve_pointer(str(publication.pointer)).path
    with caplog.at_level(logging.INFO):
        result = agent.run_step(0, {**h.knobs, "lottery_data": newer})
    assert result["success"], result
    argv, _ = h.launches[-1]
    assert argv[argv.index("--lottery-data") + 1] == publication.parent.path
    assert any("Step 0" in line and "locked version" in line
               and newer in line and publication.parent.path in line
               for line in caplog.messages)


def test_unreadable_ledger_is_not_missing(restart_search, monkeypatch):
    h = restart_search
    h.open()
    stat = Path.stat

    def denied(path, *args, **kwargs):
        if path.name == "prng_analysis.db":
            raise PermissionError("synthetic stat denial")
        return stat(path, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", denied)
    result = h.agent().run_step(1, h.knobs)
    assert result["blocked_by"] == "step1_search_lookup_failed"
    assert "PermissionError: synthetic stat denial" in result["error"]
    assert not h.launches and not h.preflights and not h.fleets and not h.provenance
    assert da.get_frozen_dataset() is None


def test_stop_at_locked_search_close(tmp_path, monkeypatch):
    from agents import watcher_agent as wa
    import test_watcher_b109_loopback as b109

    rig = b109.Rig(wa, tmp_path, monkeypatch, own=[], policy=b109.on(), pins=None)
    rig.agent.config.step1_manifest_pin = True
    original_select = DistributedPRNGDatabase.select_step1_search

    def select_then_stop(db, *args, **kwargs):
        selection = original_select(db, *args, **kwargs)
        (tmp_path / "halt").write_text("synthetic stop immediately before closing")
        return selection

    monkeypatch.setattr(DistributedPRNGDatabase, "select_step1_search", select_then_stop)
    with pytest.raises(wa.LoopbackStopped):
        wa.open_loopback_search(rig.agent, b109.PARAMS, rig.first.search_id,
                                b109.RANGE[0], "synthetic failure")
    assert rig.ledger.search_state(rig.first.search_id) == "open"
    assert not rig.chain() and not rig.texts


@pytest.mark.parametrize("step, reason", [
    (1, "Step 1: this run's own survivors 10 < 50"),
    (3, "Step 3: this run's own survivors 40 < 50"),
    (5, "Step 5 exited 3: every model family failed"),
])
def test_search_end_announced_and_unsuccessful(tmp_path, monkeypatch, step, reason):
    from agents import watcher_agent as wa
    import test_watcher_b109_loopback as b109

    rig = b109.Rig(wa, tmp_path, monkeypatch, own=[10 if step == 1 else 60],
                  policy=b109.on(), drop_scored=20 if step == 3 else 0,
                  step5=[b109.EXIT], pins=None)
    rig.agent.config.step1_manifest_pin = True
    wa.p05_freeze_dataset().resolution_source = "explicit_version"
    open_loopback = wa.open_loopback_search

    def close_for_manual_open(*args, **kwargs):
        return open_loopback(*args, **{**kwargs, "automatic": False})

    monkeypatch.setattr(wa, "open_loopback_search", close_for_manual_open)
    monkeypatch.setattr(wa, "notify_telegram", lambda message: rig.texts.append(message) or True)
    monkeypatch.setattr(wa, "_prepare_step1_dataset_freeze", lambda *a, **k: None)
    argv = ["watcher_agent.py", "--run-pipeline", "--start-step", "1", "--end-step", "5",
            "--step1-manifest-pin", "--params", json.dumps(b109.PARAMS)]
    monkeypatch.setattr(sys, "argv", argv)
    def run_cli():
        with monkeypatch.context() as cli:
            cli.setattr(wa, "WatcherAgent", lambda config: rig.agent)
            with pytest.raises(SystemExit) as stopped:
                wa.main()
        assert stopped.value.code == 1

    def check_notice():
        assert len(rig.texts) == 1
        notices = [row for row in rig.log if row["action"] == "step1_search_ended"]
        assert notices and notices[-1]["search_id"] == rig.first.search_id
        for item in (rig.first.search_id, reason, "--step1-search-open",
                     "--search-range-start 5000", "--search-range-end 9000",
                     "--search-reason", "--search-repeat-of", "separate run"):
            assert item in rig.texts[0] and item in notices[-1]["reasoning"]
        return notices

    run_cli()
    assert rig.steps == list(range(1, step + 1))
    assert rig.ledger.search_state(rig.first.search_id) == "closed"
    assert len(_ledger_rows(b109.ledger_mod)[b109.ledger_mod.T_SEARCH]) == 1
    assert not rig.halted and len(check_notice()) == 1
    assert not rig.chain() and not rig.loops()

    rig.texts.clear()
    rig.restart()
    step_dispatches = []
    run_step = rig.agent.run_step

    def record_dispatch(step, *args, **kwargs):
        step_dispatches.append(step)
        return run_step(step, *args, **kwargs)

    monkeypatch.setattr(rig.agent, "run_step", record_dispatch)
    # Internal previews only observe the close.
    for _ in range(2):
        wa._step1_search_before_freeze(b109.PARAMS)
    assert not rig.texts
    run_cli()
    assert rig.steps == list(range(1, step + 1))
    assert not step_dispatches
    assert not rig.halted and not rig.texts
    assert sum(row["action"] == "step1_search_ended" for row in rig.log) == 1


@pytest.fixture
def ended_search_rig(tmp_path, monkeypatch):
    from agents import watcher_agent as wa
    import test_watcher_b109_loopback as b109

    params = {**b109.PARAMS, "prng_type": "xorshift32", "test_both_modes": False,
              "strategy": "random", "n_parallel": 3, "enable_pruning": False,
              "window_trials": 4, "rule_a_cap": "off", "deliver_skip_range": True,
              "derived_anchor_domain": True, "anchor_holdout_guard": True,
              "staging_dir": str(tmp_path / "staging")}
    monkeypatch.setattr(b109, "PARAMS", params)
    rig = b109.Rig(wa, tmp_path, monkeypatch, own=[10, 60], policy=b109.on(window_trials=2),
                  pins=None)
    rig.agent.config.step1_manifest_pin = True
    wa.p05_freeze_dataset().resolution_source = "explicit_version"
    open_loopback = wa.open_loopback_search

    def close_for_manual_open(*args, **kwargs):
        return open_loopback(*args, **{**kwargs, "automatic": False})

    monkeypatch.setattr(wa, "open_loopback_search", close_for_manual_open)
    monkeypatch.setattr(wa, "notify_telegram", lambda message: rig.texts.append(message) or True)
    monkeypatch.setattr(wa, "_prepare_step1_dataset_freeze", lambda *a, **k: None)
    return rig, params


def test_ended_search_command_opens_matching_range(ended_search_rig, monkeypatch):
    import shlex

    rig, params = ended_search_rig
    wa = rig.W
    ledger = rig.ledger
    sid = rig.first.search_id
    ledger.chunk_open(search_id=sid, seed_start=5000, seed_end_exclusive=6000,
                      study_name="synthetic-study", study_trials_at_open=0, budget_target=4,
                      checkpoint_run_id="synthetic-first")
    from utils.step1_search_ledger import T_LINK
    ledger._insert_idempotent(T_LINK, "coverage_id", ledger._link_row(
        search_id=sid, chunk_id=ledger.chunk_id_for(sid, 5000, 6000), coverage_id="synthetic-first",
        prng_base=rig.first.prng_base, modes=rig.first.required_modes, iv=(5000, 6000),
        generation_id="synthetic-first", counts=dict(complete=4, pruned=0, fail=0, other=0)))
    outcome = rig.agent.run_pipeline(1, 3, params)
    assert outcome["failed_step"] == 1
    assert rig.steps == [1]
    text = rig.texts[0]
    line = next(line for line in text.splitlines() if "--step1-search-open" in line)
    invocation = shlex.split(line)
    assert invocation[:3] == ["python3", "-m", "agents.watcher_agent"]
    command = invocation[3:]

    rig.restart()
    with monkeypatch.context() as cli:
        cli.setattr(wa, "WatcherAgent", lambda config: rig.agent)
        cli.setattr(sys, "argv", ["watcher_agent.py", *command])
        with pytest.raises(SystemExit) as opened:
            wa.main()
        assert opened.value.code == 0

    next_params = json.loads(command[command.index("--params") + 1])
    final = wa._step1_cli_final_params(rig.agent, next_params, None)
    successor = wa._step1_search_before_freeze(final)
    assert successor.repeat_of == rig.first.search_id
    assert (successor.range_start, successor.range_end_exclusive) == (6000, 9000)
    assert successor.configuration() == {**rig.first.configuration(), "trials_per_chunk": 2}
    assert wa.loopbacks_used(rig.agent.config.log_file, rig.ledger, successor.search_id)[0] == 0

    assert rig.restart().agent.run_pipeline(1, 1, {**params, **next_params})["success"]
    assert rig.steps == [1, 1]


def test_ended_search_notice_respects_switch(ended_search_rig):
    rig, params = ended_search_rig
    rig.agent.run_pipeline(1, 3, params)
    assert len(rig.texts) == 1
    rig.restart().agent.config.step1_manifest_pin = False
    rig.agent.run_pipeline(1, 3, params)
    assert len(rig.texts) == 1
    assert rig.steps == [1]
    assert sum(row["action"] == "step1_search_ended" for row in rig.log) == 1


def test_operator_close_is_not_an_ended_search(ended_search_rig):
    rig, params = ended_search_rig
    rig.ledger.close_search(rig.first.search_id, "operator closed this search")
    rig.agent.run_pipeline(1, 3, params)
    assert not rig.steps
    assert not rig.texts
    assert not (rig.tmp / "watcher_decisions.jsonl").exists()


@pytest.mark.parametrize("interruption", [None, "before_commit", "after_commit", "sender_unavailable", "policy"])
def test_watcher_entry_follows_ended_searches_to_limit(tmp_path, monkeypatch, interruption):
    from agents import watcher_agent as wa
    from miner import dataset_authority as da
    import test_watcher_b109_loopback as b109

    params = {**b109.PARAMS, "prng_type": "java_lcg_hybrid", "strategy": "random",
              "n_parallel": 3, "enable_pruning": False, "window_trials": 4, "rule_a_cap": "off",
              "deliver_skip_range": True, "derived_anchor_domain": True, "anchor_holdout_guard": True,
              "staging_dir": str(tmp_path / "staging"), "miner_stripe_size": 1048576}
    monkeypatch.setattr(b109, "PARAMS", params)
    monkeypatch.setattr(wa, "REPO_ROOT", tmp_path)
    (tmp_path / "distributed_config.json").write_text("{}")
    rig = b109.Rig(wa, tmp_path, monkeypatch, own=[10, 10, 10],
                  policy=b109.on(window_trials=7, **({"step1_manifest_pin": True} if interruption == "policy" else {})),
                  pins=None)
    rig.agent.config.step1_manifest_pin = interruption != "policy"
    frozen = wa.p05_freeze_dataset()
    frozen.resolution_source = "explicit_version"
    monkeypatch.setattr(wa, "_prepare_step1_dataset_freeze", lambda *a, **k: None)

    def locked_version(run_label="watcher"):
        selected = wa._step1_search_before_freeze(params)
        return SimpleNamespace(**{**vars(frozen), "version_id": selected.dataset_version_id})

    monkeypatch.setattr(wa, "p05_freeze_dataset", locked_version)
    versions = iter(["v2", "v3"])
    refuse_open = interruption == "before_commit"

    def fresh_release(path):
        nonlocal refuse_open
        if refuse_open:
            refuse_open = False
            (tmp_path / "halt").write_text("synthetic stop while resolving the next release")
            version = "v2"
        else:
            version = next(versions)
        return SimpleNamespace(**{**vars(frozen), "version_id": version})

    monkeypatch.setattr(da, "resolve_dataset_path", fresh_release)
    monkeypatch.setattr(sys, "argv", ["watcher_agent.py", "--run-pipeline", "--start-step", "1",
                                    "--end-step", "1", "--params", json.dumps(params),
                                    *(["--step1-manifest-pin"] if interruption != "policy" else [])])

    class Killed(BaseException):
        pass

    def run_cli():
        with monkeypatch.context() as cli:
            cli.setattr(wa, "WatcherAgent", lambda config: rig.agent)
            with pytest.raises(SystemExit) as ended:
                wa.main()
        assert ended.value.code == 1

    unavailable = interruption == "sender_unavailable"

    def sender(message):
        nonlocal unavailable
        if "SEARCH ENDED" in message:
            assert not any(row["action"] == "step1_search_ended"
                           and f"{row['search_id']} ended" in message for row in rig.log)
            if unavailable:
                unavailable = False
                return False
        rig.texts.append(message)
        return True

    monkeypatch.setattr(wa, "notify_telegram", sender)
    if interruption == "before_commit":
        with monkeypatch.context() as cli:
            cli.setattr(wa, "WatcherAgent", lambda config: rig.agent)
            with pytest.raises(SystemExit) as stopped:
                wa.main()
        assert stopped.value.code == 1
        assert rig.halted and rig.steps == [1] and not rig.chain()
        assert rig.ledger.search_state(rig.first.search_id) == "open"
        rig.restart()
    elif interruption == "after_commit":
        opener = wa.step1_search_cli

        def open_then_kill(*args, **kwargs):
            opener(*args, **kwargs)
            raise Killed

        with monkeypatch.context() as killed:
            killed.setattr(wa, "step1_search_cli", open_then_kill)
            with pytest.raises(Killed):
                run_cli()
        assert len(rig.chain()) == 1
        assert not any(row["action"] == "step1_search_ended" for row in rig.log)
        rig.restart()

    run_cli()
    assert rig.steps == [1, 1, 1]
    assert rig.halted
    for (_, argv), trials in zip(rig.argv, ["4", "7", "7"]):
        assert argv[argv.index("--trials") + 1] == trials
        assert argv[argv.index("--miner-stripe-size") + 1] == "1048576"
        assert argv[argv.index("--rule-a-cap") + 1] == "off"
        assert {"--deliver-skip-range", "--derived-anchor-domain", "--anchor-holdout-guard"} <= set(argv)
    second, third = [rig.ledger.get_search(sid) for sid in reversed(rig.chain())]
    assert [second.repeat_of, third.repeat_of] == [rig.first.search_id, second.search_id]
    assert [second.dataset_version_id, third.dataset_version_id] == ["v2", "v3"]
    expected = {**rig.first.configuration(), "trials_per_chunk": 7}
    assert second.configuration() == third.configuration() == expected
    assert wa.loopbacks_used(rig.agent.config.log_file, rig.ledger, third.search_id)[0] == 2
    assert [row["search_id"] for row in rig.log if row["action"] == "step1_search_ended"] == [
        rig.first.search_id, second.search_id]
    notices = [message for message in rig.texts if "SEARCH ENDED" in message]
    assert len(notices) == 2
    terminal = [message for message in rig.texts if "2 of 2 loop-backs used" in message]
    assert len(terminal) == 1 and "CRITICAL" in terminal[0]
    assert rig.first.search_id in notices[0] and second.search_id in notices[0]
    assert second.search_id in notices[1] and third.search_id in notices[1]
    for attempt, message in enumerate(notices, 1):
        assert "own survivors" in message
        assert f"loop-back {attempt} of 2" in message
        assert "goes on by itself" in message
