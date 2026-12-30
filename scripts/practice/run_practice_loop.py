"""Set up a practice workspace and advance it through sealed, graded draws."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from agents import watcher_loop as loop
import pool_contract as PC
from scripts import make_loop_workspace as workspace, stage_release as k3
from utils.step2_config import Step2ConfigError, load_pinned, pin_path_for, sidecar_path_for

READY = workspace.MARKER
PHASE = "practice_phase.json"
STEP5_RECORD = "step5_record.json"      # private: the first model's record as Step 5 wrote it
CLAIM = ".practice_runner.claim"
ACCEPTED = {PC.GRADED_HIT, PC.GRADED_MISS, PC.ABSTAINED}


class Refused(ValueError):
    pass


def checked_path(value, *, missing=False, links=1):
    """Reject aliases and special files without resolving away the original spelling."""
    if not value:
        raise Refused("a required path was omitted")
    path = Path(value).absolute()
    try:
        resolved = path.resolve()
    except RuntimeError as exc:
        raise Refused(f"cannot resolve path: {path}") from exc
    if ".." in path.parts or resolved != path:
        raise Refused(f"aliased path: {path}")
    try:
        info = path.lstat()
    except FileNotFoundError:
        if missing:
            return path
        raise
    if not (stat.S_ISDIR(info.st_mode) or
            (stat.S_ISREG(info.st_mode) and info.st_nlink == links)):
        raise Refused(f"linked or non-regular path: {path}")
    return path


def check_tree(root, *, stage_root=None, control=None):
    stage_links = []
    for folder, dirs, files in os.walk(root):
        # `control`, the run's own random control folder and no other: it only watches, and its program refuses links there
        dirs[:], files = ([n for n in names if Path(folder) / n != control] for names in (dirs, files))
        for name in dirs + files:
            path = Path(folder) / name
            info = path.lstat()
            may_be_stage_link = (path.parent == stage_root and stat.S_ISREG(info.st_mode)
                                 and info.st_nlink == 2)
            checked_path(path, links=2 if may_be_stage_link else 1)
            if may_be_stage_link:
                stage_links.append(path)
    return stage_links


def sync_tree(root):
    for folder, _, files in os.walk(root, topdown=False):
        for name in files:
            with open(Path(folder) / name, "rb") as handle:
                os.fsync(handle.fileno())
        workspace._fsync_dir(folder)


@contextmanager
def cwd(path):
    old = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


@contextmanager
def claim(path, *, directory=False, existing=False):
    flags = os.O_RDONLY | os.O_DIRECTORY if directory else os.O_RDWR
    if not directory and not existing:
        flags |= os.O_CREAT
    fd = os.open(path, flags | os.O_CLOEXEC | os.O_NOFOLLOW, 0o600)
    try:
        if not directory and os.fstat(fd).st_nlink != 1:
            raise Refused("practice claim is linked")
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise Refused("practice runner is busy") from exc
        yield
    finally:
        os.close(fd)


def read(path):
    return json.loads(checked_path(path).read_bytes())


def private_paths(out, private):
    if (out == private or out in private.parents or private in out.parents
            or private == REPO or private in REPO.parents or REPO in private.parents):
        raise Refused("practice private storage must be separate from the learner workspace and checkout")


def load_generator(private):
    # Run the unchanged generator in a private data domain. Its path guards
    # derive the allowed data directory from the location of its source file.
    name = Path("scripts/practice/practice_streams.py")
    source = private / name
    source.parent.mkdir(parents=True)
    k3._write_new_file(source, (REPO / name).read_bytes())
    spec = importlib.util.spec_from_file_location("_practice_setup_generator", source)
    generator = importlib.util.module_from_spec(spec)
    python_path = sys.path[:]
    try:
        spec.loader.exec_module(generator)
    finally:
        sys.path[:] = python_path
    return generator


def generate(a, private):
    generator = load_generator(private)
    pub, truth = (private / "data" / "generator" / name for name in ("prefix", "truth"))
    spec = generator.normalise_spec(read(a.spec))
    cal = spec["calendar"]
    if a.sequence_alignment == "practice":
        sessions_ok = len(cal["sessions"]) == 1
    else:
        sessions_ok = set(cal["sessions"]) == {"midday", "evening"}
    if cal["source"] != "synthetic" or cal["path"] is not None or not sessions_ok or a.holdout < 1:
        raise Refused("practice requires contiguous synthetic midday/evening slots and a holdout; with "
                      "--sequence-alignment practice the slots of one session")
    manifest = generator.write_practice(spec, str(pub), str(truth), a.controls_seed, a.holdout)
    prefix = pub / generator.WORKSPACE_FILE
    full = truth / generator.FULL_STREAM_FILE
    rows = read(prefix)
    keys = [tuple(key) for key in manifest["held_out_keys"]]
    key = PC.latest_draw_key(rows)
    for next_key in keys:
        if PC.next_draw_key(key, cal["sessions"]) != next_key:
            raise Refused("practice calendar is missing a successor slot")
        key = next_key
    return prefix, full, len(rows), len(rows) + len(keys)


def vault_path(private, stream_id):
    return private / "data" / "practice_vault" / f"{stream_id}_CONTAINS_UNSEEN.json"


def install_live_model(out, private, ws):
    """The first model, its rows, their binding and Step 5's own record of it, byte for byte, where a
    retrain looks for the live model. The loop's own copy names its model by a full path; this one must not."""
    live, rows = Path("models/reinforcement"), out / "survivors_with_scores.json"
    first = {role: Path(loop.load_checkpoint(ws)[role]["path"]) for role in ("model", "scored", "sidecar")}
    binding, model = private / "checkpoint" / sidecar_path_for(first["scored"]).name, live / first["model"].name
    (out / live).mkdir(parents=True, exist_ok=True)
    k3._replace_file(out / model, first["model"].read_bytes())
    k3._replace_file(rows, first["scored"].read_bytes())
    if os.path.lexists(binding):
        k3._replace_file(sidecar_path_for(rows), checked_path(binding).read_bytes())
    k3._replace_file(out / live / "best_model.meta.json",
                     checked_path(private / "checkpoint" / STEP5_RECORD).read_bytes())


def prepare_retrains(out, private, ws, paths):
    """Before the first draw, when WATCHER approves the retrains: install the live model and name what
    every retrain would miss. At person nothing is written: Chapter 13 would count the rows."""
    from agents import retrain_check, retrain_swap, watcher_trigger_approval as approval

    policy = approval.load_policy(out / approval.POLICY)
    if approval.selected(policy) != "watcher":
        return
    install_live_model(out, private, ws)
    score, fit = (read(out / "agent_manifests" / f"{name}.json")["default_params"]
                  for name in ("full_scoring", "reinforcement"))
    config, missing = Path(loop.LoopRunner(None, ws)._step6_config_path()), []

    def pin():
        return load_pinned(out / score["config"], expect_npz=out / score["survivors"])

    def live_model():       # what item 26 asks of the live model before it votes, with its own functions
        rows = PC.load_rows(current_pointer(paths, ws).path)
        recipe = retrain_swap.recipe_of(out, pin().step5_record(), {"step2_apply": "on"})
        # Not here: whether it has seen some of the held-back draws. They move; each request asks.
        retrain_check._live_seen(out, fit, rows, len(rows), recipe)
        names, _ = retrain_check._names(out, fit.get("output_dir") or "models/reinforcement",
                                        fit.get("survivors") or "survivors_with_scores.json")
        retrain_swap.verify_bundle(out, names, {role: workspace.sha256_file(out / name)
                                                for role, name in names.items()}, lambda _: True)

    for name, look in ((config.name, config.read_bytes), ("Step 2 pin", pin),
                       ("a first model that can be compared", live_model)):
        try:
            look()
        except (Step2ConfigError, OSError, ValueError, KeyError, TypeError) as exc:
            missing.append(f"{name} ({exc})")
    if missing:
        raise Refused("WATCHER approves the retrains of this practice, and they need: " + "; ".join(missing))


def setup(a):
    out = checked_path(a.workspace, missing=True)
    private = checked_path(a.private, missing=True)
    private_paths(out, private)
    if not k3.STREAM_ID_RE.fullmatch(a.stream_id):
        raise Refused("invalid practice stream id")
    with claim(out.parent, directory=True):
        if out.exists() or private.exists():
            raise Refused(f"setup requires fresh directories; remove both {out} and {private}")
        if a.survivors is not None:
            workspace.inspect_survivors_source(a.survivors)
        private.mkdir(mode=0o700)
        prefix, full, count, total = generate(a, private)
        vault = vault_path(private, a.stream_id)
        vault.parent.mkdir(parents=True)
        k3._write_new_file(vault, full.read_bytes())
        checkpoint = {role: checked_path(getattr(a, role)) for role in ("scored", "sidecar", "model")}
        proof = read(a.checkpoint_proof)
        if proof != {"prefix_sha256": workspace.sha256_file(prefix), **{
                role + "_sha256": workspace.sha256_file(path) for role, path in checkpoint.items()}}:
            raise Refused("checkpoint proof must bind the generated prefix and all checkpoint inputs")
        if (len({p.name for p in checkpoint.values()}) != len(checkpoint)
                or checkpoint["sidecar"].name != "best_model.meta.json"):
            raise Refused("checkpoint inputs must have distinct names and the standard sidecar name")
        # Pass only owned, digest-checked copies to the ordinary importer.
        copies = private / "checkpoint"
        copies.mkdir()
        for role, path in checkpoint.items():
            copied = copies / path.name
            k3._write_new_file(copied, path.read_bytes())
            if workspace.sha256_file(copied) != proof[role + "_sha256"]:
                raise Refused(f"checkpoint input changed: {role}")
            checkpoint[role] = str(copied)
        scored_binding = sidecar_path_for(Path(a.scored).absolute())
        if os.path.lexists(scored_binding):                   # kept for prepare_retrains
            k3._write_new_file(copies / scored_binding.name, checked_path(scored_binding).read_bytes())
        k3._write_new_file(copies / STEP5_RECORD, Path(checkpoint["sidecar"]).read_bytes())
        source_side = read(checkpoint["sidecar"])
        made_aligned = "sequence_alignment" in (source_side.get("data_context") or {})
        if made_aligned != (a.sequence_alignment == "practice"):
            raise Refused("the first model and this set-up must both have sequence_alignment practice or both have it off")
        # The imported copy must never open a path declared by the source sidecar.
        if source_side.get("checkpoint_path") != checkpoint["model"]:
            original = source_side.get("checkpoint_path")
            if not isinstance(original, str) or Path(original).name != Path(checkpoint["model"]).name:
                raise Refused("checkpoint model name does not match its sidecar")
            source_side["checkpoint_path"] = checkpoint["model"]
            workspace.write_json_atomic(checkpoint["sidecar"], source_side)

        def prepare(marker):
            check_tree(out)
            # A build can be tested from an applied patch before the owner commits it.
            for name in ("agents/watcher_agent.py", "agents/watcher_loop.py", "preflight_check.py",
                         "scripts/make_loop_workspace.py", "scripts/practice/run_practice_loop.py",
                         "step23_endpoints.py"):
                source = REPO / name
                target = out / name
                if not target.is_file() or workspace.sha256_file(target) != workspace.sha256_file(source):
                    k3._replace_file(target, source.read_bytes())
            stream = out / "data" / "practice" / a.stream_id
            stream.mkdir(parents=True)
            paths = k3.stream_paths(stream)
            lineage = f"practice-{a.stream_id}-L001"
            practice = {"schema": loop.PRACTICE_SCHEMA, "total_records": total, "step2_apply": "on"}
            if a.sequence_alignment == "practice":      # the setting: Step 3 reads it from the marker
                practice["sequence_alignment"] = "practice"
            marker.update(practice=practice,
                          publication_dir=str(stream), watched_pointer=str(paths["current"]),
                          lineage_id=lineage,
                          stream={"stream_id": a.stream_id, "watch_pointer": str(paths["current"]),
                                  "ledger_dir": str(paths["grades"].parent)})
            marker.pop("source")
            workspace.cmd_import_checkpoint(SimpleNamespace(workspace=str(out), survivors=a.survivors,
                                                            **checkpoint),
                                            practice_setup=True, practice_marker=marker)
            if a.survivors is not None:
                loop.derive_histories(out, PC.load_rows(prefix))
                config = Path(a.scored).absolute().with_name("optimal_scorer_config.json")
                pin = pin_path_for(config)
                if loop.practice_aligned(marker):       # Step 3 reads each trial's session and threshold there
                    k3._replace_file(out / "optimal_window_config.json", checked_path(
                        config.with_name("optimal_window_config.json")).read_bytes())
                if os.path.lexists(pin):
                    for path in (config, pin):
                        k3._replace_file(out / path.name, checked_path(path).read_bytes())
                    load_pinned(out / config.name, expect_npz=out / workspace.SURVIVORS)
            ws = loop.Workspace(str(out), marker)
            loop.require_step5_diagnostics_declared(ws)
            loop.load_checkpoint(ws)
            # Import provenance remains private. The learner only needs the installed hashes.
            record = read(ws.checkpoint_path)
            provenance = record.pop("source")
            if a.survivors is not None:
                provenance["survivors"] = str(Path(a.survivors).absolute())
                workspace.write_json_atomic(private / "checkpoint_provenance.json", provenance)
            workspace.write_json_atomic(ws.checkpoint_path, record)
            workspace.cmd_publish(SimpleNamespace(workspace=str(out), history=str(prefix), upto=count,
                                                  lineage_id=lineage, published_utc=None,
                                                  no_outcome_known=False), practice_marker=marker)
            current = k3.read_pointer(paths["current"], a.stream_id)
            marker["practice"]["genesis_sha256"] = current.sha256
            workspace.write_json_atomic(stream / "delay.json", {"schema": k3.SCHEMA_DELAY,
                                                                 "release_delay_seconds": 0})
            workspace.write_json_atomic(private / "binding.json", {
                "workspace": str(out), "marker_sha256": loop.sha256_obj(marker)})
            sync_tree(private)
            workspace._fsync_dir(private.parent)
            sync_tree(out)
            workspace._fsync_dir(out.parent)
            try:
                workspace.write_json_atomic(out / READY, marker)
            except BaseException:
                (out / READY).unlink(missing_ok=True)
                workspace._fsync_dir(out)
                raise

        options = SimpleNamespace(source=str(REPO), workspace=str(out), rev=None, shared=False,
                                  overlay_uncommitted=False, stream_id=a.stream_id,
                                  execution_set_nodes="localhost",
                                  manifest_fragments=None)
        return workspace.cmd_create(options, prepare_practice=prepare)


def receivers(out, *, stage_links=None):
    checked_path(out / READY)
    ws = loop.load_workspace(str(out))
    practice = ws.marker.get("practice")
    if (not isinstance(practice, dict) or practice.get("schema") != loop.PRACTICE_SCHEMA
            or ws.marker.get("workspace") != str(out)
            or ws.marker.get("execution_set_nodes") != "localhost"
            or ws.marker.get("offline_check", {}).get("offline") is not True
            or not k3.STREAM_ID_RE.fullmatch(ws.stream_id)):
        raise Refused("workspace does not have a complete offline practice marker")
    stream_root = out / "data" / "practice" / ws.stream_id
    linked = check_tree(out, stage_root=stream_root if stage_links is not None else None,
                        control=stream_root / "predictions" / "random_control")
    if stage_links is not None:
        stage_links.extend(linked)
    paths = k3.guard_root(stream_root, ws.stream_id)
    expected = {"stream_id": ws.stream_id, "watch_pointer": str(paths["current"]),
                "ledger_dir": str(paths["grades"].parent)}
    if ws.marker["stream"] != expected or paths["grades"] != Path(ws.grades):
        raise Refused("crossed practice receivers")
    loop.bind_stream(ws)
    raw = read(ws.checkpoint_path)
    inputs = [raw[k]["path"] for k in ("scored", "model", "sidecar") if raw.get(k)]
    if "models_dir" in raw:
        inputs.append(raw["models_dir"])
    for value in inputs:
        path = checked_path(value)
        if out not in path.parents:
            raise Refused("checkpoint receiver is outside the workspace")
    loop.load_checkpoint(ws)
    return ws, paths


def current_pointer(paths, ws, name="current"):
    return k3.read_pointer(paths[name], ws.stream_id)


def launch_learner(a, out, request):
    cmd = [sys.executable, "-m", "scripts.practice.run_practice_loop", "_learn",
           "--workspace", str(out), "--request", request, "--primary-k", str(a.primary_k)]
    if a.seal_k:
        cmd += ["--seal-k", *map(str, a.seal_k)]
    if a.loop_replay_approval_fixture:
        cmd += ["--loop-replay-approval-fixture", str(checked_path(a.loop_replay_approval_fixture))]
    env = {"PATH": os.environ.get("PATH", os.defpath), "PYTHONDONTWRITEBYTECODE": "1"}
    for name in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES",
                 "TFM_WATCHER_HALT_PATH", "TFM_WATCHER_HALT_LEGACY"):
        if name in os.environ:
            env[name] = os.environ[name]
    result = subprocess.run(cmd, cwd=out, close_fds=True, env=env, stdin=subprocess.DEVNULL)
    if result.returncode:
        raise Refused(f"practice learn exited with status {result.returncode}")


def learner(a):
    out = checked_path(a.workspace)
    loop.require_practice_running(out)
    # The coordinator holds this claim across both phases. An ordinary entry cannot acquire it
    # and become a learner.
    try:
        with claim(out / CLAIM, existing=True):
            pass
    except Refused as exc:
        if str(exc) != "practice runner is busy":
            raise
    else:
        raise Refused("internal learner requires a running practice coordinator")
    ws, _ = receivers(out)
    from agents.watcher_agent import WatcherAgent, WatcherConfig
    with cwd(out):
        watcher = WatcherAgent(loop.configure_practice_watcher(WatcherConfig(), out))
        return loop.LoopRunner(watcher, ws, primary_k=a.primary_k, seal_k=a.seal_k or [a.primary_k],
                               practice_request=a.request, histories="pinned",
                               fixture=a.loop_replay_approval_fixture).run()


def cycle_for(ws, request, arm):
    matching = []
    for directory in loop._cycle_dirs(ws):
        ctx, _ = loop.read_json(Path(directory) / "context.json")
        if ctx and ctx.get("practice_request") == request:
            record, _ = loop.read_json(Path(directory) / "cycle.json")
            if record and record.get("state") == loop.ABANDONED_BEFORE_GRADE:
                continue
            matching.append((directory, ctx, record))
    if len(matching) > 1:
        raise Refused("ambiguous practice cycle for this released pointer")
    if not matching:
        return None
    directory, ctx, record = matching[0]
    if record is None:
        return None
    if record["state"] not in loop.HANDING_STATES:
        reason = record.get("reason")
        raise Refused(f"practice WATCHER stopped: {reason}. {loop.PRACTICE_GRADE_RECOVERY}")
    decision = read(Path(directory) / "decision.json")
    hand = record.get("hand_on") or {}
    if (loop.decision_unbound(ctx, decision, ws.marker, allow_full=bool(ctx.get("regime_policy")))
            or record.get("context_sha256") != ctx["context_sha256"]
            or decision.get("decision_sha256") != record.get("decision_sha256")
            or hand.get("arm") != arm or hand.get("target") != ctx["target_draw"]
            or hand.get("dataset_version_id") != ctx["dataset"]["version_id"]):
        raise Refused("completed practice seal is not bound to this request")
    loop.assert_no_live_children(ws, directory)
    return ctx, hand


def waiting_for_approval(ws, request):
    runner = loop.LoopRunner(None, ws)
    latest = runner.latest()
    if latest is None:
        return False
    directory = Path(latest)
    if (directory / "cycle.json").exists() or (directory / "approval.json").exists():
        return False
    ctx, _ = loop.read_json(directory / "context.json")
    pending, _ = loop.read_json(directory / "pending.json")
    if not ctx or ctx.get("practice_request") != request or pending is None:
        return False
    decision, _ = loop.read_json(directory / "decision.json")
    if runner._pending_unbound(latest, ctx, decision, pending):
        raise Refused("practice approval request is unbound")
    used = [n for n in ("pre_seal.json", f"swap-regime-{directory.name}.jsonl") if (directory / n).exists()]
    print(f"[practice] waiting for approval: {ctx['cycle_id']} request {pending['request_id']}" + (
        f"; approval.json is missing, but {' and '.join(used)} show that this yes was used: put it back" * bool(used)))
    return True


def verify_seal(ws, ctx, hand):
    entries = [item for item in PC.read_ledger(ws.ledger) if item[0] == hand["ledger_line"]]
    receipts = PC.read_receipts(ws.receipts)
    if len(entries) != 1 or (hand["ledger_line"], hand["line_sha256"]) not in receipts:
        raise Refused("practice seal is missing or ambiguous before intake")
    _, digest, record, error = entries[0]
    ds = ctx["dataset"]
    if (error or digest != hand["line_sha256"] or PC._check_shape(record, "live")
            or record.get("record_sha256") != hand["record_sha256"]
            or record.get("dataset_sha256") != workspace.sha256_file(ds["path"])
            or record.get("dataset_sha256") != ds["sha256"]
            or record.get("dataset_version_id") != ds["version_id"]
            or record.get("arm_id") != hand["arm"] or PC.draw_key(record["target"])
            != PC.draw_key(ctx["target_draw"])):
        raise Refused("practice seal readback failed before intake")


def recover_stage_link(out, private, ws, paths, links, arm):
    """Finish the unlink from K3's link/unlink window, then let K3 stage normally."""
    refused = Refused("linked paths are not an interrupted practice stage")
    versions = [path for path in links if k3.STRICT_VERSION_FILE_RE.fullmatch(path.name)]
    if len(links) != 2 or len(versions) != 1:
        raise refused
    final, = versions
    tmp, = (path for path in links if path != final)
    temp_name = re.fullmatch(rf"\.{re.escape(final.name)}\.([1-9][0-9]*)\.part", tmp.name)
    if not temp_name:
        raise refused

    with PC.file_lock(paths["lock"]):
        checked_path(final, links=2)
        checked_path(tmp, links=2)
        if not tmp.samefile(final):
            raise refused
        phase = read(out / PHASE)
        cur = current_pointer(paths, ws)
        if (phase["state"] != "sealed" or phase["arm"] != arm
                or phase["request"] != workspace.sha256_file(paths["current"])
                or phase["predecessor"] != cur.sha256 or final == Path(cur.path)
                or (paths["candidate"].exists()
                    and current_pointer(paths, ws, "candidate").sha256 != cur.sha256)):
            raise refused
        completed = cycle_for(ws, phase["request"], arm)
        if completed is None:
            raise refused
        ctx, hand = completed
        if phase["cycle"] != ctx["cycle_id"] or phase["hand"] != hand:
            raise refused
        verify_seal(ws, ctx, hand)

        # K3 completes the intake journal before writing version bytes. The run ID
        # embeds the same PID as the temporary name, including on a retried intake.
        closed, tail = PC._jsonl_closed_lines(paths["known"])
        records = []
        for _, line in closed:
            if line.endswith(PC.TORN_CLOSER.rstrip(b"\n")):
                continue
            record = json.loads(line)
            if not isinstance(record, dict) or record.get("schema") not in (
                    PC.SCHEMA_OUTCOME_KNOWN, PC.SCHEMA_OUTCOME_KNOWN_INTENT,
                    PC.SCHEMA_OUTCOME_KNOWN_DONE):
                raise refused
            records.append(record)
        source = f"practice:{ws.stream_id}"
        if tail or not records or records[-1].get("schema") != PC.SCHEMA_OUTCOME_KNOWN_DONE:
            raise refused
        done = records[-1]
        intent = next((r for r in reversed(records[:-1])
                       if r.get("schema") == PC.SCHEMA_OUTCOME_KNOWN_INTENT
                       and r.get("run_id") == done.get("run_id")), {})
        run_id = intent.get("run_id", "")
        intake_time = PC.parse_utc(intent.get("t_req"))
        stamp = final.name.split("-")[1]
        published = datetime.strptime(stamp, "%Y%m%dT%H%M%S%fZ").replace(tzinfo=timezone.utc)
        target = PC.draw_key(ctx["target_draw"])
        known = PC.OutcomeKnown(paths["known"]).known(target)
        if (intent.get("source") != source or done.get("run_id") != run_id
                or done.get("keys_read") != 1 or intake_time is None or known is None
                or not re.fullmatch(rf"intake-[0-9]{{8}}T[0-9]{{12}}Z-{temp_name[1]}-[0-9a-f]{{12}}",
                                    run_id)
                or known > published or intake_time > published
                or PC.parse_utc(cur.published_utc) >= published):
            raise refused

        rows, keys = k3._keys_of(cur.path)
        vault = checked_path(vault_path(private, ws.stream_id))
        next_keys, row = k3._vault_reader(vault, max(keys, key=PC.time_order_key))()
        expected = json.dumps(rows + [row], separators=(",", ":")).encode("ascii")
        if (next_keys != [target] or not final.name.endswith(f"-{PC.sha256_bytes(expected)[:12]}.json")
                or final.read_bytes() != expected):
            raise refused
        tmp.unlink()
        PC._fsync_dir_strict(final)


def random_control(out, action):
    """Random pools beside TFM's own, in a folder and a program of their own (owner's order, 2026-12-26). They only watch: whatever goes wrong is one line, never the end of a cycle."""
    for _ in range(2 if action == "start" else 1):      # a failed start once more: behind the first seal no master seed is made
        done = False
        try:
            policy, _ = loop.read_owned_json(str(out / "watcher_policies.json"))
            section = (policy or {}).get("random_control") or {}
            if section.get("mode") != "practice":
                return
            p = subprocess.run([sys.executable, "-B", str(REPO / "scripts/practice/random_control.py"), action, str(out),
                                str(os.getpid())], cwd=out, timeout=section["timeout_seconds"], stdin=subprocess.DEVNULL,
                               capture_output=True, text=True, errors="replace")
            done = p.returncode == 0
            said = ((p.stdout if done else p.stderr).strip().splitlines() or ["no message"])[-1][:200]
            said = said if done else f"not recorded (exit {p.returncode}: {said})"
        except Exception as exc:  # noqa: BLE001 - see above
            said = f"not recorded ({type(exc).__name__})"
        print(f"[practice] random control, {action}: {said}")
        if done:
            return


def grade_candidate(out, ws, paths, arm, options):
    with cwd(out):
        request = workspace.sha256_file(paths["candidate"])
        grader = loop.LoopRunner(None, ws, primary_k=options.primary_k,
                                 seal_k=options.seal_k or [options.primary_k],
                                 practice_request=request, histories="pinned",
                                 fixture=options.loop_replay_approval_fixture)
        directory, context = grader.grade_practice_candidate(paths["candidate"])
        if (context.get("context_sha256") != loop._ctx_digest(context)
                or context["primary_arm"] != arm
                or context["watched_pointer"]["sha256"] != request):
            raise Refused("candidate grading context changed")
        result = read(Path(directory) / "c13_result.json")
        return context, result


def advance(a, out, private, ws, paths):
    """Process one successor. None means a release completed and the loop can continue."""
    arm = f"step6_k{a.primary_k}"
    cur = current_pointer(paths, ws)
    candidate = current_pointer(paths, ws, "candidate") if paths["candidate"].exists() else None
    phase_path = out / PHASE
    phase = read(phase_path) if phase_path.exists() else None
    request = workspace.sha256_file(paths["current"])
    args = SimpleNamespace(root=paths["root"], stream_id=ws.stream_id, primary_arm=arm,
                           delay_config=paths["root"] / "delay.json",
                           source=f"vault:{vault_path(private, ws.stream_id)}")
    if not phase or phase["state"] == "released":
        if candidate and candidate.sha256 != cur.sha256:
            raise Refused("foreign pending candidate")
        if phase:
            prior = cycle_for(ws, phase["request"], arm)
            if phase["candidate"] != cur.sha256 or phase["arm"] != arm or prior is None:
                raise Refused("current or primary arm differs from the recorded practice release")
        if not phase and cur.sha256 != ws.marker["practice"]["genesis_sha256"]:
            raise Refused("practice current has advanced without a recorded release")
        if cur.record_count == ws.marker["practice"]["total_records"]:
            print("[practice] exhausted")
            return 0
        phase = {"state": "learning", "request": request, "predecessor": cur.sha256,
                 "arm": arm, "learner_isolation": "separate_folders"}
        workspace.write_json_atomic(phase_path, phase)
    if phase["arm"] != arm:
        raise Refused("primary arm differs from the recorded practice request")
    if phase["state"] == "learning" and (
            phase["request"] != request or (candidate and candidate.sha256 != cur.sha256)):
        raise Refused("current changed or candidate pending before learner dispatch")
    completed = cycle_for(ws, phase["request"], arm)
    if phase["state"] == "learning":
        if completed is None and waiting_for_approval(ws, request):
            return 0
        if completed is None:
            launch_learner(a, out, request)
            ws, paths = receivers(out)
            if workspace.sha256_file(paths["current"]) != request:
                raise Refused("current changed during the practice seal cycle")
            completed = cycle_for(ws, request, arm)
        if completed is None:
            if waiting_for_approval(ws, request):
                return 0
            raise Refused("WATCHER did not finish a seal cycle")
        ctx, hand = completed
        verify_seal(ws, ctx, hand)
        phase.update(state="sealed", cycle=ctx["cycle_id"], hand=hand)
        workspace.write_json_atomic(phase_path, phase)
    if completed is None:
        raise Refused("recorded practice cycle is missing")
    ctx, hand = completed
    if phase.get("cycle") != ctx["cycle_id"] or phase.get("hand") != hand:
        raise Refused("recorded practice cycle or seal has changed")
    target = PC.draw_key(ctx["target_draw"])
    if phase["state"] == "sealed" and (candidate is None or candidate.sha256 == cur.sha256):
        if request != phase["request"] or cur.sha256 != phase["predecessor"]:
            raise Refused("current changed before practice intake")
        random_control(out, "seal")         # the last moment before the draw is revealed; a restart comes here too
        k3.do_stage(args)
        if not paths["candidate"].exists() or (
                candidate := current_pointer(paths, ws, "candidate")).sha256 == cur.sha256:
            print("[practice] exhausted")
            return 0
    if (candidate is None or candidate.predecessor_sha256 != phase["predecessor"]
            or PC.draw_key(candidate.last_draw) != target
            or candidate.record_count != ctx["dataset"]["record_count"] + 1
            or phase.get("candidate", candidate.sha256) != candidate.sha256
            or cur.sha256 not in (phase["predecessor"], candidate.sha256)):
        raise Refused("candidate does not match the sealed practice successor")
    candidate_pointer = workspace.sha256_file(paths["candidate"])
    if phase.get("candidate_pointer", candidate_pointer) != candidate_pointer:
        raise Refused("practice candidate pointer changed after staging")
    if phase["state"] == "sealed":
        phase.update(state="staged", candidate=candidate.sha256, candidate_pointer=candidate_pointer)
        workspace.write_json_atomic(phase_path, phase)
    if cur.sha256 == candidate.sha256 and phase["state"] != "graded":
        raise Refused("practice current advanced before its durable grade")
    def governing():
        return PC.governing_grade(PC.key_grade_lines(
            PC._read_grades(ws.grades), *target, arm, candidate.version_id, candidate.sha256))

    if phase["state"] == "staged":
        grading_context, result = grade_candidate(out, ws, paths, arm, a)
        loop.require_practice_running(out)
    grade = governing()
    if phase["state"] == "staged" and grade is not None and grade["state"] in ACCEPTED:
        bad = loop.check_grade(grading_context, result, ws)
        if bad or result["sealed"]["due_grade"]["state"] != grade["state"]:
            raise Refused(f"candidate Chapter 13 result does not match the durable grade: {bad}")
    if grade is None:
        raise Refused("no governing candidate grade")
    if grade["state"] in ACCEPTED and any(
            grade.get(key) != hand[key] for key in ("ledger_line", "line_sha256", "record_sha256")):
        raise Refused("candidate grade does not match the completed seal")
    ref = {"grade_key": grade["grade_key"], "state": grade["state"], "arm_id": arm}
    if phase.get("grade", ref) != ref:
        raise Refused("durable candidate grade differs from the handoff record")
    if grade["state"] not in (*k3.RELEASE_STATES, *k3.RELEASE_WITH_NOTICE):
        raise Refused(f"candidate grade unsettled: {grade['state']}")
    phase.update(state="graded", grade=ref)
    workspace.write_json_atomic(phase_path, phase)
    k3.do_release(args)
    phase["state"] = "released" if grade["state"] in ACCEPTED else "stopped"
    workspace.write_json_atomic(phase_path, phase)
    random_control(out, "grade")
    print(f"[practice] {phase['state']}: {grade['state']}")
    return None if phase["state"] == "released" else 1


def run(a):
    if a.primary_k < 1:
        raise Refused("a positive primary k is required")
    out, private = checked_path(a.workspace), checked_path(a.private)
    private_paths(out, private)
    ws, paths = receivers(out, stage_links=[])
    check_tree(private)
    binding = read(private / "binding.json")
    if binding != {"workspace": str(out), "marker_sha256": loop.sha256_obj(ws.marker)}:
        raise Refused("private storage belongs to a different practice setup")
    checked_path(vault_path(private, ws.stream_id))
    if k3._load_delay(paths["root"] / "delay.json")[0] != 0:
        raise Refused("practice release delay must be zero")
    loop.require_practice_running(out)
    with claim(out / CLAIM):
        stage_links = []
        ws, paths = receivers(out, stage_links=stage_links)
        if stage_links:
            recover_stage_link(out, private, ws, paths, stage_links, f"step6_k{a.primary_k}")
        if (out / PHASE).exists() and read(out / PHASE)["state"] == "stopped":
            raise Refused("previous practice release was not settled for further learning")
        if not (out / PHASE).exists():
            prepare_retrains(out, private, ws, paths)
        random_control(out, "start")
        while True:
            loop.require_practice_running(out)
            status = advance(a, out, private, ws, paths)
            if status is not None:
                return status


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("setup")
    for field in ("workspace", "private", "stream-id", "spec", "checkpoint-proof",
                  "scored", "sidecar", "model"):
        create.add_argument(f"--{field}", required=True)
    create.add_argument("--survivors", metavar="FILE")
    create.add_argument("--holdout", type=int, required=True)
    create.add_argument("--controls-seed", type=int)
    create.add_argument("--sequence-alignment", choices=["off", "practice"], default="off",
                        help="practice: one session, and a survivor keeps its place (utils/sequence_alignment.py)")
    execute = commands.add_parser("run")
    execute.add_argument("--workspace", required=True)
    execute.add_argument("--private", required=True)
    execute.add_argument("--primary-k", type=int, required=True)
    execute.add_argument("--seal-k", type=int, nargs="+")
    execute.add_argument("--loop-replay-approval-fixture")
    internal = commands.add_parser("_learn")
    internal.add_argument("--workspace", required=True)
    internal.add_argument("--request", required=True)
    internal.add_argument("--primary-k", type=int, required=True)
    internal.add_argument("--seal-k", type=int, nargs="+")
    internal.add_argument("--loop-replay-approval-fixture")
    old_umask = os.umask(0o077)
    try:
        a = parser.parse_args(argv)
        return {"setup": setup, "run": run, "_learn": learner}[a.command](a)
    except (ValueError, KeyError, TypeError, OSError, subprocess.SubprocessError, workspace.Refused,
            k3.Refused, k3.NotReady, loop.LoopRefusal, Step2ConfigError) as exc:
        print(f"[practice] REFUSED {exc}", file=sys.stderr)
        return 2
    finally:
        os.umask(old_umask)


if __name__ == "__main__":
    sys.exit(main())
