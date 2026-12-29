#!/usr/bin/env python3
"""Set up an isolated item 6 loop workspace (replay mode). It never runs the loop.

Plan: docs/drafts/item6_v1/PLAN_ITEM6_v4_20261130.md §3.9, §3.11 (lane D files).
Probe that shaped the offline part: docs/drafts/item6_v1/PROBE_OFFLINE_D_20261130.md.

Subcommands (each exits 0 on success, 2 on a refusal; a refusal writes nothing, but for one case: the two stream
settings files of `create --real` are whole and stay when a later step of it refuses):

  create            --source REPO --workspace DIR [--rev REV] [--execution-set-nodes localhost]
                    [--manifest-fragments DIR] [--overlay-uncommitted] [--shared] [--real]
      `git clone --no-hardlinks` of REPO into DIR (DIR must not exist or be empty, and must not be
      inside REPO). The source is only read. Then, in the CLONE only:
        * dataset_provisioning.json declaring zero nodes (git-ignored; P0.5 manifest of this clone);
        * the Step 1 manifest gets `execution_set_nodes: null` in default_params if it lacks the
          key (recorded as a clone delta, path and sha256 before and after). Null keeps every
          argv unchanged; the loop passes the marker's value, so the run's execution set is an
          EXPLICIT local-only set (execution_set.py:589-597, Beta R3 Q4);
        * optional manifest fragments: <DIR>/<manifest>.json = {"default_params": {...}} merged
          into agent_manifests/<manifest>.json (keys added only; an existing key with another
          value is refused);
        * the real resolver (execution_set.resolve_execution_set, run in a fresh process in the
          clone) must return only local nodes for the declared set, else refused;
        * loop_workspace.json marker (schema tfm.loop.workspace.v1), written last.
      --real (M1 item 16): the marker says mode real and names the real stream of the clone's
      configs/real_stream.json (read by item 6's load_real_binding; refused without it): the root's
      real path and the config's sha256, which the loop compares at every start, and the root's
      device and inode as a note that nothing compares. [items 52/53] The stream's folder, unless it is
      the source itself, gets the clone's configs/scraper_6p2.json and watcher_policies.json where they
      are absent (the grade_draw_time switch Chapter 13 reads there), before the clone is put in place;
      the same bytes there are left as they are; other bytes, or a file that cannot be read, refuse.
      Nothing else of the stream is opened; a missing configs/ folder there is made.

  import-checkpoint --workspace DIR --scored FILE --sidecar FILE --model FILE
                    [--survivors FINISHED_STEP1_NPZ]
      Copies the three files into DIR/loop_runs/checkpoint_import/, checks the sidecar's
      data_context.training_input names the scored file's sha256 and row count, and that the
      sidecar's checkpoint_path names the model file; rewrites the COPIED sidecar's
      checkpoint_path to the copied model; writes DIR/loop_runs/training_checkpoint.json
      (origin "imported", the source paths and every sha256). Refused if the marker is missing,
      a checkpoint already exists, or any check fails. With --survivors, also installs the
      finished Step 1 NPZ at the workspace root and records its source, sha256 and size.

  publish           --workspace DIR --history FILE --upto N [--published-utc ISO]
                    [--lineage-id ID] [--no-outcome-known]
      Publishes the first N draws, in RELEASE order (date, then midday before evening), of a JSON
      history (list of {date, session, draw}, any file order) as a new immutable version in
      DIR/loop_pub/, written in canonical file order (DAILY3 consumer contract §9 MUST 7), with
      first_draw/last_draw the chronological first and latest keys; then moves
      DIR/loop_pub/daily3_current.json to it (temp, fsync, os.replace). Before any version byte,
      the draws new in this version get outcome-known (K1) lines in the stream's known log
      (<ledger_dir>/outcome_known.jsonl) through pool_contract.outcome_known_intake.
      published_utc defaults to now, after those lines. Successor of the current pointer: same
      lineage, predecessor_sha256 = current sha256, N > current record count, every current draw
      kept unchanged and every new draw later than the current latest. Synthetic or back draws;
      values are never printed. [ITEM6 fix s27a: Beta X-ITEM6 R1 Finding 2]

  check-offline     --workspace DIR
      Re-runs the resolver check of `create` and prints it as JSON.

Hard rules kept: no git commit or push, no network, no GPU, writes only inside --workspace
(create --real: also the two files above in the stream's folder).
"""
import argparse
import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

MARKER = "loop_workspace.json"
MARKER_SCHEMA = "tfm.loop.workspace.v1"
CHECKPOINT = os.path.join("loop_runs", "training_checkpoint.json")
CHECKPOINT_SCHEMA = "tfm.loop.training_checkpoint.v1"
IMPORT_DIR = os.path.join("loop_runs", "checkpoint_import")
PUB_DIR = "loop_pub"
LEDGER_DIR = "loop_ledger"   # [ITEM6 sync] the stream's ledger dir (sealed ledger, receipts, grades, known log)
POINTER = "daily3_current.json"
STEP1_MANIFEST = os.path.join("agent_manifests", "window_optimizer.json")
PROVISIONING = "dataset_provisioning.json"
TRAINING_INPUT_SCHEMA = "tfm.step5.training_input.v1"     # utils/training_input.py:22


class Refused(Exception):
    pass


def _now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fsync_dir(d):
    fd = os.open(d, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_json_atomic(path, obj, *, before_replace=None):
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp_", dir=d)
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(obj, f, indent=2, sort_keys=True)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        if before_replace is not None:
            before_replace(tmp)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    _fsync_dir(d)


def _git(args, cwd=None):
    p = subprocess.run(["git"] + args, cwd=cwd, capture_output=True, text=True)
    if p.returncode != 0:
        raise Refused(f"git {' '.join(args)}: {p.stderr.strip()[:300]}")
    return p.stdout.strip()


def _inside(child, parent):
    child, parent = os.path.realpath(child), os.path.realpath(parent)
    return child == parent or child.startswith(parent.rstrip(os.sep) + os.sep)


def load_marker(ws):
    p = os.path.join(ws, MARKER)
    if not os.path.isfile(p):
        raise Refused(f"NOT_A_LOOP_WORKSPACE: {p} is missing")
    with open(p) as f:
        m = json.load(f)
    if m.get("schema") != MARKER_SCHEMA or os.path.realpath(m.get("workspace", "")) != os.path.realpath(ws):
        raise Refused(f"NOT_A_LOOP_WORKSPACE: marker {p} does not name this workspace")
    return m


# ------------------------------------------------------------------------------- offline ----
_RESOLVE_SRC = r"""
import json, os, sys
root = sys.argv[1]; nodes = json.loads(sys.argv[2])
sys.path.insert(0, root)
import execution_set as XS
try:
    s = XS.resolve_execution_set(backend="legacy", invoked_by="make_loop_workspace",
                                 declared_nodes=nodes, repo_root=root)
    print(json.dumps({"resolved": True, "set_id": s.set_id(), "node_ids": list(s.node_ids()),
                      "remote": [n.node_id for n in s.nodes if not n.local],
                      "remote_execution": bool(s.remote_execution),
                      "p05_targets": [[t.node_id, bool(t.local)] for t in s.dataset_verification_targets()]}))
except XS.ExecutionSetError as e:
    print(json.dumps({"resolved": False, "error": str(e)[:500]}))
"""


def resolve_in_clone(clone, nodes_csv):
    nodes = [x.strip() for x in str(nodes_csv or "").split(",") if x.strip()] if nodes_csv else None
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
    p = subprocess.run([sys.executable, "-c", _RESOLVE_SRC, clone, json.dumps(nodes)],
                       cwd=clone, capture_output=True, text=True, env=env, timeout=120)
    if p.returncode != 0:
        raise Refused(f"resolver check failed to run: {p.stderr.strip()[-300:]}")
    out = json.loads(p.stdout.strip().splitlines()[-1])
    out["declared_nodes"] = nodes
    out["offline"] = bool(out.get("resolved")) and not out.get("remote") and not out.get("remote_execution")
    return out


# ---------------------------------------------------------------------------- real stream ----
def stage_release():
    """scripts/stage_release.py. Its import hides the GPUs of its own process; the loop hands its
    environment on to its steps, so that setting is taken back here."""
    unset = "CUDA_VISIBLE_DEVICES" not in os.environ
    from scripts import stage_release as SR
    if unset:
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    return SR


def real_marker(binding):
    """[M1 item 16] What a real workspace's marker says about its stream. `create --real` writes it;
    the loop makes it again from the config at each start and compares (agents/watcher_loop.py
    require_real_binding)."""
    p = stage_release().stream_paths(binding.root)
    device, inode = binding.root_identity
    pointer = str(p["current"])
    return {"mode": "real", "publication_dir": str(binding.root), "watched_pointer": pointer,
            "stream": {"stream_id": binding.stream_id, "watch_pointer": pointer,
                       "ledger_dir": str(p["grades"].parent)},
            "real": {"root": str(binding.root),
                     "config_sha256": binding.settings.real_config_sha256,
                     "note": {"root_device": device, "root_inode": inode}}}


def real_marker_of(clone):
    """real_marker for the config committed in `clone`."""
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if repo not in sys.path:
        sys.path.insert(0, repo)
    SR = stage_release()
    try:
        return real_marker(SR.load_real_binding(clone))
    except SR.Refused as e:
        raise Refused(f"{e}: {SR.REAL_CONFIG_REL} of the clone") from None


def _look(path):
    """os.lstat(path); None only for a name truly missing there (FileNotFoundError). Any other failure goes on."""
    try:
        return os.lstat(path)
    except FileNotFoundError:
        return None


def stream_settings(clone, root, src, record=None):
    """[items 52/53] What the real stream's folder lacks of the two files its grading reads there
    (chapter_13_diagnostics.stream_draw_times): [(path there, the clone's bytes)], every one checked
    before any is written. The same bytes there: nothing to do. Other bytes, or a file or folder that
    cannot be read, or a link or no plain file in its place (the link half of item 6's _isolated_file; a second
    hard link is no fault here, as nothing is written over a file there): refused by name. The folder is the source
    checkout itself: nothing is copied or compared. `record`, when given, gets {"path", "sha256"} of both files as
    they stand there after the copy (the marker's "stream_settings"; sha256 None: absent in the source checkout)."""
    try:
        same = _look(src) is not None and os.path.samefile(root, src) or root == src   # src gone: never written at its name
        todo, SR = [], stage_release()
        for rel in (SR.SCRAPER_CONFIG_REL, "watcher_policies.json"):  # the switch last
            there = os.path.join(root, rel)
            if same:
                want = None if _look(there) is None else Path(there).read_bytes()
                if record is not None:
                    record.append({"path": there, "sha256": want if want is None else hashlib.sha256(want).hexdigest()})
                continue
            if Path(there).resolve() != Path(there) or (st := _look(there)) is not None and not stat.S_ISREG(st.st_mode):
                raise Refused(f"STREAM_ISOLATION: {there} is not a plain file in a folder without links; nothing was copied")
            with open(os.path.join(clone, rel), "rb") as f:
                want = f.read()
            if record is not None:
                record.append({"path": there, "sha256": hashlib.sha256(want).hexdigest()})
            try:
                with open(there, "rb") as f:
                    have = f.read()
                if have != want:
                    raise Refused(f"STREAM_SETTINGS_DIFFER: {there} (sha256 {hashlib.sha256(have).hexdigest()}) is not "
                                  f"the clone's {rel} (sha256 {hashlib.sha256(want).hexdigest()}); nothing was copied. The "
                                  "stream's own programs read that file there: replace it whole by the clone's bytes "
                                  "(a new name, then a rename over it), never by removing it first")
            except FileNotFoundError:
                todo.append((there, want))
        return todo
    except OSError as e:
        raise Refused(f"STREAM_SETTINGS_UNREADABLE: {e.filename or root} ({type(e).__name__}); nothing was copied") from None


# -------------------------------------------------------------------------------- create ----
def _merge_default_params(root, path, add, deltas, why):
    before = sha256_file(path)
    with open(path) as f:
        doc = json.load(f)
    dp = doc.setdefault("default_params", {})
    added = []
    for k, v in add.items():
        if k in dp:
            if dp[k] != v:
                raise Refused(f"{path}: default_params[{k!r}] already set to another value")
            continue
        dp[k] = v
        added.append(k)
    if not added:
        return
    with open(path, "w") as f:
        json.dump(doc, f, indent=2)
        f.write("\n")
    deltas.append({"path": os.path.relpath(path, root),
                   "keys_added": added, "sha256_before": before, "sha256_after": sha256_file(path),
                   "why": why})


def cmd_create(a, *, prepare_practice=None):
    src = os.path.realpath(a.source)
    ws = os.path.abspath(a.workspace)
    if _inside(ws, src) or _inside(src, ws):
        raise Refused(f"workspace {ws} and source {src} must not contain each other")
    if os.path.exists(ws) and (not os.path.isdir(ws) or os.listdir(ws)):
        raise Refused(f"workspace {ws} exists and is not empty")
    if not os.path.isdir(os.path.join(src, ".git")) and not os.path.isfile(os.path.join(src, ".git")):
        raise Refused(f"source {src} is not a git checkout")
    real = getattr(a, "real", False)
    if real and a.stream_id:
        raise Refused("--stream-id is for replay; --real takes it from configs/real_stream.json")
    stage = ws + ".partial"
    if os.path.exists(stage):
        raise Refused(f"{stage} exists (an earlier create did not finish); remove it first")
    try:
        _git(["clone", "--quiet"] + (["--shared"] if a.shared else ["--no-hardlinks"]) + [src, stage])
        if a.rev:
            _git(["checkout", "--quiet", a.rev], cwd=stage)
        head = _git(["rev-parse", "HEAD"], cwd=stage)
        deltas = []
        overlay = []
        if a.overlay_uncommitted:
            # the source's uncommitted state (modified + untracked, never ignored files) copied over
            # the clone, so an uncommitted build can be tested; every file is recorded with sha256
            st = subprocess.run(["git", "status", "--porcelain", "-z", "--untracked-files=all"],
                                cwd=src, capture_output=True, check=True).stdout.decode()
            for ent in [e for e in st.split("\0") if e]:
                code, rel = ent[:2], ent[3:]
                if "R" in code or "C" in code:
                    raise Refused(f"overlay: rename/copy entry {rel!r} not supported")
                dst = os.path.join(stage, rel)
                if "D" in code:
                    if os.path.exists(dst):
                        os.unlink(dst)
                    overlay.append({"path": rel, "deleted": True})
                    continue
                os.makedirs(os.path.dirname(dst) or stage, exist_ok=True)
                shutil.copy2(os.path.join(src, rel), dst)
                overlay.append({"path": rel, "sha256": sha256_file(dst)})
        # zero-node provisioning manifest (git-ignored in the repo; P0.5's manifest of this clone)
        prov = os.path.join(stage, PROVISIONING)
        with open(prov, "w") as f:
            json.dump({"manifest_schema_version": 1, "_what": "loop replay workspace: zero nodes",
                       "datasets": [{"dataset_logical_name": "daily3", "nodes": []}]}, f, indent=2)
        if a.manifest_fragments:
            for fn in sorted(os.listdir(a.manifest_fragments)):
                if not fn.endswith(".json"):
                    continue
                if fn.endswith(".default_params.json"):
                    # [ITEM6 sync] lane E's fragment form: {"manifest": "agent_manifests/<x>.json",
                    # "add_keys_null": {...}} (docs/drafts/item6_v1/manifest_fragments/README.md)
                    with open(os.path.join(a.manifest_fragments, fn)) as f:
                        frag = json.load(f)
                    rel = frag.get("manifest") or ""
                    target = os.path.join(stage, rel)
                    if not rel.startswith("agent_manifests/") or not os.path.isfile(target) or \
                            not isinstance(frag.get("add_keys_null"), dict):
                        raise Refused(f"fragment {fn} names no manifest in agent_manifests/")
                    _merge_default_params(stage, target, frag["add_keys_null"], deltas,
                                          f"manifest fragment {fn} (lane E)")
                    # [ITEM6 diag level] valued keys (owner 2026-11-30 evening item 1:
                    # reinforcement diagnostics_level = "full"); parameter_bounds are not read by
                    # run_step and are left to the owner's hand-landing
                    vals = frag.get("add_keys_value", {})
                    if not isinstance(vals, dict):
                        raise Refused(f"fragment {fn}: add_keys_value is not an object")
                    if vals:
                        _merge_default_params(stage, target, vals, deltas,
                                              f"manifest fragment {fn} (valued keys)")
                    continue
                target = os.path.join(stage, "agent_manifests", fn)
                if not os.path.isfile(target):
                    raise Refused(f"fragment {fn} names no manifest in agent_manifests/")
                with open(os.path.join(a.manifest_fragments, fn)) as f:
                    frag = json.load(f)
                _merge_default_params(stage, target, frag.get("default_params") or {}, deltas,
                                      f"manifest fragment {fn}")
        _merge_default_params(stage, os.path.join(stage, STEP1_MANIFEST), {"execution_set_nodes": None},
                              deltas, "explicit local-only execution set (PROBE_OFFLINE_D W-3)")
        real_part = real_marker_of(stage) if real else {}
        record = real_part.setdefault("stream_settings", []) if real else None   # beside "real" and "stream"
        settings = stream_settings(stage, real_part["real"]["root"], src, record) if real else []
        chk = resolve_in_clone(stage, a.execution_set_nodes)
        if not chk["offline"]:
            raise Refused(f"OFFLINE_CHECK_FAILED: {json.dumps(chk)[:600]}")
        for there, data in settings:          # whole files, never over one (item 6's writer); they stay if a later step fails
            try:
                os.makedirs(os.path.dirname(there), exist_ok=True)
                stage_release()._write_new_file(there, data)
            except OSError as e:
                raise Refused(f"STREAM_SETTINGS_NOT_WRITTEN: {there} ({type(e).__name__})") from None
        if prepare_practice is not None:
            os.chmod(stage, 0o700)
        os.rename(stage, ws)
        marker = {"schema": MARKER_SCHEMA, "mode": "replay", "workspace": ws, "source": src,
                  "source_head": _git(["rev-parse", "HEAD"], cwd=src), "clone_head": head,
                  "execution_set_nodes": a.execution_set_nodes, "clone_delta": deltas,
                  "overlay_uncommitted": overlay if a.overlay_uncommitted else None,
                  "clone_kind": "shared_objects" if a.shared else "independent",
                  "provisioning_manifest": {"path": PROVISIONING, "sha256": sha256_file(
                      os.path.join(ws, PROVISIONING)), "nodes": 0},
                  "offline_check": chk,
                  "publication_dir": os.path.join(ws, PUB_DIR),
                  "watched_pointer": os.path.join(ws, PUB_DIR, POINTER),
                  # [ITEM6 sync] the declared stream lane A binds at entry (Beta R3 Finding 1;
                  # agents/watcher_loop.py load_workspace, bind_stream)
                  "stream": {"stream_id": a.stream_id or ("replay-" + os.path.basename(ws.rstrip("/"))),
                             "watch_pointer": os.path.join(ws, PUB_DIR, POINTER),
                             "ledger_dir": os.path.join(ws, LEDGER_DIR)},
                  "created_utc": _now()}
        marker.update(real_part)
        if prepare_practice is not None:
            prepare_practice(marker)
        else:
            write_json_atomic(os.path.join(ws, MARKER), marker)
    except BaseException:
        if os.path.exists(stage):
            shutil.rmtree(stage)
        raise
    print(json.dumps({"created": ws, "clone_head": head, "offline": True,
                      "clone_delta": [d["path"] for d in deltas]}))
    return 0


# ----------------------------------------------------------------------- import-checkpoint ----
def _count_rows(path):
    with open(path) as f:
        doc = json.load(f)
    if not isinstance(doc, list):
        raise Refused(f"scored file {path} is not a JSON list of rows")
    return len(doc)


SURVIVORS = "bidirectional_survivors_binary.npz"


def inspect_survivors_source(source):
    if not os.fspath(source) or ".." in Path(source).parts:
        raise Refused(f"survivors source must have a name and no parent traversal: {source!r}")
    source = Path(source).absolute()
    try:
        initial = source.lstat()
    except OSError as exc:
        raise Refused(f"invalid survivors file {source}: {exc}") from exc
    if (source.resolve() != source or not stat.S_ISREG(initial.st_mode)
            or initial.st_nlink != 1):
        raise Refused(f"survivors source is linked or not a regular file: {source}")
    return source, initial


def stage_survivors(source, stage):
    """Copy an explicitly supplied Step 1 result and validate the staged bytes."""
    import numpy as np

    from utils.run_finalizer import _load_prior_arrays, _validate_prior_numeric_domains

    source, initial = inspect_survivors_source(source)
    dest = Path(stage) / SURVIVORS
    try:
        fd = os.open(source, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as original:
            if os.fstat(original.fileno()) != initial:
                raise Refused(f"survivors source changed: {source}")
            digest = hashlib.sha256()
            for chunk in iter(lambda: original.read(1 << 20), b""):
                digest.update(chunk)
            original.seek(0)
            with dest.open("xb") as copied:
                os.fchmod(copied.fileno(), 0o600)
                shutil.copyfileobj(original, copied)
                copied.flush()
                os.fsync(copied.fileno())
            # Reading may change atime. Compare identity and write metadata.
            for current in (os.fstat(original.fileno()), source.lstat()):
                fields = ("st_dev", "st_ino", "st_mode", "st_nlink",
                          "st_size", "st_mtime_ns", "st_ctime_ns")
                if any(getattr(current, key) != getattr(initial, key) for key in fields):
                    raise Refused(f"survivors source changed: {source}")
        sha = digest.hexdigest()
        if dest.stat().st_size != initial.st_size or sha256_file(dest) != sha:
            raise Refused(f"survivors copy changed bytes: {source}")
        arrays = _load_prior_arrays(Path(stage))
        _validate_prior_numeric_domains(arrays, str(source))
        seeds = arrays["seeds"]
        if np.unique(seeds).size != seeds.size:
            raise Refused(f"survivors seeds must be unique: {source}")
    except Refused:
        raise
    except Exception as exc:
        raise Refused(f"invalid survivors file {source}: {exc}") from exc
    return {"source": str(source), "sha256": sha, "size_bytes": initial.st_size}



def remove_owned_file(path, identity, digest):
    try:
        current = os.lstat(path)
        if (stat.S_ISREG(current.st_mode) and os.path.samestat(current, identity)
                and sha256_file(path) == digest
                and os.path.samestat(os.lstat(path), identity)):
            os.unlink(path)
            return
    except FileNotFoundError:
        return
    print(f"Import rollback left a changed file: {path}", file=sys.stderr)


def cmd_import_checkpoint(a, *, practice_setup=False, practice_marker=None):
    ws = os.path.abspath(a.workspace)
    marker = practice_marker
    if not practice_setup:
        marker = load_marker(ws)
        if "practice" in marker:
            raise Refused("practice checkpoints are registered during setup only")
    survivors = getattr(a, "survivors", None)
    survivors_out = os.path.join(ws, SURVIVORS)
    if survivors is not None:
        if marker is None:
            raise Refused("survivors import requires the workspace marker")
        if os.path.lexists(survivors_out) or "survivors" in marker:
            raise Refused(f"survivors already present: {survivors_out}")
    out = os.path.join(ws, CHECKPOINT)
    if os.path.exists(out):
        raise Refused(f"CHECKPOINT_EXISTS: {out}; an import never overwrites")
    for p in (a.scored, a.sidecar, a.model):
        if not os.path.isfile(p):
            raise Refused(f"missing input file {p}")
    with open(a.sidecar) as f:
        sc = json.load(f)
    ti = (sc.get("data_context") or {}).get("training_input")
    if not isinstance(ti, dict) or ti.get("schema") != TRAINING_INPUT_SCHEMA:
        raise Refused("SIDECAR_NO_TRAINING_INPUT: data_context.training_input missing or wrong schema "
                      "(Step 5 --record-training-input off?)")
    scored_sha, rows = sha256_file(a.scored), _count_rows(a.scored)
    if ti.get("file_sha256") != scored_sha:
        raise Refused(f"SIDECAR_SCORED_MISMATCH: sidecar names sha256 {ti.get('file_sha256')}, "
                      f"scored file is {scored_sha}")
    if ti.get("rows") != rows:
        raise Refused(f"SIDECAR_ROWS_MISMATCH: sidecar names {ti.get('rows')} rows, scored file has {rows}")
    ck = sc.get("checkpoint_path")
    if not ck or os.path.basename(str(ck)) != os.path.basename(a.model):
        raise Refused(f"SIDECAR_MODEL_MISMATCH: sidecar checkpoint_path {ck!r} does not name {a.model}")
    if os.path.isfile(str(ck)) and sha256_file(str(ck)) != sha256_file(a.model):
        raise Refused("SIDECAR_MODEL_MISMATCH: the sidecar's checkpoint file differs from --model")
    model_sha = sha256_file(a.model)
    final = os.path.join(ws, IMPORT_DIR)
    if os.path.exists(final):
        raise Refused(f"{final} exists; an import never overwrites")
    os.makedirs(os.path.join(ws, "loop_runs"), exist_ok=True)
    stage = tempfile.mkdtemp(prefix=".import_", dir=os.path.join(ws, "loop_runs"))
    survivors_stage = None
    installed_survivors = False
    installed_import = False
    checkpoint_file = None

    def remember_checkpoint(path):
        nonlocal checkpoint_file
        checkpoint_file = (os.lstat(path), sha256_file(path))
    try:
        if survivors is not None:
            survivors_stage = tempfile.mkdtemp(prefix=".survivors_", dir=stage)
            survivors_record = stage_survivors(survivors, survivors_stage)
        names = {}
        for role, p in (("scored", a.scored), ("model", a.model)):
            dst = os.path.join(stage, os.path.basename(p))
            shutil.copy2(p, dst)
            names[role] = os.path.basename(p)
        sc_copy = dict(sc)
        sc_copy["checkpoint_path"] = os.path.join(final, names["model"])
        sc_name = os.path.basename(a.sidecar)
        with open(os.path.join(stage, sc_name), "w") as f:
            json.dump(sc_copy, f, indent=2)
        if sha256_file(os.path.join(stage, names["scored"])) != scored_sha or \
                sha256_file(os.path.join(stage, names["model"])) != model_sha:
            raise Refused("copy changed bytes")
        if survivors_stage is not None:
            try:
                staged_file = os.path.join(survivors_stage, SURVIVORS)
                survivors_identity = os.lstat(staged_file)
                os.link(staged_file, survivors_out)
            except FileExistsError as exc:
                raise Refused(f"survivors already present: {survivors_out}") from exc
            installed_survivors = True
            shutil.rmtree(survivors_stage)
            _fsync_dir(ws)
        os.rename(stage, final)
        installed_import = True
        _fsync_dir(os.path.dirname(final))
        rec = {"schema": CHECKPOINT_SCHEMA, "origin": "imported", "cycle_id": None,
               "scored": {"path": os.path.join(final, names["scored"]), "sha256": scored_sha, "rows": rows},
               "model": {"path": os.path.join(final, names["model"]), "sha256": model_sha},
               "sidecar": {"path": os.path.join(final, sc_name),
                           "sha256": sha256_file(os.path.join(final, sc_name))},
               "models_dir": final,
               "source": {"scored": os.path.abspath(a.scored), "sidecar": os.path.abspath(a.sidecar),
                          "sidecar_sha256": sha256_file(a.sidecar), "model": os.path.abspath(a.model)},
               "training_input": ti, "created_utc": _now()}
        if installed_survivors:
            if not practice_setup:
                rec["source"]["survivors"] = survivors_record["source"]
            write_json_atomic(out, rec, before_replace=remember_checkpoint)
            updated = dict(marker, survivors={
                "name": SURVIVORS,
                "size_bytes": survivors_record["size_bytes"],
                "sha256": survivors_record["sha256"],
            })
            if practice_setup:
                marker.update(updated)
            else:
                write_json_atomic(os.path.join(ws, MARKER), updated)
        else:
            write_json_atomic(out, rec)
    except BaseException:
        if installed_survivors:
            remove_owned_file(survivors_out, survivors_identity, survivors_record["sha256"])
            if checkpoint_file is not None:
                remove_owned_file(out, *checkpoint_file)
            _fsync_dir(ws)
        if os.path.exists(stage):
            shutil.rmtree(stage)
        if installed_import and not os.path.exists(out):
            shutil.rmtree(final)
        raise
    print(json.dumps({"imported": out, "scored_sha256": scored_sha, "rows": rows, "model_sha256": model_sha}))
    return 0


# -------------------------------------------------------------------------------- publish ----
# [ITEM6 fix s27a] Beta X-ITEM6 R1 Finding 2 (LIVE). Three orders are kept apart:
#   * release order: the order the draws became available (date, then midday before evening);
#     --upto N takes the first N draws of the history in THIS order, whatever the file's order;
#   * file order: the version file is written in the canonical order of
#     docs/DAILY3_CONSUMER_CONTRACT_v1.md §9 MUST 7 (raw (date, session): evening before midday);
#   * manifest bounds: first_draw / last_draw are the chronological first and latest keys
#     (docs/DATASET_PUBLICATION_SCHEMA_v1.md §3; pool_contract.latest_draw_key), never the first
#     or last stored row. The loop's pin() compares last_draw with the previous cycle's target
#     (agents/watcher_loop.py pin, version_gap).
# Before the pointer moves, the draws new in this version get their outcome-known (K1) lines in
# the stream's known log through the K3 intake boundary (pool_contract.outcome_known_intake ->
# append_outcome_known), so the sealed grader can prove "known before released" (plan v4 L15).
REPLAY_KNOWN_SOURCE = "practice:loop_replay"      # matches pool_contract.INTAKE_SOURCE_RE
SESSIONS = ("midday", "evening")


def _release_key(key):
    """(date, session) in release order: midday before evening on the same date."""
    return (key[0], SESSIONS.index(key[1]))


def _workspace_pool_contract(ws, *, bootstrap=False):
    """The workspace's own pool_contract (the one its loop and grader import)."""
    if not os.path.isfile(os.path.join(ws, "pool_contract.py")):
        raise Refused(f"{ws}/pool_contract.py is missing; the workspace cannot write K1 lines")
    if not bootstrap and ws not in sys.path:
        sys.path.insert(0, ws)
    import pool_contract as PC
    if bootstrap:
        if sha256_file(PC.__file__) != sha256_file(os.path.join(ws, "pool_contract.py")):
            raise Refused("practice bootstrap pool_contract differs from the workspace")
    elif os.path.realpath(os.path.dirname(PC.__file__)) != os.path.realpath(ws):
        raise Refused(f"pool_contract imported from {PC.__file__}, not from the workspace {ws}")
    return PC


def _read_history(path, PC):
    """Every row of a JSON history (list of {date, session, draw}), checked: valid key, the two
    sessions only, draw an int in [0, 999], every key once. Returns {key: draw}."""
    with open(path) as f:
        rows = json.load(f)
    if not isinstance(rows, list) or not rows:
        raise Refused("history must be a non-empty JSON list")
    out = {}
    for r in rows:
        if not (isinstance(r, dict) and {"date", "session", "draw"} <= set(r)):
            raise Refused("every history row needs date, session, draw")
        k = (r["date"], r["session"])
        if r["session"] not in SESSIONS or not PC.valid_target(*k):
            raise Refused("a history row has an invalid (date, session) key")
        d = r["draw"]
        if isinstance(d, bool) or not isinstance(d, int) or not (0 <= d <= 999):
            raise Refused(f"the draw of {k} is not an int in [0, 999]")
        if k in out:
            raise Refused(f"{k} appears twice in the history")
        out[k] = d
    return out


def _utc(PC, s, what):
    t = PC.parse_utc(s) if isinstance(s, str) else None
    if t is None:
        raise Refused(f"{what} {s!r} is not a UTC time stamp")
    return t


def cmd_publish(a, *, practice_marker=None):
    ws = os.path.abspath(a.workspace)
    m = load_marker(ws) if practice_marker is None else practice_marker
    if "practice" in m and practice_marker is None:
        raise Refused("practice publications advance through K3 only")
    PC = _workspace_pool_contract(ws, bootstrap=practice_marker is not None)
    pub = os.path.join(ws, PUB_DIR)
    st = m.get("stream") or {}
    if practice_marker is not None:
        pub = os.path.dirname(st["watch_pointer"])
        if os.path.lexists(st["watch_pointer"]):
            raise Refused("practice bootstrap requires a fresh current pointer")
    known_log = os.path.join(st.get("ledger_dir") or os.path.join(ws, LEDGER_DIR), "outcome_known.jsonl")
    if not _inside(known_log, ws):
        raise Refused(f"the stream's known log {known_log} is not inside the workspace")
    hist = _read_history(a.history, PC)
    if not (0 < a.upto <= len(hist)):
        raise Refused("0 < --upto <= the history's length")
    hist_sha = sha256_file(a.history)
    # release order selects the prefix
    keys = sorted(hist, key=_release_key)[:a.upto]
    ptr_path = os.path.join(pub, POINTER)
    lineage = a.lineage_id or m.get("lineage_id") or "loop-replay"
    predecessor, old_keys, cur = None, set(), None
    if os.path.isfile(ptr_path):
        with open(ptr_path) as f:
            cur = json.load(f)
        if cur.get("dataset_lineage_id") != lineage:
            raise Refused("lineage differs from the current pointer; a correction is a new workspace")
        if a.upto <= int(cur.get("record_count", 0)):
            raise Refused("--upto must be beyond the current version's record count")
        if a.published_utc is not None and \
                _utc(PC, a.published_utc, "--published-utc") <= _utc(PC, cur.get("published_utc"),
                                                                      "current published_utc"):
            raise Refused("--published-utc must be after the current version's")
        cpath = os.path.join(pub, cur.get("filename") or "")
        if not os.path.isfile(cpath) or sha256_file(cpath) != cur.get("sha256"):
            raise Refused("the current version file is missing or does not match its sha256")
        old = {(r["date"], r["session"]): r["draw"] for r in PC.load_rows(cpath)}
        sel = set(keys)
        if any(k not in sel or hist[k] != v for k, v in old.items()):
            raise Refused("NOT_A_SUCCESSOR: the selected prefix does not hold every draw of the current "
                          "version unchanged (a correction is a new workspace)")
        old_last = max(old, key=_release_key)
        if any(_release_key(k) <= _release_key(old_last) for k in keys if k not in old):
            raise Refused("NOT_A_SUCCESSOR: a new draw is not after the current version's latest draw")
        predecessor, old_keys = cur.get("sha256"), set(old)
    new_keys = [k for k in keys if k not in old_keys]
    if a.published_utc is not None and _utc(PC, a.published_utc, "--published-utc") <= \
            _utc(PC, _now(), "now"):
        # the K1 known time is taken now; a publication at or before it breaks K5's order
        raise Refused("--published-utc must be later than now (the outcome-known time of its draws)")
    # K1 through the K3 intake boundary: the known lines are durable before any version byte
    known = None
    if a.no_outcome_known:
        print("WARNING: --no-outcome-known: no K1 lines; the sealed grader returns "
              "ERROR_SEAL_UNPROVEN for these draws (negative control only)", file=sys.stderr)
    else:
        def read_keys():
            if sha256_file(a.history) != hist_sha:
                raise Refused("the history file changed during the publication")
            return list(new_keys), None
        known, _ = PC.outcome_known_intake(known_log, read_keys, source=REPLAY_KNOWN_SOURCE)
    pu = a.published_utc or _now()
    if known is not None and _utc(PC, pu, "published_utc") < _utc(PC, known["known_utc"], "known_utc"):
        raise Refused("published_utc is before the K1 known time of its draws")
    if cur is not None and _utc(PC, pu, "published_utc") <= _utc(PC, cur.get("published_utc"),
                                                                "current published_utc"):
        raise Refused("published_utc must be after the current version's")
    # canonical file order (consumer contract §9 MUST 7)
    rows = [{"date": k[0], "session": k[1], "draw": hist[k]} for k in sorted(keys)]
    body = json.dumps(rows).encode()
    s = hashlib.sha256(body).hexdigest()
    stamp = pu.replace("-", "").replace(":", "").replace(".", "")[:21]
    vid = f"daily3-{stamp}Z-{s[:12]}"
    os.makedirs(pub, exist_ok=True)
    vpath = os.path.join(pub, vid + ".json")
    if os.path.exists(vpath):
        raise Refused(f"version file {vpath} exists")
    with open(vpath, "wb") as f:
        f.write(body)
        f.flush()
        os.fsync(f.fileno())
    _fsync_dir(pub)
    first, last = keys[0], PC.latest_draw_key(rows)
    ptr = {"manifest_schema_version": 1, "version_id": vid, "filename": vid + ".json", "sha256": s,
           "size_bytes": len(body), "record_count": len(rows), "published_utc": pu,
           "dataset_lineage_id": lineage, "predecessor_sha256": predecessor,
           "first_draw": {"date": first[0], "session": first[1]},
           "last_draw": {"date": last[0], "session": last[1]},
           "notes": "loop replay workspace publication (scripts/make_loop_workspace.py publish)"}
    write_json_atomic(ptr_path, ptr)
    print(json.dumps({"published": vid, "record_count": len(rows), "predecessor_sha256": predecessor,
                      "new_draws": len(new_keys),
                      "outcome_known": None if known is None else
                      {"known_utc": known["known_utc"], "keys_written": len(known["keys_written"]),
                       "run_id": known["run_id"]}}))
    return 0


def cmd_check_offline(a):
    ws = os.path.abspath(a.workspace)
    m = load_marker(ws)
    chk = resolve_in_clone(ws, m.get("execution_set_nodes"))
    print(json.dumps(chk))
    return 0 if chk["offline"] else 2


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("create")
    c.add_argument("--source", required=True)
    c.add_argument("--workspace", required=True)
    c.add_argument("--rev", default=None)
    c.add_argument("--execution-set-nodes", default="localhost")
    c.add_argument("--stream-id", default=None,
                   help="[ITEM6 sync] declared stream id (default replay-<workspace dir name>)")
    c.add_argument("--manifest-fragments", default=None)
    c.add_argument("--real", action="store_true",
                   help="[M1 item 16] a workspace on the real stream of configs/real_stream.json; "
                        "supplies the stream's folder with the clone's watcher_policies.json (the draw-time switch) and draw times")
    c.add_argument("--shared", action="store_true",
                   help="borrow the source's git objects (git clone --shared); for test workspaces. "
                        "Default: an independent copy (--no-hardlinks)")
    c.add_argument("--overlay-uncommitted", action="store_true",
                   help="copy the source's modified and untracked (not ignored) files over the clone")
    i = sub.add_parser("import-checkpoint")
    i.add_argument("--workspace", required=True)
    i.add_argument("--scored", required=True)
    i.add_argument("--sidecar", required=True)
    i.add_argument("--model", required=True)
    i.add_argument("--survivors", help="finished Step 1 survivors NPZ")
    p = sub.add_parser("publish")
    p.add_argument("--workspace", required=True)
    p.add_argument("--history", required=True)
    p.add_argument("--upto", type=int, required=True)
    p.add_argument("--published-utc", default=None,
                   help="default: now, after the K1 known lines are durable; if given, it must be "
                        "later than now")
    p.add_argument("--lineage-id", default=None)
    p.add_argument("--no-outcome-known", action="store_true",
                   help="NEGATIVE CONTROL ONLY: publish without K1 known lines (the sealed grader "
                        "then returns ERROR_SEAL_UNPROVEN for the new draws)")
    o = sub.add_parser("check-offline")
    o.add_argument("--workspace", required=True)
    # the plan's spelling (§3.9): `make_loop_workspace.py --import-checkpoint --scored ...`
    args_in = list(sys.argv[1:] if argv is None else argv)
    if args_in and args_in[0] == "--import-checkpoint":
        args_in[0] = "import-checkpoint"
    a = ap.parse_args(args_in)
    if getattr(a, "survivors", None) is not None and not __package__:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    try:
        return {"create": cmd_create, "import-checkpoint": cmd_import_checkpoint,
                "publish": cmd_publish, "check-offline": cmd_check_offline}[a.cmd](a)
    except Refused as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
