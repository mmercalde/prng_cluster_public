#!/usr/bin/env python3
"""[ITEM7 Lane 1, U3] The gate's apply path: one commit point, reconciliation, rollback, the loop hook.

Contract: docs/drafts/item7_v1/BUILD_BRIEF_ITEM7_LANE1_20261201.md sections 2.4 (this module's frozen
names), 3.3, 4.1 (entitlement_due_rule), 4.2 (Q6). Plan v3 sections B.9 (G34 stale check), B.10
(states of one change), B.11 (rollback), Q4/d2 (entitlement).

States of one change d (journal types, agents/walk_forward_gate_io.py JOURNAL_TYPES):

    INTENT -> STAGING_CLAIM -> STAGED -> COMMITTED -> CONFIRMED
         \\-> ABORTED (before COMMITTED)   \\-> FAILED (readback; STOP is set, owner rolls back)
    PASS_STALE (G34: the PASS no longer matches what it would change; nothing applied)

COMMITTED is the single commit point. After it, the checkpoint copy, the loop's pointer
(<ws>/loop_runs/training_checkpoint.json) and then active.json are switched, in that order; a crash
in between is finished forward by reconcile() from the COMMITTED line alone. Before it, a crash is
aborted: staging deleted, live files restored from the kept checkpoint copy.

Who writes INTENT: the loop's gate hook, at a cycle start, inside the loop's WorkspaceClaim. The
loop is the only place that knows the N1 state and runs Steps 3 -> 5 (plan v3 B.10 "Who runs
Steps 3 -> 5"). The gate service and the CLI never progress a change; they only reconcile.

Nothing here reads a draw value, starts a child process, or touches the GPU.
"""
import json
import os
import shutil
from pathlib import Path

try:
    from agents import walk_forward_gate_io as GIO
except ImportError:                                   # loaded by path in a harness
    import walk_forward_gate_io as GIO                # type: ignore

GateError = GIO.GateError

# errors (brief 2.4): each is a GateError with a fixed code


class ApplyOff(GateError):
    code = "APPLY_OFF"


class N1Off(GateError):
    code = "N1_OFF"


class PassStale(GateError):
    code = "PASS_STALE"


class NotPass(GateError):
    code = "NOT_PASS"


class CheckpointMissing(GateError):
    code = "CHECKPOINT_MISSING"


class RebuildFailed(GateError):
    code = "REBUILD_FAILED"


class ReadbackMismatch(GateError):
    code = "READBACK_MISMATCH"


class N1LockTimeout(GateError):
    code = "N1_LOCK_TIMEOUT"


class CalibrationMissing(GateError):
    code = "CALIBRATION_MISSING"


# ------------------------------------------------------------------ registered settings ----
# Brief 4.1 / plan v2 B.13. The gate config is loaded and validated by U2
# (agents/walk_forward_gate.load_gate_config); these are the defaults U3 uses when a key it reads is
# absent, and the values it admits. An unknown value refuses (CONFIG_VALUE).
SETTINGS = {
    "apply": ("off", ("off", "on")),
    "allowlist": (["step2_apply", "step2_config"], None),
    "promotion_requires_calibration": (True, (True, False)),
    # [s105a owner 3q-1, OWNER_RULING_item7_3q_20261205.txt] the committed pass test is
    # block_signflip (configs/walk_forward_gate.json); per_draw_exact stays an allowed value
    "pass_test": ("block_signflip", ("per_draw_exact", "block_signflip", "test_supermartingale")),
    "entitlement_due_rule": ("counter", ("counter", "all_triggers")),
    "retrain_cadence_draws": (None, None),
}
# [s99f4 X3-5] the journal lock wait is the config's "lock_timeout_s" (the key U2's loader knows and
# configs/walk_forward_gate.json sets); no built-in value. The old U3 name is refused, never ignored.
LOCK_TIMEOUT_KEY = "lock_timeout_s"
_LOCK_TIMEOUT_KEY_RETIRED = "journal_lock_timeout_s"
# D9: "effective incumbent is Step 2 off" (plan v3 section D row 9). Overridable by the config key
# "incumbent_defaults" (U2 registers it, configs/walk_forward_gate.json; absent = this default).
# [s99f3] U3 first read "incumbent_settings", a key no config names: U2 declared tries against
# incumbent_defaults while U3 compared against this default, so the two agreed only while the
# defaults were untouched. The old name is refused (CONFIG_VALUE), never silently ignored.
GENESIS_SETTINGS = {"step2_apply": "off", "step2_config": None}
INCUMBENT_KEY = "incumbent_defaults"
_INCUMBENT_KEY_RETIRED = "incumbent_settings"

# Declaration fields U3 reads (U2 writes tfm.gate.declaration.v1). One place, so the lead can map
# U2's names at the merge. A missing field refuses DECLARATION_FIELD_MISSING (nothing applied).
DECL = {
    "incumbent_settings_sha256": ("incumbent", "settings_sha256"),
    "challenger_settings": ("challenger", "settings"),
    "allowlist": ("allowlist",),
    "consumer_workspace": ("consumer", "workspace"),
    "consumer_loop_identity": ("consumer", "loop_identity"),
    "consumer_survivor_npz_sha256": ("consumer", "survivor_npz_sha256"),
    "pass_test": ("pass_test",),
    "geometry": ("geometry",),
}

N_DRAWS_TRIGGER = "n_draws_accumulated"   # chapter_13_triggers.py:118 TriggerType.N_DRAWS.value

STEP3_OUTPUTS = ("survivors_with_scores.json", "survivors_with_scores.step2_binding.json",
                 "scoring_statistics.json")
STEP2_CONFIG_NAME = "optimal_scorer_config.json"          # utils/step2_config.py:109-112 pin rule
STEP2_PIN_NAME = "optimal_scorer_config.pin.json"
MODEL_FILES = ("best_model.cbm", "best_model.pt", "best_model.pth", "best_model.txt",
               "best_model.json")                          # agents/watcher_loop.py MODEL_FILES
SIDECAR_NAME = "best_model.meta.json"
GEN_DIR = "gate_generations"                               # <ws>/loop_runs/gate_generations/<id>/


def setting(cfg, key):
    default, allowed = SETTINGS[key]
    v = (cfg or {}).get(key, default)
    if allowed is not None and not any(v is a or (type(v) is type(a) and v == a) for a in allowed):
        raise GateError("CONFIG_VALUE", f"{key}={v!r}; allowed {list(allowed)}")
    if key == "retrain_cadence_draws" and v is not None and \
            (isinstance(v, bool) or not isinstance(v, int) or v < 1):
        raise GateError("CONFIG_VALUE", f"retrain_cadence_draws={v!r}; null or an int >= 1")
    if key == "allowlist" and (not isinstance(v, list) or not all(isinstance(x, str) for x in v)):
        raise GateError("CONFIG_VALUE", f"allowlist={v!r}")
    return v


def incumbent_genesis(cfg):
    """The incumbent before any commit: config incumbent_defaults (U2's key, the same value U2's
    declare_try records as the incumbent), else GENESIS_SETTINGS (Step 2 off)."""
    if _INCUMBENT_KEY_RETIRED in (cfg or {}):
        raise GateError("CONFIG_VALUE", f"config key {_INCUMBENT_KEY_RETIRED!r} is not read; the "
                                        f"incumbent before any commit is {INCUMBENT_KEY!r}")
    s = (cfg or {}).get(INCUMBENT_KEY, GENESIS_SETTINGS)
    return validate_settings(s, setting(cfg, "allowlist"))


def validate_settings(s, allowlist):
    """B.9 item 1: every key allowlisted; step2_apply in off|on; step2_config null, a blob sha, or
    {"config_sha256": sha, "pin_sha256": sha|null}."""
    if not isinstance(s, dict):
        raise GateError("SETTINGS_INVALID", "settings must be an object")
    bad = sorted(set(s) - set(allowlist))
    if bad:
        raise GateError("ALLOWLIST_REFUSED", f"keys outside the allowlist: {bad}")
    if "step2_apply" in s and s["step2_apply"] not in ("off", "on"):
        raise GateError("SETTINGS_INVALID", f"step2_apply={s['step2_apply']!r}")
    if "step2_config" in s:
        c = s["step2_config"]
        if c is not None and not _is_sha(c) and not (
                isinstance(c, dict) and _is_sha(c.get("config_sha256"))
                and (c.get("pin_sha256") is None or _is_sha(c.get("pin_sha256")))
                and set(c) <= {"config_sha256", "pin_sha256"}):
            raise GateError("SETTINGS_INVALID", f"step2_config={c!r} is not a blob reference")
    if s.get("step2_apply") == "on" and not s.get("step2_config"):
        raise GateError("SETTINGS_INVALID", "step2_apply on needs a step2_config blob")
    return dict(s)


def _is_sha(x):
    return isinstance(x, str) and len(x) == 64 and all(c in "0123456789abcdef" for c in x)


def config_blob_sha(settings):
    c = (settings or {}).get("step2_config")
    if c is None:
        return None
    return c if isinstance(c, str) else c.get("config_sha256")


def pin_blob_sha(settings):
    c = (settings or {}).get("step2_config")
    return c.get("pin_sha256") if isinstance(c, dict) else None


def _dig(obj, path):
    cur = obj
    for k in path:
        if not isinstance(cur, dict) or k not in cur:
            raise GateError("DECLARATION_FIELD_MISSING", ".".join(path))
        cur = cur[k]
    return cur


# ------------------------------------------------------------------ journal views ----
TERMINAL = ("CONFIRMED", "FAILED", "ABORTED", "PASS_STALE", "ROLLED_BACK")
PRE_COMMIT = ("INTENT", "STAGING_CLAIM", "STAGED")
_RB = {"ROLLBACK_INTENT": "INTENT", "ROLLBACK_STAGING_CLAIM": "STAGING_CLAIM",
       "ROLLBACK_STAGED": "STAGED", "ROLLBACK_COMMITTED": "COMMITTED",
       "ROLLBACK_CONFIRMED": "CONFIRMED"}
_DECISION_TYPES = set(PRE_COMMIT) | {"COMMITTED", "CONFIRMED", "FAILED", "PASS_STALE", "ABORTED",
                                     "COOLDOWN_RESET"} | set(_RB)


def decisions(recs):
    """{decision_id: {"kind", "state", "records": {state: rec}, "rollback": bool, "first_seq"}} in
    journal order. COOLDOWN_RESET lines are kept apart ("cooldown_resets")."""
    out = {}
    for r in recs:
        t = r.get("type")
        if t not in _DECISION_TYPES or not r.get("decision_id"):
            continue
        d = out.setdefault(r["decision_id"], {"records": {}, "state": None, "rollback": False,
                                              "first_seq": r["seq"], "cooldown_resets": []})
        if t == "COOLDOWN_RESET":
            d["cooldown_resets"].append(r)
            continue
        st = _RB.get(t, t)
        if t in _RB:
            d["rollback"] = True
        d["records"][st] = r
        d["state"] = st
        if st == "INTENT":
            d["kind"] = r.get("kind")
    # a change undone by a rollback that reached its commit point is no longer waiting for anything.
    # [s99f P-4] "reached its commit point" = the rollback has a ROLLBACK_COMMITTED line, whatever
    # came after it: a rollback whose own readback FAILED still undid the change, and reconcile must
    # never re-install the rolled-back settings.
    for rid, d in out.items():
        tgt = (d["records"].get("INTENT") or {}).get("rolls_back") if d["rollback"] else None
        if tgt in out and "COMMITTED" in d["records"] and \
                out[tgt]["state"] == "COMMITTED":
            out[tgt]["state"] = "ROLLED_BACK"
            out[tgt]["rolled_back_by"] = rid
    return out


def open_decisions(recs):
    return {k: v for k, v in decisions(recs).items() if v["state"] not in TERMINAL}


def _consumed_try_refs(recs):
    out = set()
    for d in decisions(recs).values():
        it = d["records"].get("INTENT") or d["records"].get("PASS_STALE")
        if it and it.get("try_ref"):
            out.add(it["try_ref"].get("try_ended_seq"))
    return out


def pending_passes(recs):
    """TRY_ENDED lines with verdict PASS whose application is neither intended, stale nor done."""
    used = _consumed_try_refs(recs)
    # [s99f P-2] a case R PASS is applied through its ENTITLEMENT line (slice, try_index), never as
    # a settings change
    ent = {(r.get("slice"), r.get("try_index")) for r in recs if r.get("type") == "ENTITLEMENT"
           and r.get("slice") is not None}
    return [r for r in recs if r.get("type") == "TRY_ENDED" and r.get("verdict") == "PASS"
            and r.get("published") == "PASS" and r["seq"] not in used
            and (r.get("slice"), r.get("try_index")) not in ent]


# ------------------------------------------------------------------ active.json ----
def active_settings(paths, cfg):
    """(settings, settings_blob_sha256, active|None): the incumbent the gate compares against."""
    act = GIO.read_active(paths)
    if act is None:
        s = incumbent_genesis(cfg)
        return s, GIO.sha256_obj(s), None
    return act["settings"], act["settings_blob_sha256"], act


ACTIVE_REFUSALS = ("ACTIVE_MISSING", "ACTIVE_MISMATCH", "ACTIVE_UNBOUND", "ACTIVE_CORRUPT")


def _active_file_sha(paths):
    try:
        return GIO.sha256_file(paths.active) if os.path.lexists(paths.active) else None
    except OSError:
        return "unreadable"


def read_active_checked(paths, cfg):
    """[s99f P-3a/P-3b] GIO.read_active for a reader that is about to hand settings to Steps 3/5 (the
    loop hook). On an active.json that is absent while the journal holds a generation, or that does
    not hash to the last COMMITTED/ROLLBACK_COMMITTED active_sha256 (or exists with no commit line),
    one ACTIVE_REFUSED line is journaled (not repeated while the same file state persists) and the
    GateError is re-raised: the loop does not run. The caller must not hold the journal lock. The
    owner's repair is restore_active()."""
    try:
        return GIO.read_active(paths)
    except GateError as e:
        if e.code not in ACTIVE_REFUSALS:
            raise
        found = _active_file_sha(paths)
        with _jl(paths, cfg):
            recs = GIO.journal_read(paths)
            last = GIO.last_commit(recs)
            prior = [r for r in recs if r.get("type") in ("ACTIVE_REFUSED", "ACTIVE_RESTORED")]
            if not (prior and prior[-1]["type"] == "ACTIVE_REFUSED"
                    and prior[-1].get("code") == e.code
                    and prior[-1].get("active_found_sha256") == found
                    and prior[-1].get("last_commit_seq") == (last or {}).get("seq")):
                GIO.journal_append(paths, {"type": "ACTIVE_REFUSED", "code": e.code,
                                           "detail": str(e.detail)[:400],
                                           "active_found_sha256": found,
                                           "last_commit_seq": (last or {}).get("seq"),
                                           "decision_id": (last or {}).get("decision_id")})
        raise


def restore_active(paths, cfg, *, reason, who="owner"):
    """[s99f P-3a/P-3b] The owner's repair of active.json from the journal (never automatic): the
    file is rewritten from the last COMMITTED/ROLLBACK_COMMITTED line's own "active" object (or
    removed when the journal holds no commit: genesis). A file that is there and does not match is
    kept aside as active.json.refused.<sha12> (evidence), never deleted. One ACTIVE_RESTORED line.
    Returns the line, or {"state": "consistent"} when nothing needed repair."""
    if who != "owner":
        raise GateError("RESTORE_REFUSED", f"who={who!r}; only the owner restores active.json")
    if not str(reason or "").strip():
        raise GateError("RESTORE_REASON", "--restore-active needs --reason")
    GIO.ensure_root(paths)
    with _jl(paths, cfg):
        recs = GIO.journal_read(paths)
        last = GIO.last_commit(recs)
        try:
            GIO.read_active(paths)
            return {"state": "consistent"}
        except GateError as e:
            if e.code not in ACTIVE_REFUSALS:
                raise
        found = _active_file_sha(paths)
        aside = None
        if found is not None:
            aside = str(paths.active) + f".refused.{str(found)[:12]}"
            os.replace(paths.active, aside)
            GIO.fsync_dir(Path(paths.active).parent)
        sha = None
        if last is not None:
            sha = GIO.atomic_write_json(paths.active, last["active"])
            if sha != last["active_sha256"]:
                raise GateError("COMMIT_REDO_MISMATCH", f"active {sha} != {last['active_sha256']}")
        return GIO.journal_append(paths, {"type": "ACTIVE_RESTORED", "who": who,
                                          "reason": str(reason), "from_seq": (last or {}).get("seq"),
                                          "decision_id": (last or {}).get("decision_id"),
                                          "active_sha256": sha, "active_found_sha256": found,
                                          "set_aside": aside})


def build_active(generation, decision_id, settings, checkpoint_id, checkpoint_sha256,
                 entitlement=None):
    return {"schema": GIO.SCHEMA_ACTIVE, "generation": int(generation),
            "decision_id": decision_id, "settings_blob_sha256": GIO.sha256_obj(settings),
            "settings": settings, "checkpoint_id": checkpoint_id,
            "checkpoint_sha256": checkpoint_sha256, "entitlement": entitlement}


# ------------------------------------------------------------------ checkpoints ----
def _ck_files(ck):
    """[(role, path, sha256)] of a loop checkpoint (tfm.loop.training_checkpoint.v1)."""
    out = [("scored", ck["scored"]["path"], ck["scored"]["sha256"]),
           ("sidecar", ck["sidecar"]["path"], ck["sidecar"]["sha256"])]
    if ck.get("model"):
        out.append(("model", ck["model"]["path"], ck["model"]["sha256"]))
    return out


def checkpoint_identity(ck):
    """Path-free identity of a checkpoint: what it trains on and what it is. (Brief 2.5 says
    id = sha256 of the checkpoint JSON; the JSON carries absolute paths and a time, which change
    with every copy, so the id is the sha256 of this path-free core instead. Listed in the report.)"""
    return GIO.sha256_obj({"scored_sha256": ck["scored"]["sha256"], "rows": ck["scored"]["rows"],
                           "sidecar_sha256": ck["sidecar"]["sha256"],
                           "model_sha256": (ck.get("model") or {}).get("sha256"),
                           "model_name": os.path.basename((ck.get("model") or {}).get("path") or "")})


def keep_checkpoint(paths, ck, extra_files=()):
    """Write-once copy of a checkpoint under <root>/checkpoints/<id>/: files/<name> (mode 0444) and
    checkpoint.json (the source pointer object). Each source file is re-hashed first
    (CHECKPOINT_MISSING when absent or changed). An existing copy is verified, never replaced.
    Returns the checkpoint id."""
    cid = checkpoint_identity(ck)
    cdir = Path(paths.checkpoints) / cid
    if cdir.is_dir() and (cdir / "manifest.json").is_file():
        verify_kept(paths, cid)
        return cid
    tmp = Path(paths.checkpoints) / f".{cid}.tmp.{os.getpid()}"
    if tmp.exists():
        shutil.rmtree(tmp)
    (tmp / "files").mkdir(parents=True)
    files = {}
    for role, src, sha in list(_ck_files(ck)) + [(r, p, s) for r, p, s in extra_files]:
        if not src or not os.path.isfile(src) or GIO.sha256_file(src) != sha:
            shutil.rmtree(tmp, ignore_errors=True)
            raise CheckpointMissing(f"{role} {src} is missing or its sha256 changed")
        name = os.path.basename(src)
        dst = tmp / "files" / name
        shutil.copyfile(src, dst)
        os.chmod(dst, 0o444)
        files[role] = {"name": name, "sha256": sha}
    GIO.atomic_write_json(tmp / "checkpoint.json", ck)
    GIO.atomic_write_json(tmp / "manifest.json", {"schema": "tfm.gate.checkpoint_copy.v1",
                                                   "checkpoint_id": cid, "files": files,
                                                   "rows": ck["scored"]["rows"]})
    GIO.fsync_dir(tmp / "files")
    try:
        os.rename(tmp, cdir)
    except OSError:
        shutil.rmtree(tmp, ignore_errors=True)
        if not cdir.is_dir():
            raise
    GIO.fsync_dir(paths.checkpoints)
    verify_kept(paths, cid)
    return cid


def verify_kept(paths, cid):
    """The kept copy's manifest, every file re-hashed. CHECKPOINT_MISSING otherwise."""
    cdir = Path(paths.checkpoints) / str(cid)
    try:
        man = json.loads((cdir / "manifest.json").read_text())
        for role, f in man["files"].items():
            p = cdir / "files" / f["name"]
            if GIO.sha256_file(p) != f["sha256"]:
                raise CheckpointMissing(f"kept {cid} {role} changed")
        if man.get("checkpoint_id") != cid:
            raise CheckpointMissing(f"kept {cid} manifest names {man.get('checkpoint_id')}")
        return man
    except CheckpointMissing:
        raise
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise CheckpointMissing(f"kept {cid}: {type(e).__name__}: {e}")


def install_generation(paths, cid, ws_runs_dir, cycle_id=None):
    """Copy the kept checkpoint <cid> into <ws>/loop_runs/gate_generations/<cid>/ (once) and return
    the loop pointer object naming those files. The kept copy stays the rollback source."""
    man = verify_kept(paths, cid)
    src = Path(paths.checkpoints) / cid / "files"
    gdir = Path(ws_runs_dir) / GEN_DIR / cid
    if not gdir.is_dir():
        tmp = Path(ws_runs_dir) / GEN_DIR / f".{cid}.tmp.{os.getpid()}"
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True)
        for f in man["files"].values():
            shutil.copyfile(src / f["name"], tmp / f["name"])
        GIO.fsync_dir(tmp)
        try:
            os.rename(tmp, gdir)
        except OSError:
            shutil.rmtree(tmp, ignore_errors=True)
            if not gdir.is_dir():
                raise
        GIO.fsync_dir(gdir.parent)
    for role, f in man["files"].items():
        if GIO.sha256_file(gdir / f["name"]) != f["sha256"]:
            raise CheckpointMissing(f"installed generation {cid} {role} changed")
    old = json.loads((Path(paths.checkpoints) / cid / "checkpoint.json").read_text())
    files = man["files"]
    ck = {"schema": old.get("schema", "tfm.loop.training_checkpoint.v1"),
          "origin": f"gate:{cid}", "cycle_id": old.get("cycle_id"),
          "scored": {"path": str(gdir / files["scored"]["name"]),
                     "sha256": files["scored"]["sha256"], "rows": man["rows"]},
          "sidecar": {"path": str(gdir / files["sidecar"]["name"]),
                      "sha256": files["sidecar"]["sha256"]},
          "model": ({"path": str(gdir / files["model"]["name"]),
                     "sha256": files["model"]["sha256"]} if "model" in files else None),
          "time_utc": old.get("time_utc"), "gate_checkpoint_id": cid}
    return ck


def pointer_bytes(ck):
    """The exact bytes agents/watcher_loop.write_json_atomic writes for the loop pointer
    (indent 2, sorted keys, ASCII, trailing newline), so the sha is known before the write."""
    return (json.dumps(ck, indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode("ascii")


def _write_pointer(pointer_path, ck):
    data = pointer_bytes(ck)
    p = Path(pointer_path)
    tmp = p.with_name(f".{p.name}.tmp.{os.getpid()}")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)
    GIO.fsync_dir(p.parent)
    return GIO.sha256_bytes(data)


def materialize_settings(paths, settings, dest_dir):
    """Write the settings' Step 2 config (and pin) blobs to dest_dir under the names Step 3 and
    Step 5 expect (pin beside config, utils/step2_config.py:109-112). Returns the config path or
    None. Every byte comes from the blob store (re-hashed)."""
    cs = config_blob_sha(settings)
    if cs is None:
        return None
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    cfg_path = dest / STEP2_CONFIG_NAME
    data = GIO.read_blob(paths, cs)
    if not cfg_path.is_file() or GIO.sha256_file(cfg_path) != cs:
        cfg_path.write_bytes(data)
    ps = pin_blob_sha(settings)
    if ps is not None:
        pin = dest / STEP2_PIN_NAME
        pdata = GIO.read_blob(paths, ps)
        if not pin.is_file() or GIO.sha256_file(pin) != ps:
            pin.write_bytes(pdata)
    GIO.fsync_dir(dest)
    return str(cfg_path)


def step_params_for(paths, settings, dest_dir):
    """Per-step param overlay of the allowlisted settings. Step 3 takes the Step 2 config as its
    `config` param (agent_manifests/full_scoring.json default_params; run_step3_full_scoring.sh
    passes --config with --step2-apply on); Step 5 as `step2_config`
    (agent_manifests/reinforcement.json). Step 6 gets nothing (it reads the checkpoint)."""
    apply_ = settings.get("step2_apply", "off")
    cfgp = materialize_settings(paths, settings, dest_dir)
    s3 = {"step2_apply": apply_}
    s5 = {"step2_apply": apply_}
    if cfgp is not None:
        s3["config"] = cfgp
        s5["step2_config"] = cfgp
    return {3: s3, 5: s5, 6: {}}


# ------------------------------------------------------------------ owner liveness ----
def _proc_start(pid):
    try:
        with open(f"/proc/{int(pid)}/stat", "rb") as f:
            raw = f.read().decode("ascii", "replace")
        return raw.rsplit(")", 1)[1].split()[19]
    except (OSError, ValueError, IndexError):
        return None


def owner_alive(rec):
    pid, start = (rec or {}).get("pid"), (rec or {}).get("pid_start")
    if not pid or start is None:
        return False
    return _proc_start(pid) == start


def me():
    return {"pid": os.getpid(), "pid_start": _proc_start(os.getpid())}


# ------------------------------------------------------------------ reconcile ----
def _jl(paths, cfg):
    return GIO.journal_lock(paths, timeout_s=lock_timeout(cfg))


def lock_timeout(cfg):
    """[s99f4 X3-5] cfg["lock_timeout_s"], a positive number; absent or invalid: CONFIG_VALUE."""
    cfg = cfg or {}
    if _LOCK_TIMEOUT_KEY_RETIRED in cfg:
        raise GateError("CONFIG_VALUE", f"config key {_LOCK_TIMEOUT_KEY_RETIRED!r} is not read; the "
                                        f"journal lock wait is {LOCK_TIMEOUT_KEY!r}")
    v = cfg.get(LOCK_TIMEOUT_KEY)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not v > 0:
        raise GateError("CONFIG_VALUE", f"{LOCK_TIMEOUT_KEY}={v!r}; a positive number of seconds "
                                        "from the gate config is required")
    return float(v)


def _restore_live(paths, claim):
    """Pre-commit abort: the live checkpoint files named in the claim are restored from the kept
    copy wherever they no longer hash right (Step 3/5 write into the workspace root)."""
    restored = []
    live = (claim or {}).get("live_checkpoint")
    cid = (claim or {}).get("prev_checkpoint_id")
    if not live or not cid:
        return restored
    man = verify_kept(paths, cid)
    src = Path(paths.checkpoints) / cid / "files"
    for role, f in man["files"].items():
        dst = (live.get(role) or {}).get("path")
        if not dst:
            continue
        if not os.path.isfile(dst) or GIO.sha256_file(dst) != f["sha256"]:
            tmp = dst + f".gate_restore.{os.getpid()}"
            shutil.copyfile(src / f["name"], tmp)
            os.chmod(tmp, 0o644)
            os.replace(tmp, dst)
            GIO.fsync_dir(os.path.dirname(dst))
            restored.append(role)
    return restored


def _finish_commit(paths, com):
    """Redo the switches named by a COMMITTED line (idempotent): checkpoint install, loop pointer,
    active.json. Order: pointer before active.json (section 4.2 item 4)."""
    act = com["active"]
    ck = install_generation(paths, com["checkpoint_id"], com["ws_runs_dir"])
    pointer = os.path.join(com["ws_runs_dir"], "training_checkpoint.json")
    if not os.path.isfile(pointer) or GIO.sha256_file(pointer) != act["checkpoint_sha256"]:
        sha = _write_pointer(pointer, ck)
        if sha != act["checkpoint_sha256"]:
            raise GateError("COMMIT_REDO_MISMATCH", f"pointer {sha} != {act['checkpoint_sha256']}")
    cur = None
    try:
        cur = GIO.read_active_raw(paths)
    except GateError:
        cur = None
    if cur is None or GIO.sha256_obj(cur) != com["active_sha256"]:
        sha = GIO.atomic_write_json(paths.active, act)
        if sha != com["active_sha256"]:
            raise GateError("COMMIT_REDO_MISMATCH", f"active {sha} != {com['active_sha256']}")


def reconcile(paths, cfg):
    """Every start (CLI, service, loop hook). Reads the journal and finishes or aborts each open
    change:
      * a torn journal tail is cut (it was never durable);
      * COMMITTED: the switches are redone from the COMMITTED line (forward);
      * STAGING_CLAIM or STAGED whose owner process is gone: ABORTED, staging deleted, live files
        restored from the kept copy (backward). Owner alive: left alone (in progress);
      * INTENT alone (nothing started): left queued; the loop hook runs it at the next cycle start,
        with STOP rechecked at that dequeue.
    Returns {"torn", "aborted", "finished", "in_progress", "queued", "cooldown_due"}."""
    GIO.ensure_root(paths)
    out = {"torn": None, "aborted": [], "finished": [], "in_progress": [], "queued": [],
           "cooldown_due": []}
    with _jl(paths, cfg):
        out["torn"] = GIO.journal_repair_torn_tail(paths, who="reconcile")
        recs = GIO.journal_read(paths)
        for did, d in open_decisions(recs).items():
            st = d["state"]
            if st == "COMMITTED":
                _finish_commit(paths, d["records"]["COMMITTED"])
                out["finished"].append(did)
                if not d["rollback"] and not d["cooldown_resets"]:
                    out["cooldown_due"].append(did)
                continue
            if st == "INTENT":
                out["queued"].append(did)
                continue
            claim = d["records"].get("STAGING_CLAIM")
            if claim is None and st == "STAGED" and d["rollback"] and \
                    (d["records"].get("INTENT") or {}).get("kind") == "restore":
                # [s99f4 X3-1] rollback() writes ROLLBACK_INTENT, ROLLBACK_STAGED and
                # ROLLBACK_COMMITTED in one journal-lock section (no claim, no child); STAGED with no
                # commit seen under the lock is a crash inside it. Finished forward from the
                # STAGED line (the change it undoes leaves force); a kept copy that no longer
                # verifies aborts it instead, and the owner's next rollback rebuilds.
                try:
                    com = _rollback_commit(paths, recs, d["records"]["INTENT"],
                                           d["records"]["STAGED"])
                except CheckpointMissing as e:
                    GIO.journal_append(paths, {"type": "ABORTED", "decision_id": did,
                                               "reason": f"rollback_restore_unavailable:{e}",
                                               "stage": st, "restored": []})
                    out["aborted"].append(did)
                    continue
                _finish_commit(paths, com)
                out["finished"].append(did)
                continue
            if owner_alive(claim):
                out["in_progress"].append(did)
                continue
            restored = _restore_live(paths, claim)
            if (claim or {}).get("staging_dir"):
                shutil.rmtree(claim["staging_dir"], ignore_errors=True)
            GIO.journal_append(paths, {"type": "ABORTED", "decision_id": did,
                                       "reason": "owner_gone", "stage": st,
                                       "restored": restored})
            out["aborted"].append(did)
    return out


# ------------------------------------------------------------------ apply_pass (G34) ----
def _calibration(cfg, decl, calibration):
    if not setting(cfg, "promotion_requires_calibration"):
        return {"required": False}
    fn = calibration
    if fn is None:
        try:
            from agents import walk_forward_gate_stats as _st      # U2 module
            fn = getattr(_st, "calibration_status", None)
        except ImportError as e:
            raise CalibrationMissing(f"agents.walk_forward_gate_stats not importable ({e}); no "
                                     "INTENT without a calibration record")
        if fn is None:
            raise CalibrationMissing("agents.walk_forward_gate_stats.calibration_status is absent")
    res = fn(cfg, pass_test=_dig(decl, DECL["pass_test"]), geometry=_dig(decl, DECL["geometry"]))
    if not isinstance(res, dict) or res.get("passed") is not True or not res.get("record_sha256"):
        raise CalibrationMissing(f"no passing calibration record for the try's pass_test and "
                                 f"geometry: {res!r}")
    return {"required": True, "record_sha256": res["record_sha256"]}


def _try_files(paths, rec):
    base = Path(paths.tries) / str(rec.get("slice")) / str(rec.get("try_index"))
    return base / "declaration.json", base / "gate_result.json"


def _load_bound(path, sha, what):
    try:
        data = Path(path).read_bytes()
    except OSError:
        raise GateError("TRY_RECORD_MISSING", f"{what} {path}")
    if GIO.sha256_bytes(data) != sha:
        raise GateError("TRY_RECORD_CHANGED", f"{what} {path} does not hash to the journal's sha")
    return json.loads(data.decode("utf-8"))


def _check_ws(ws, need=("root", "runs_dir", "checkpoint_path", "stream_id")):
    """[s99f blind G28c] The hooks take the loop's Workspace (agents/watcher_loop.Workspace). A bare
    path is refused: pathlib.Path has a `.root` attribute ("/"), so it would silently read the
    cooldown counter and checkpoint pointer from the wrong folder."""
    if isinstance(ws, (str, bytes, os.PathLike)):
        raise GateError("WS_INVALID", f"a path ({ws!s}) is not the loop workspace object; pass "
                                      "agents.watcher_loop.Workspace")
    miss = [k for k in need if not isinstance(getattr(ws, k, None), str)]
    if miss:
        raise GateError("WS_INVALID", f"workspace object lacks {miss}")
    return ws


def loop_identity(ws):
    return GIO.sha256_obj({"workspace": ws.root, "stream_id": ws.stream_id})


def apply_pass(paths, cfg, try_ended, *, loop=None, calibration=None):
    """A PASS towards INTENT. Refusals raise and write nothing (APPLY_OFF, N1_OFF, NOT_PASS,
    STOP_PRESENT, CALIBRATION_MISSING). A G34 mismatch writes PASS_STALE and returns it. Otherwise
    INTENT is written (STOP rechecked under the journal lock) and returned.

    loop: {"n1_on", "workspace", "loop_identity", "survivor_npz_sha256", "pointer",
           "checkpoint" (the loaded loop checkpoint), "planned_argv_sha256"} from loop_cycle_hook.
    calibration: callable(cfg, pass_test=, geometry=) -> {"passed", "record_sha256"}; default U2's
    agents.walk_forward_gate_stats.calibration_status."""
    if not isinstance(try_ended, dict) or try_ended.get("type") != "TRY_ENDED" or \
            try_ended.get("verdict") != "PASS" or try_ended.get("published") != "PASS":
        raise NotPass(f"{(try_ended or {}).get('type')} verdict "
                      f"{(try_ended or {}).get('verdict')!r} published "
                      f"{(try_ended or {}).get('published')!r}")
    if setting(cfg, "apply") != "on":
        raise ApplyOff("apply is off; the PASS stays recorded and is not applied")
    if not loop or loop.get("n1_on") is not True:
        raise N1Off("the loop's N1 record (--applied-record on) is required to apply")
    s = GIO.stop_present(paths)
    if s:
        raise GIO.StopPresent(f"{s['source']} {s['path']}")
    allow = setting(cfg, "allowlist")
    recs = GIO.journal_read(paths)
    seq = try_ended["seq"]
    for d in decisions(recs).values():
        r = d["records"].get("INTENT") or d["records"].get("PASS_STALE")
        if r and (r.get("try_ref") or {}).get("try_ended_seq") == seq:
            return r                                   # idempotent: this PASS is already decided
    decl_rec = next((r for r in recs if r.get("type") == "TRY_DECLARED"
                     and r.get("slice") == try_ended.get("slice")
                     and r.get("try_index") == try_ended.get("try_index")), None)
    if decl_rec is None:
        raise GateError("TRY_RECORD_MISSING", f"no TRY_DECLARED for {try_ended.get('slice')} "
                                              f"try {try_ended.get('try_index')}")
    dpath, rpath = _try_files(paths, try_ended)
    decl = _load_bound(dpath, decl_rec["declaration_sha256"], "declaration")
    result = _load_bound(rpath, try_ended["gate_result_sha256"], "gate_result")
    if result.get("verdict") != "PASS":
        raise NotPass(f"gate_result verdict {result.get('verdict')!r}")
    calib = _calibration(cfg, decl, calibration)
    inc_settings, inc_sha, act = active_settings(paths, cfg)
    stale = []
    if _dig(decl, DECL["incumbent_settings_sha256"]) != inc_sha:
        stale.append("incumbent")
    if sorted(_dig(decl, DECL["allowlist"])) != sorted(allow):
        stale.append("allowlist")
    # [s99f P-10] a SLICE_EXPOSURE_READ of the try's slice before its TRY_ENDED: the slice's held-back
    # draws were read by a person, so its PASS is not applied (U2 refuses the try first; this is the
    # apply path's own check)
    if any(r.get("type") == "SLICE_EXPOSURE_READ" and r.get("slice") == try_ended.get("slice")
           and r.get("seq", 0) < seq for r in recs):
        stale.append("slice_exposure_read")
    target = None
    try:
        target = validate_settings(_dig(decl, DECL["challenger_settings"]), allow)
    except GateError as e:
        if e.code == "DECLARATION_FIELD_MISSING":
            raise
        stale.append(f"settings:{e.code}")
    for b in ([config_blob_sha(target), pin_blob_sha(target)] if target else []):
        if b is not None:
            try:
                GIO.read_blob(paths, b)
            except GateError as e:
                stale.append(f"blob:{e.code}")
    if _dig(decl, DECL["consumer_workspace"]) != loop.get("workspace"):
        stale.append("workspace")
    if _dig(decl, DECL["consumer_loop_identity"]) != loop.get("loop_identity"):
        stale.append("loop_identity")
    if _dig(decl, DECL["consumer_survivor_npz_sha256"]) != loop.get("survivor_npz_sha256"):
        stale.append("survivor_generation")
    if result.get("declaration_sha256") not in (None, decl_rec["declaration_sha256"]):
        stale.append("gate_result_declaration")
    if target is not None and GIO.sha256_obj(target) == inc_sha:
        stale.append("no_op")
    try_ref = {"slice": try_ended.get("slice"), "try_index": try_ended.get("try_index"),
               "try_ended_seq": seq, "declaration_sha256": decl_rec["declaration_sha256"],
               "gate_result_sha256": try_ended["gate_result_sha256"]}
    did = "d_" + GIO.sha256_obj({"try_ended_seq": seq, "prev": try_ended["prev_sha256"]})[:24]
    with _jl(paths, cfg):
        recs = GIO.journal_read(paths)
        if any(r.get("decision_id") == did for r in recs):
            return [r for r in recs if r.get("decision_id") == did][0]
        if stale:
            return GIO.journal_append(paths, {"type": "PASS_STALE", "decision_id": did,
                                              "slice": try_ended.get("slice"),
                                              "try_index": try_ended.get("try_index"),
                                              "reason": stale, "stage": "G34",
                                              "try_ref": try_ref})
        s = GIO.stop_present(paths)
        if s:
            raise GIO.StopPresent(f"{s['source']} {s['path']} (rechecked at INTENT)")
        if open_decisions(recs):
            raise GateError("DECISION_OPEN", f"{sorted(open_decisions(recs))}")
        return _write_intent(paths, did, "settings", inc_settings, target, act, loop, try_ref,
                             calib, slice_=try_ended.get("slice"),
                             try_index=try_ended.get("try_index"))


def _write_intent(paths, did, kind, prev_settings, target, act, loop, try_ref, calib, *,
                  slice_=None, try_index=None, rtype="INTENT", extra=None):
    """Caller holds the journal lock. Keeps the current live checkpoint (rollback source) first."""
    prev_blob = GIO.put_blob(paths, GIO.canonical_bytes(prev_settings))
    tgt_blob = GIO.put_blob(paths, GIO.canonical_bytes(target))
    ck = loop.get("checkpoint")
    if not isinstance(ck, dict):
        raise CheckpointMissing("the loop's current checkpoint was not given")
    prev_cid = keep_checkpoint(paths, ck)
    rec = {"type": rtype, "decision_id": did, "slice": slice_, "try_index": try_index,
           "kind": kind, "prev_settings_blob": prev_blob, "prev_checkpoint_id": prev_cid,
           "prev_generation": (act or {}).get("generation", 0),
           "target_settings_blob": tgt_blob,
           "child_argv_sha256": list(loop.get("planned_argv_sha256") or []),
           "try_ref": try_ref, "calibration": calib, "workspace": loop.get("workspace"),
           "loop_identity": loop.get("loop_identity"), **me()}
    if extra:
        rec.update(extra)
    return GIO.journal_append(paths, rec)


# ------------------------------------------------------------------ entitlement (G27/G28) ----
def record_entitlement(paths, cfg, **fields):
    """ENTITLEMENT line (written for U2, via this call): cadence_draws, trigger_policy, due_rule,
    checkpoint_lineage, state (standing|off). A standing entitlement with no cadence refuses
    CADENCE_UNSET (d2: the number comes back to the owner)."""
    st = fields.get("state")
    if st not in ("standing", "off"):
        raise GateError("ENTITLEMENT_INVALID", f"state={st!r}")
    cad = fields.get("cadence_draws", setting(cfg, "retrain_cadence_draws"))
    if st == "standing" and (cad is None or isinstance(cad, bool) or not isinstance(cad, int)
                             or cad < 1):
        raise GateError("CADENCE_UNSET", "retrain_cadence_draws is null; the owner sets it")
    rec = {"type": "ENTITLEMENT", "cadence_draws": cad,
           "trigger_policy": fields.get("trigger_policy"),
           "due_rule": fields.get("due_rule", setting(cfg, "entitlement_due_rule")),
           "checkpoint_lineage": fields.get("checkpoint_lineage"), "state": st}
    if rec["due_rule"] not in SETTINGS["entitlement_due_rule"][1]:
        raise GateError("ENTITLEMENT_INVALID", f"due_rule={rec['due_rule']!r}")
    for k in ("decision_id", "slice", "try_index", "block_lengths_tested",   # [s296a F1] lengths tested
              "warmup_block_length"):                                       # [s301a B1] the first lag
        if fields.get(k) is not None:
            rec[k] = fields[k]
    with _jl(paths, cfg):
        return GIO.journal_append(paths, rec)


def current_entitlement(recs):
    ent = [r for r in recs if r.get("type") == "ENTITLEMENT"]
    return ent[-1] if ent else None


def entitlement_due(ws, paths, cfg, ctx):
    """Per entitlement_due_rule; never reads the primary trigger type (Q5c,
    chapter_13_triggers.py:407-436 returns one primary, the rest only in metrics.all_triggers).
      counter      : <ws>/.chapter13_cooldown_state.json runs_since_retrain >= cadence
      all_triggers : "n_draws_accumulated" in the last Chapter 13 result's metrics.all_triggers,
                     or the counter rule (a no-grade draw writes no evaluation)."""
    _check_ws(ws, ("root",))
    recs = GIO.journal_read(paths)
    ent = current_entitlement(recs)
    if not ent or ent.get("state") != "standing":
        return False
    cad = ent.get("cadence_draws")
    if not isinstance(cad, int) or isinstance(cad, bool) or cad < 1:
        return False
    rule = ent.get("due_rule") or setting(cfg, "entitlement_due_rule")
    cool, _ = _read(os.path.join(ws.root, ".chapter13_cooldown_state.json"))
    n = (cool or {}).get("runs_since_retrain")
    counter_due = isinstance(n, int) and not isinstance(n, bool) and n >= cad
    if rule == "counter":
        return counter_due
    metrics = _c13_metrics((ctx or {}).get("last_c13_result"))
    return bool(N_DRAWS_TRIGGER in (metrics.get("all_triggers") or [])) or counter_due


def _c13_metrics(res):
    if not isinstance(res, dict):
        return {}
    for path in (("evaluation", "metrics"), ("trigger_evaluation", "metrics"), ("metrics",)):
        cur = res
        for k in path:
            cur = cur.get(k) if isinstance(cur, dict) else None
        if isinstance(cur, dict):
            return cur
    return {}


def _read(p):
    try:
        return json.loads(Path(p).read_text()), None
    except FileNotFoundError:
        return None, "missing"
    except (OSError, ValueError) as e:
        return None, f"malformed: {e}"


# ------------------------------------------------------------------ the loop hook ----
def survivor_npz_sha256(ws):
    p = os.path.join(ws.root, "bidirectional_survivors_binary.npz")
    return GIO.sha256_file(p) if os.path.isfile(p) else None


def _loop_info(ws, ctx):
    return {"n1_on": bool(ctx.get("n1_on")), "workspace": ws.root,
            "loop_identity": loop_identity(ws),
            "survivor_npz_sha256": survivor_npz_sha256(ws), "pointer": ws.checkpoint_path,
            "checkpoint": ctx.get("checkpoint"),
            "planned_argv_sha256": ctx.get("planned_argv_sha256") or []}


def loop_cycle_hook(ws, paths, cfg, ctx):
    """Called by the loop at the start of a cycle, inside its WorkspaceClaim (LoopRunner.pin), after
    load_checkpoint and before the cycle's params are hashed. ctx: {"cycle_id", "n1_on",
    "checkpoint", "last_c13_result", "cooldown_reset" (callable), "calibration" (tests only)}.
    Returns
        {"params_merge": {...}, "step_params": {3: {...}, 5: {...}, 6: {}}, "active_sha256",
         "decision_id", "rebuild": bool, "confirm": decision_id|None, "n1_source", "notes",
         "generation", "kind", "settings_blob_sha256"}.
    Refuses (raises GateError) when the loop must not run: the loop pointer is not the active
    generation after a reconcile (GENERATION_MISMATCH), gate settings are in force or a change is
    due and N1 is off (N1_OFF), or a change is staging in another live process
    (DECISION_IN_PROGRESS)."""
    _check_ws(ws)
    GIO.ensure_root(paths)
    notes = []
    try:
        rec = reconcile(paths, cfg)
    except GateError:
        raise
    except Exception as e:                                        # noqa: BLE001
        # [s99f4 X3-1] the loop's _gate_hook turns only a GateError into a clean refusal: any other
        # failure inside reconcile fails closed here, named, so the loop does not run
        raise GateError("RECONCILE_FAILED", f"{type(e).__name__}: {e}") from e
    if rec["in_progress"]:
        raise GateError("DECISION_IN_PROGRESS", f"{rec['in_progress']} owned by a live process")
    reset = ctx.get("cooldown_reset")
    for did in rec["cooldown_due"]:
        com = decisions(GIO.journal_read(paths))[did]["records"]["COMMITTED"]
        if reset is not None:
            cooldown_reset_once(paths, cfg, did, com.get("cycle_id"), reset)
            notes.append(f"cooldown_reset_recovered:{did}")
        else:
            notes.append(f"cooldown_due:{did}")
    act = read_active_checked(paths, cfg)          # [s99f P-3a/P-3b] journal-bound, else refuse
    if act is not None:
        if not os.path.isfile(ws.checkpoint_path) or \
                GIO.sha256_file(ws.checkpoint_path) != act["checkpoint_sha256"]:
            raise GateError("GENERATION_MISMATCH",
                            f"{ws.checkpoint_path} is not active.json's checkpoint "
                            f"{act['checkpoint_sha256'][:12]} (generation {act['generation']}); "
                            "the loop does not run (section 4.2 item 4)")
        if not ctx.get("n1_on"):
            raise N1Off("gate settings are in force (active.json generation "
                        f"{act['generation']}); the loop needs --applied-record on")
    recs = GIO.journal_read(paths)
    ds = decisions(recs)
    settings, _s_sha, _ = active_settings(paths, cfg)
    out = {"params_merge": {}, "step_params": {3: {}, 5: {}, 6: {}},
           "active_sha256": (GIO.sha256_obj(act) if act else None),
           "decision_id": (act or {}).get("decision_id"), "rebuild": False, "confirm": None,
           "n1_source": None, "notes": notes, "generation": (act or {}).get("generation", 0),
           "kind": None, "settings_blob_sha256": None,
           "active_decision_id": (act or {}).get("decision_id"), "uncounted": None}
    # [s99f P-7] the generation in force failed its readback after its commit (plan v3 B.10: the seal
    # is not counted, STOP is set, rollback is the owner's command; the loop keeps predicting, q6).
    # Every later cycle on that generation is marked uncounted until a rollback or a new commit.
    ad = ds.get((act or {}).get("decision_id"))
    if ad is not None and ad["state"] == "FAILED" and "COMMITTED" in ad["records"]:
        out["uncounted"] = f"readback_failed:{act['decision_id']}"
        notes.append(out["uncounted"])
    waiting = [k for k, d in ds.items() if d["state"] == "COMMITTED"]
    queued = [k for k, d in ds.items() if d["state"] == "INTENT"]
    intent = None
    rb_queued = [k for k in queued if ds[k]["rollback"]]
    if rb_queued:
        # the owner's rollback (kept checkpoint missing: rebuild) goes before a pending readback
        intent = ds[rb_queued[-1]]["records"]["INTENT"]
    elif waiting:
        # a committed change waiting for its readback: this cycle's seal decides CONFIRMED/FAILED
        out["confirm"] = waiting[-1]
    elif queued:
        intent = ds[queued[-1]]["records"]["INTENT"]
        if setting(cfg, "apply") != "on":
            # [s99f P-1] the switch is read at dequeue too: apply set off after the INTENT was
            # written aborts the queued change (journaled); nothing is staged or installed
            _abort_queued(paths, cfg, intent["decision_id"], "apply_off")
            notes.append(f"aborted_apply_off:{intent['decision_id']}")
            intent = None
    else:
        info = _loop_info(ws, ctx)
        for te in pending_passes(recs):
            try:
                r = apply_pass(paths, cfg, te, loop=info, calibration=ctx.get("calibration"))
            except GateError as e:
                notes.append(f"apply_refused:{e.code}")
                break
            if r.get("type") == "INTENT":
                intent = r
                break
            notes.append(f"{r.get('type')}:{r.get('decision_id')}")
        if intent is None and entitlement_due(ws, paths, cfg, ctx):
            try:
                intent = retrain_intent(paths, cfg, info, calibration=ctx.get("calibration"))
            except GateError as e:
                notes.append(f"retrain_refused:{e.code}")
    if intent is not None:
        if not ctx.get("n1_on"):
            raise N1Off(f"{intent['decision_id']} is queued; a gate-applied rebuild needs "
                        "--applied-record on")
        settings = json.loads(GIO.read_blob(paths, intent["target_settings_blob"]))
        out.update(rebuild=True, decision_id=intent["decision_id"], kind=intent.get("kind"))
    if out["decision_id"] or out["rebuild"]:
        # the settings' Step 2 bytes, materialised once per settings blob inside the workspace
        # (content-addressed; kept as evidence of what Steps 3 and 5 read)
        gdir = Path(ws.runs_dir) / GEN_DIR / "settings" / GIO.sha256_obj(settings)
        out["params_merge"] = {k: settings[k] for k in setting(cfg, "allowlist") if k in settings}
        out["step_params"] = step_params_for(paths, settings, gdir)
        out["n1_source"] = f"gate:{out['decision_id']}"
        out["settings_blob_sha256"] = GIO.sha256_obj(settings)
    return out


def _entitlement_calibration(paths, cfg, recs, ent, calibration):
    """[s99f P-2] promotion_requires_calibration covers a retrain too (brief 4.1: no INTENT from a
    PASS without a passing calibration record). The record checked is the one for the case R try
    that granted the entitlement (its slice and try_index on the ENTITLEMENT line)."""
    if not setting(cfg, "promotion_requires_calibration"):
        return {"required": False}
    if not ent or ent.get("slice") is None or ent.get("try_index") is None:
        raise CalibrationMissing("the retrain entitlement names no case R try (slice, try_index); "
                                 "its calibration cannot be checked")
    decl_rec = next((r for r in recs if r.get("type") == "TRY_DECLARED"
                     and r.get("slice") == ent["slice"]
                     and r.get("try_index") == ent["try_index"]), None)
    ended = next((r for r in recs if r.get("type") == "TRY_ENDED"
                  and r.get("slice") == ent["slice"]
                  and r.get("try_index") == ent["try_index"]), None)
    if decl_rec is None or ended is None:
        raise CalibrationMissing(f"no TRY_DECLARED/TRY_ENDED for {ent['slice']} try "
                                 f"{ent['try_index']}")
    if ended.get("verdict") != "PASS":
        raise CalibrationMissing(f"{ent['slice']} try {ent['try_index']} ended "
                                 f"{ended.get('verdict')!r}, not PASS")
    dpath, _rpath = _try_files(paths, ended)
    decl = _load_bound(dpath, decl_rec["declaration_sha256"], "declaration")
    return _calibration(cfg, decl, calibration)


def retrain_intent(paths, cfg, info, *, calibration=None):
    """A standing retrain entitlement that is due: an INTENT of kind retrain (settings unchanged,
    only the checkpoint is rebuilt). apply off, N1 off, STOP and (when promotion_requires_calibration)
    a missing calibration record block it (plan v3 B.10; brief 4.1)."""
    if setting(cfg, "apply") != "on":
        raise ApplyOff("apply is off; no retrain order")
    if info.get("n1_on") is not True:
        raise N1Off("retrain order needs the loop's N1 record")
    with _jl(paths, cfg):
        recs = GIO.journal_read(paths)
        s = GIO.stop_present(paths)
        if s:
            raise GIO.StopPresent(f"{s['source']} (rechecked at retrain INTENT)")
        if open_decisions(recs):
            raise GateError("DECISION_OPEN", f"{sorted(open_decisions(recs))}")
        ent = current_entitlement(recs)
        calib = _entitlement_calibration(paths, cfg, recs, ent, calibration)   # [s99f P-2]
        settings, _, act = active_settings(paths, cfg)
        did = "r_" + GIO.sha256_obj({"seq": len(recs), "ent": ent and ent["seq"]})[:24]
        return _write_intent(paths, did, "retrain", settings, settings, act, info,
                             {"entitlement_seq": ent and ent["seq"]}, calib)


def _abort_queued(paths, cfg, did, reason):
    """[s99f P-1/P-6] Abort a change that is queued (INTENT only, nothing staged): one ABORTED line.
    Returns the line, or None when the decision is no longer at INTENT."""
    with _jl(paths, cfg):
        recs = GIO.journal_read(paths)
        d = decisions(recs).get(did)
        if d is None or d["state"] != "INTENT":
            return None
        return GIO.journal_append(paths, {"type": "ABORTED", "decision_id": did,
                                          "reason": reason, "stage": "INTENT"})


def cancel_intent(paths, cfg, decision_id, *, reason, who="owner"):
    """[s99f P-6] The owner's command to cancel a queued change (INTENT only, nothing staged; a
    settings or retrain change, or a queued rollback rebuild): one ABORTED line, stage INTENT,
    reason "cancelled:<reason>". A change past INTENT refuses NOT_QUEUED (reconcile or rollback own
    it then)."""
    if who != "owner":
        raise GateError("CANCEL_REFUSED", f"who={who!r}; only the owner cancels a queued change")
    if not str(reason or "").strip():
        raise GateError("CANCEL_REASON", "--cancel-intent needs --reason")
    with _jl(paths, cfg):
        d = decisions(GIO.journal_read(paths)).get(decision_id)
        if d is None or d["state"] != "INTENT":
            raise GateError("NOT_QUEUED", f"{decision_id} is {d and d['state']}, not a queued INTENT")
        return GIO.journal_append(paths, {"type": "ABORTED", "decision_id": decision_id,
                                          "reason": f"cancelled:{reason}", "who": who,
                                          "stage": "INTENT"})


def _claim_staging(paths, cfg, gctx):
    did = gctx["decision_id"]
    sdir = Path(paths.staging) / did
    with _jl(paths, cfg):
        recs = GIO.journal_read(paths)
        d = decisions(recs).get(did)
        if d is None or d["state"] != "INTENT":
            raise GateError("DECISION_STATE", f"{did} is {d and d['state']}, not INTENT")
        s = GIO.stop_present(paths)
        if s:
            GIO.journal_append(paths, {"type": _t(d, "ABORTED"), "decision_id": did,
                                       "reason": f"stop:{s['source']}", "stage": "INTENT"})
            raise GIO.StopPresent(f"{s['source']} at dequeue of {did}")
        if not d.get("rollback") and setting(cfg, "apply") != "on":
            # [s99f P-1] apply is re-read at dequeue (the owner's rollback is not gated by it)
            GIO.journal_append(paths, {"type": "ABORTED", "decision_id": did,
                                       "reason": "apply_off", "stage": "INTENT"})
            raise ApplyOff(f"apply is off at dequeue of {did}; nothing staged")
        if not gctx.get("n1_path"):
            # [s99f P-1] N1 re-read at dequeue: a gate rebuild needs the loop's N1 record (the
            # N1 intent rows are then compared for Steps 3 and 5 by _check_dispatch)
            GIO.journal_append(paths, {"type": _t(d, "ABORTED"), "decision_id": did,
                                       "reason": "n1_off", "stage": "INTENT"})
            raise N1Off(f"no N1 record at dequeue of {did}; nothing staged")
        ck = gctx["checkpoint"]
        live = {role: {"path": p, "sha256": h} for role, p, h in _ck_files(ck)}
        sdir.mkdir(parents=True, exist_ok=True)
        GIO.journal_append(paths, {"type": _t(d, "STAGING_CLAIM"), "decision_id": did,
                                   **_rbf(d, "STAGING_CLAIM"),
                                   "staging_dir": str(sdir),
                                   "prev_checkpoint_id": d["records"]["INTENT"][
                                       "prev_checkpoint_id"],
                                   "live_checkpoint": live, "workspace": gctx["workspace"],
                                   "cycle_id": gctx["cycle_id"], **me()})
    GIO.assert_no_journal_lock("Step 3")
    return str(sdir)


def _t(d, st):
    return {"INTENT": "ROLLBACK_INTENT", "STAGING_CLAIM": "ROLLBACK_STAGING_CLAIM",
            "STAGED": "ROLLBACK_STAGED", "COMMITTED": "ROLLBACK_COMMITTED",
            "CONFIRMED": "ROLLBACK_CONFIRMED"}.get(st, st) if d.get("rollback") else st


def _rbf(d, st):
    """[s99f3 G24] brief :155: every ROLLBACK_INTENT ... ROLLBACK_CONFIRMED line carries
    `rolls_back` = the decision id it undoes (taken from the rollback's own ROLLBACK_INTENT)."""
    if not d.get("rollback") or not _t(d, st).startswith("ROLLBACK_"):
        return {}
    return {"rolls_back": (d["records"].get("INTENT") or {}).get("rolls_back")}


def _live_intact(paths, claim):
    """True if every live checkpoint file still hashes right; restores from the kept copy and
    returns the restored roles otherwise (Step 3 writes survivors_with_scores.json in the root)."""
    return _restore_live(paths, claim)


def _fail_pre_commit(paths, cfg, did, stage, reason, claim=None):
    restored = _restore_live(paths, claim) if claim else []
    if claim and claim.get("staging_dir"):
        shutil.rmtree(claim["staging_dir"], ignore_errors=True)
    with _jl(paths, cfg):
        recs = GIO.journal_read(paths)
        d = decisions(recs).get(did) or {}
        if d.get("state") in TERMINAL or d.get("state") == "COMMITTED":
            return d["records"][d["state"]]
        return GIO.journal_append(paths, {"type": "FAILED", "decision_id": did, "stage": stage,
                                          "reason": reason, "restored": restored,
                                          "live_untouched": True})


def loop_after_step(ws, paths, cfg, ctx, step, result):
    """The rebuild route, driven by LoopRunner.run_steps for a gate rebuild cycle. `ctx` is the
    loop's gate runtime dict (decision_id, cycle_id, checkpoint, workspace, n1_path, ...); this
    function writes its outputs into ctx["params_update"] (params for the next step) and
    ctx["state"].
      step 0 (before Step 3): STAGING_CLAIM (STOP rechecked at dequeue), journal lock released.
      step 3 rc 0: Step 3's outputs moved from the workspace root into staging; live restored.
      step 5 rc 0: staged checkpoint built and kept (write-once); STAGED; then COMMITTED under the
                   journal lock with STOP rechecked immediately before; then the switches; then
                   COOLDOWN_RESET keyed (decision_id, cycle_id).
      a failed step: FAILED before commit, staging deleted, live restored (REBUILD_FAILED).
    Returns None; raises RebuildFailed / StopPresent so the loop stops before Step 6."""
    did = ctx["decision_id"]
    ctx.setdefault("params_update", {})
    rc = (result or {}).get("rc", 0)
    recs = GIO.journal_read(paths)
    d = decisions(recs).get(did)
    if d is None:
        raise GateError("DECISION_UNKNOWN", did)
    claim = d["records"].get("STAGING_CLAIM")
    if step == 0:
        try:
            ctx["staging_dir"] = _claim_staging(paths, cfg, ctx)
        except (GIO.StopPresent, ApplyOff, N1Off):     # [s99f P-1] each wrote its ABORTED line
            ctx["state"] = "ABORTED"
            raise
        return None
    if rc != 0:
        _fail_pre_commit(paths, cfg, did, f"step{step}", f"rc={rc}", claim)
        ctx["state"] = "FAILED"
        raise RebuildFailed(f"Step {step} rc={rc}; live untouched")
    sdir = Path(claim["staging_dir"])
    _check_dispatch(paths, cfg, ctx, step, claim)
    if step == 3:
        moved = []
        for name in STEP3_OUTPUTS:
            src = Path(ws.root) / name
            if src.is_file():
                shutil.copyfile(src, sdir / name)
                moved.append(name)
        if "survivors_with_scores.json" not in moved:
            _fail_pre_commit(paths, cfg, did, "step3", "no survivors_with_scores.json", claim)
            ctx["state"] = "FAILED"
            raise RebuildFailed("Step 3 wrote no survivors_with_scores.json")
        GIO.fsync_dir(sdir)
        ctx["restored_after_step3"] = _live_intact(paths, claim)
        upd = {"survivors": str(sdir / "survivors_with_scores.json"),
               "output_dir": str(sdir / "models" / "reinforcement")}
        if (sdir / "survivors_with_scores.step2_binding.json").is_file():
            upd["step3_binding"] = str(sdir / "survivors_with_scores.step2_binding.json")
        ctx["params_update"] = upd
        ctx["state"] = "STEP3_STAGED"
        return None
    if step == 5:
        restored = _live_intact(paths, claim)
        models = sdir / "models" / "reinforcement"
        scored = sdir / "survivors_with_scores.json"
        try:
            ck = staged_checkpoint(ctx["cycle_id"], scored, models)
        except (GateError, OSError, ValueError, KeyError) as e:
            _fail_pre_commit(paths, cfg, did, "step5", f"staged checkpoint: {e}", claim)
            ctx["state"] = "FAILED"
            raise RebuildFailed(f"Step 5 produced no staged checkpoint in {models}: {e}")
        if restored:
            # Step 5 wrote the live model files: the staged copy is still checked, but the
            # rebuild route did not keep the live files untouched -> refuse (fail closed)
            _fail_pre_commit(paths, cfg, did, "step5", f"live files rewritten: {restored}", claim)
            ctx["state"] = "FAILED"
            raise RebuildFailed(f"Step 5 rewrote live files {restored}")
        new_cid = keep_checkpoint(paths, ck)
        hist = ctx.get("histories") or {}
        with _jl(paths, cfg):
            recs = GIO.journal_read(paths)
            d = decisions(recs)[did]
            if d["state"] != "STAGING_CLAIM":
                raise GateError("DECISION_STATE", f"{did} is {d['state']}")
            GIO.journal_append(paths, {
                "type": _t(d, "STAGED"), "decision_id": did, **_rbf(d, "STAGED"),
                "checkpoint_id": new_cid,
                "scored_sha256": ck["scored"]["sha256"], "sidecar_sha256": ck["sidecar"]["sha256"],
                "model_sha256": (ck.get("model") or {}).get("sha256"),
                "histories_sha256": {k: (hist.get(k) or {}).get("sha256")
                                     for k in ("train", "holdout")} if hist.get("mode") == "pinned"
                else None,
                "child_argv_sha256": ctx.get("dispatched_argv_sha256", [])})
        ctx["state"] = "STAGED"
        commit(ws, paths, cfg, ctx, did, new_cid)
        return None
    return None


def staged_checkpoint(cycle_id, scored_path, models_dir):
    """The checkpoint object of a staged Step 5 (as agents/watcher_loop.checkpoint_from_step5, but
    never written to the live pointer)."""
    sd = os.path.join(str(models_dir), SIDECAR_NAME)
    side = json.loads(Path(sd).read_text())
    ti = (side.get("data_context") or {}).get("training_input") or {}
    rows = json.loads(Path(scored_path).read_text())
    model = next((os.path.join(str(models_dir), f) for f in MODEL_FILES
                  if os.path.isfile(os.path.join(str(models_dir), f))), None)
    ck = {"schema": "tfm.loop.training_checkpoint.v1", "origin": f"gate_staged:{cycle_id}",
          "cycle_id": cycle_id,
          "scored": {"path": os.path.realpath(str(scored_path)),
                     "sha256": GIO.sha256_file(scored_path), "rows": len(rows)},
          "sidecar": {"path": os.path.realpath(sd), "sha256": GIO.sha256_file(sd)},
          "model": ({"path": os.path.realpath(model), "sha256": GIO.sha256_file(model)}
                    if model else None),
          "time_utc": GIO.utc_now()}
    if ti.get("file_sha256") != ck["scored"]["sha256"] or ti.get("rows") != ck["scored"]["rows"]:
        raise GateError("CHECKPOINT_MISMATCH", "staged sidecar training_input does not name the "
                                               "staged scored file")
    return ck


def commit(ws, paths, cfg, ctx, did, new_cid):
    """The single commit point. Under the journal lock: STOP read immediately before; present ->
    ABORTED (staging deleted, live untouched). Else COMMITTED (generation + 1, the full active
    object and its sha), lock released, then the switches (_finish_commit), then COOLDOWN_RESET."""
    with _jl(paths, cfg):
        recs = GIO.journal_read(paths)
        d = decisions(recs)[did]
        claim = d["records"].get("STAGING_CLAIM")
        s = GIO.stop_present(paths)
        if s:
            GIO.journal_append(paths, {"type": _t(d, "ABORTED"), "decision_id": did,
                                       "reason": f"stop:{s['source']}", "stage": "STAGED"})
            shutil.rmtree(claim["staging_dir"], ignore_errors=True)
            ctx["state"] = "ABORTED"
            raise GIO.StopPresent(f"{s['source']} before COMMITTED of {did}; live untouched")
        if not d.get("rollback") and setting(cfg, "apply") != "on":
            # [s99f P-1] apply re-read at the commit point, under the journal lock
            GIO.journal_append(paths, {"type": "ABORTED", "decision_id": did,
                                       "reason": "apply_off", "stage": "STAGED"})
            shutil.rmtree(claim["staging_dir"], ignore_errors=True)
            ctx["state"] = "ABORTED"
            raise ApplyOff(f"apply is off before COMMITTED of {did}; live untouched")
        it = d["records"]["INTENT"]
        target = json.loads(GIO.read_blob(paths, it["target_settings_blob"]))
        cur = GIO.read_active(paths)
        gen = (cur or {}).get("generation", 0) + 1
        ck = install_generation(paths, new_cid, ws.runs_dir)
        ck_sha = GIO.sha256_bytes(pointer_bytes(ck))
        act = build_active(gen, did, target, new_cid, ck_sha,
                           _ent_view(current_entitlement(recs)))
        com = GIO.journal_append(paths, {"type": _t(d, "COMMITTED"), "decision_id": did,
                                         **_rbf(d, "COMMITTED"),
                                         "generation": gen, "active_sha256": GIO.sha256_obj(act),
                                         "active": act, "checkpoint_id": new_cid,
                                         "ws_runs_dir": ws.runs_dir, "cycle_id": ctx["cycle_id"]})
    _finish_commit(paths, com)
    ctx["state"] = "COMMITTED"
    ctx["params_update"] = {"survivors_scored": ck["scored"]["path"],
                            "models_dir": os.path.dirname(ck["sidecar"]["path"])}
    ctx["committed_checkpoint"] = ck
    reset = ctx.get("cooldown_reset")
    if reset is not None and not d.get("rollback"):
        cooldown_reset_once(paths, cfg, did, ctx["cycle_id"], reset)
    shutil.rmtree(claim["staging_dir"], ignore_errors=True)
    return com


def cooldown_reset_once(paths, cfg, did, cycle_id, reset_fn):
    """Q5d: reset the Chapter 13 cooldown counter once per (decision_id, cycle_id). The key is
    checked in the journal; reset_fn (agents/watcher_loop.record_cooldown) runs, then the line is
    written. A crash between the two repeats the reset at the next start (value 0 again, before
    any Chapter 13 evaluation of the restarted cycle) and never resets twice after the line."""
    with _jl(paths, cfg):
        recs = GIO.journal_read(paths)
        if any(r.get("type") == "COOLDOWN_RESET" and r.get("decision_id") == did
               and r.get("cycle_id") == cycle_id for r in recs):
            return False
    reset_fn()
    with _jl(paths, cfg):
        recs = GIO.journal_read(paths)
        if any(r.get("type") == "COOLDOWN_RESET" and r.get("decision_id") == did
               and r.get("cycle_id") == cycle_id for r in recs):
            return False
        GIO.journal_append(paths, {"type": "COOLDOWN_RESET", "decision_id": did,
                                   "cycle_id": cycle_id})
    return True


def _check_dispatch(paths, cfg, ctx, step, claim):
    """G23 (d): the child that actually ran (the loop's child journal, written before Popen) must
    match the N1 gate intent row (written before Popen, source gate:<d>) for this step."""
    cj = ctx.get("children_path")
    n1 = ctx.get("n1_path")
    if not cj or not n1:
        _fail_pre_commit(paths, cfg, ctx["decision_id"], f"step{step}", "dispatch evidence "
                         "unavailable (children journal or N1 path)", claim)
        raise RebuildFailed("dispatch evidence unavailable")
    ran = [r for r in _jsonl(cj) if r.get("event") == "intent" and r.get("kind") == "step"
           and r.get("step") == step]
    intents = [r for r in _jsonl(n1) if r.get("disposition") == "launch_intent"
               and r.get("cycle_id") == ctx["cycle_id"] and r.get("step") == step
               and r.get("source_ref") == f"gate:{ctx['decision_id']}"]
    if not ran or not intents or ran[-1].get("argv_sha256") != intents[-1].get("argv_sha256"):
        _fail_pre_commit(paths, cfg, ctx["decision_id"], f"step{step}",
                         "dispatch evidence does not match the N1 intent row", claim)
        ctx["state"] = "FAILED"
        raise RebuildFailed(f"Step {step}: child argv and N1 gate intent row disagree or one is "
                            "missing (G23 d)")
    ctx.setdefault("dispatched_argv_sha256", []).append(ran[-1]["argv_sha256"])


def _jsonl(p):
    out = []
    try:
        data = Path(p).read_bytes()
    except OSError:
        return out
    for line in data.split(b"\n"):
        if not line.strip():
            continue
        try:
            o = json.loads(line.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            continue
        if isinstance(o, dict):
            out.append(o)
    return out


# ------------------------------------------------------------------ readback ----
def loop_readback(ws, paths, cfg, ctx, seal_records):
    """After Step 6 of a cycle whose hook returned confirm=<d> (the first seal after COMMITTED):
    every arm's seal must name the committed checkpoint (w2_input.sidecar_sha256,
    training_input_binding.scored_file_sha256) and model_step2_config_sha256 must equal the tested
    config blob (None when step2_apply is off). Match: CONFIRMED. Else FAILED, the seal is not
    counted, and the gate STOP is set; rollback is the owner's command (plan v3 B.10)."""
    did = ctx.get("confirm")
    if not did:
        return {"state": None}
    recs = GIO.journal_read(paths)
    d = decisions(recs).get(did)
    if d is None or d["state"] != "COMMITTED":
        return {"state": d and d["state"]}
    com = d["records"]["COMMITTED"]
    staged = d["records"]["STAGED"]
    target = com["active"]["settings"]
    want_cfg = config_blob_sha(target) if target.get("step2_apply") == "on" else None
    bad = []
    arms = seal_records or {}
    if not arms:
        bad.append("no seal records")
    seal_sha = None
    for arm, lines in sorted(arms.items()):
        rec = (lines or [{}])[0]
        w2 = rec.get("w2_input") or {}
        tib = w2.get("training_input_binding") or {}
        if w2.get("sidecar_sha256") != staged["sidecar_sha256"]:
            bad.append(f"{arm}:sidecar")
        if tib.get("scored_file_sha256") != staged["scored_sha256"]:
            bad.append(f"{arm}:scored")
        if w2.get("model_step2_config_sha256") != want_cfg:
            bad.append(f"{arm}:model_step2_config")
        seal_sha = seal_sha or rec.get("record_sha256")
    with _jl(paths, cfg):
        recs = GIO.journal_read(paths)
        d = decisions(recs)[did]
        if d["state"] != "COMMITTED":
            return {"state": d["state"]}
        if bad:
            GIO.journal_append(paths, {"type": "FAILED", "decision_id": did,
                                           "stage": "readback", "reason": bad,
                                           "cycle_id": ctx.get("cycle_id")})
        else:
            first = next(iter(sorted(arms)))
            w2 = (arms[first][0] or {}).get("w2_input") or {}
            GIO.journal_append(paths, {
                "type": _t(d, "CONFIRMED"), "decision_id": did, **_rbf(d, "CONFIRMED"),
                "cycle_id": ctx.get("cycle_id"),
                "seal_sha256": seal_sha, "sidecar_sha256": w2.get("sidecar_sha256"),
                "scored_file_sha256": (w2.get("training_input_binding") or {}).get(
                    "scored_file_sha256"),
                "model_step2_config_sha256": w2.get("model_step2_config_sha256")})
    if bad:
        GIO.write_stop(paths, reason=f"gate readback FAILED for {did}: {bad}", who="gate_loop")
        return {"state": "FAILED", "reason": bad}
    return {"state": "CONFIRMED"}


def applied_status(paths, did):
    """G22: "applied" only at CONFIRMED. [s99f4 X3-8] A change that a rollback undid (a
    ROLLBACK_COMMITTED line names it) is "rolled_back", whatever state it had reached."""
    recs = GIO.journal_read(paths)
    d = decisions(recs).get(did)
    if d is None:
        return "unknown"
    if not d["rollback"] and any(r.get("type") == "ROLLBACK_COMMITTED"
                                 and r.get("rolls_back") == did for r in recs):
        return "rolled_back"
    return "applied" if d["state"] == "CONFIRMED" else d["state"].lower()


# ------------------------------------------------------------------ rollback ----
def rollback(paths, cfg, *, reason):
    """Plan v3 B.11. Restores BOTH the previous settings blob and the previous checkpoint of the
    newest change that reached COMMITTED and is not rolled back yet. A rollback is its own change in
    the journal (ROLLBACK_* records); rollbacks are never themselves rolled back, so a second
    rollback walks back one more change. Works during STOP (the owner's command). A standing retrain
    entitlement is turned off (an ENTITLEMENT off line and active.json).

    Kept previous checkpoint intact: ROLLBACK_INTENT, ROLLBACK_STAGED, ROLLBACK_COMMITTED at once,
    the switches done; ROLLBACK_CONFIRMED comes from the next seal (loop_readback). Kept copy missing
    or changed: only ROLLBACK_INTENT kind "rebuild" is written; the loop rebuilds the checkpoint
    through Steps 3 -> 5 with the restored settings at its next cycle (same evidence as any change).
    Nothing is ever restored from the current live files."""
    if not str(reason or "").strip():
        raise GateError("ROLLBACK_REASON", "--rollback needs --reason")
    with _jl(paths, cfg):
        recs = GIO.journal_read(paths)
        opened = open_decisions(recs)
        # [s99f P-6] a change only queued (INTENT, nothing staged, not a rollback) is cancelled by
        # the owner's rollback with an ABORTED line, written only once the rollback itself is
        # admitted; anything staging, or a queued rollback rebuild, still refuses DECISION_OPEN
        cancel = sorted(k for k, v in opened.items() if v["state"] == "INTENT" and not v["rollback"])
        od = {k: v["state"] for k, v in opened.items() if k not in cancel}
        if any(st != "COMMITTED" for st in od.values()):
            raise GateError("DECISION_OPEN", f"{od}; a change is before its commit point")
        ds = decisions(recs)
        # [s99f P-5] only a rollback that reached ROLLBACK_COMMITTED undid its target; one that
        # FAILED or was ABORTED before its commit point leaves the target live
        rolled = {d["records"]["INTENT"].get("rolls_back") for d in ds.values()
                  if d["rollback"] and "INTENT" in d["records"]
                  and "COMMITTED" in d["records"]}
        target = None
        for did_, d in sorted(ds.items(), key=lambda kv: -kv[1]["first_seq"]):
            if not d["rollback"] and "COMMITTED" in d["records"] and did_ not in rolled:
                target = (did_, d)
                break
        if target is None:
            raise GateError("NOTHING_TO_ROLL_BACK", "no committed change left to roll back")
        tdid, td = target
        for k in cancel:
            GIO.journal_append(paths, {"type": "ABORTED", "decision_id": k,
                                       "reason": "cancelled_by_rollback", "stage": "INTENT"})
        if cancel:
            recs = GIO.journal_read(paths)
        it = td["records"]["INTENT"]
        prev_settings = json.loads(GIO.read_blob(paths, it["prev_settings_blob"]))
        cur = GIO.read_active(paths)
        cur_settings = (cur or {}).get("settings") or incumbent_genesis(cfg)
        cid = it["prev_checkpoint_id"]
        did = "b_" + GIO.sha256_obj({"rolls_back": tdid, "seq": len(recs)})[:24]
        try:
            man = verify_kept(paths, cid)
        except CheckpointMissing:
            man = None
        base = {"decision_id": did, "rolls_back": tdid, "reason": str(reason),
                "prev_settings_blob": GIO.put_blob(paths, GIO.canonical_bytes(cur_settings)),
                "prev_checkpoint_id": (cur or {}).get("checkpoint_id"),
                "prev_generation": (cur or {}).get("generation", 0),
                "target_settings_blob": GIO.put_blob(paths, GIO.canonical_bytes(prev_settings)),
                "child_argv_sha256": [], "workspace": it.get("workspace"),
                "loop_identity": it.get("loop_identity"), **me()}
        ent = current_entitlement(recs)
        ent_off = None
        if ent and ent.get("state") == "standing":
            ent_off = GIO.journal_append(paths, {
                "type": "ENTITLEMENT", "decision_id": did, "cadence_draws": ent.get("cadence_draws"),
                "trigger_policy": ent.get("trigger_policy"), "due_rule": ent.get("due_rule"),
                "checkpoint_lineage": ent.get("checkpoint_lineage"), "state": "off"})
        if man is None:
            r = GIO.journal_append(paths, dict(base, type="ROLLBACK_INTENT", kind="rebuild",
                                               missing_checkpoint_id=cid))
            return {"state": "ROLLBACK_INTENT", "decision_id": did, "rebuild": True,
                    "rolls_back": tdid, "missing_checkpoint_id": cid, "record": r,
                    "entitlement_off": bool(ent_off)}
        rb_it = GIO.journal_append(paths, dict(base, type="ROLLBACK_INTENT", kind="restore"))
        staged = GIO.journal_append(paths, {
            "type": "ROLLBACK_STAGED", "decision_id": did, "rolls_back": tdid, "checkpoint_id": cid,
            "scored_sha256": man["files"]["scored"]["sha256"],
            "sidecar_sha256": man["files"]["sidecar"]["sha256"],
            "model_sha256": (man["files"].get("model") or {}).get("sha256"),
            "histories_sha256": None, "child_argv_sha256": []})
        com = _rollback_commit(paths, GIO.journal_read(paths), rb_it, staged)
        gen = com["generation"]
    _finish_commit(paths, com)
    return {"state": "ROLLBACK_COMMITTED", "decision_id": did, "rolls_back": tdid,
            "generation": gen, "checkpoint_id": cid, "rebuild": False,
            "entitlement_off": bool(ent_off)}


def _rollback_commit(paths, recs, rb_intent, staged):
    """[s99f4 X3-1] The ROLLBACK_COMMITTED line of a restore rollback, from its ROLLBACK_INTENT and
    ROLLBACK_STAGED lines alone (rollback() and reconcile() both use it, so a rollback finished
    after a crash writes the line rollback() would have written). The caller holds the journal
    lock and calls _finish_commit after. The entitlement view is the one in force when the
    ROLLBACK_INTENT was written (the rollback's own ENTITLEMENT off line comes before it)."""
    did = rb_intent["decision_id"]
    tgt = decisions(recs).get(rb_intent.get("rolls_back")) or {"records": {}}
    tcom = tgt["records"].get("COMMITTED")
    if tcom is None:
        raise GateError("ROLLBACK_TARGET", f"{did} rolls back {rb_intent.get('rolls_back')!r}, "
                                           "which has no COMMITTED line")
    target = json.loads(GIO.read_blob(paths, rb_intent["target_settings_blob"]))
    cid = staged["checkpoint_id"]
    gen = int(rb_intent.get("prev_generation") or 0) + 1
    ck = install_generation(paths, cid, tcom["ws_runs_dir"])
    ck_sha = GIO.sha256_bytes(pointer_bytes(ck))
    ent = current_entitlement([r for r in recs if r["seq"] < rb_intent["seq"]])
    act = build_active(gen, did, target, cid, ck_sha, _ent_view(ent))
    return GIO.journal_append(paths, {"type": "ROLLBACK_COMMITTED", "decision_id": did,
                                      "rolls_back": rb_intent.get("rolls_back"), "generation": gen,
                                      "active_sha256": GIO.sha256_obj(act), "active": act,
                                      "checkpoint_id": cid, "ws_runs_dir": tcom["ws_runs_dir"],
                                      "cycle_id": None})


def _ent_view(ent):
    if not ent:
        return None
    return {k: ent.get(k) for k in ("cadence_draws", "trigger_policy", "due_rule",
                                    "checkpoint_lineage", "state", "seq")}
