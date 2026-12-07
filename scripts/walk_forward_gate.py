#!/usr/bin/env python3
"""walk_forward_gate.py -- CLI of the item 7 walk-forward gate (Lane 1, unit U2).

Brief §2.4. Commands (exactly one):
  --test CHALLENGER.json     one owner try (declare, run, grade, verdict) under the instance lock
  --serve                    the service (started once by the owner, nohup; q11)
  --status                   PUBLISHED view: PASS/CONTINUE, try index, timing (Q1 text rule)
  --rollback --reason R      U3 rollback (one change back)
  --stop --reason R --who W  durable STOP file; takes NO lock and does not reconcile (Q6)
  --clear-stop --reason R    owner only
  --reconcile                U3 reconciliation, then U2's open-try reconciliation
  --restore-active --reason R          owner: rewrite active.json from the last commit line
                                       (U3 restore_active, s99f P-3; a mismatched file is kept aside)
  --adopt-journal-head --reason R     owner: adopt the journal as it stands when the reader refuses
                                       JOURNAL_HEAD_MISMATCH (no head mark, or the journal does not
                                       reach it), after checking the journal by hand; the chain
                                       must verify; the old mark is kept aside and one
                                       JOURNAL_HEAD_ADOPTED line records it (io.journal_head_adopt,
                                       s99f4 X3-3; owner F3, s104a)
  --cancel-intent DECISION_ID --reason R  owner: cancel a queued change (INTENT only; U3
                                       cancel_intent, s99f P-6)
  --read-sealed --slice S --reason R   records SLICE_EXPOSURE_READ first, then prints sealed detail
  --calibrate [--blocks L,..]          G19b harness for the configured pass_test (synthetic only).
                                       Without --blocks the geometry is the one a try on the
                                       active slice declares (wf.base_args --blocks or
                                       --block-length, date cuts; s99f D12); none -> refused
Every command except --stop, --restore-active and --adopt-journal-head calls U3 reconcile()
first (--restore-active and --adopt-journal-head are the owner's repairs of the state a reader
refuses; --restore-active rewrites only from the journal's commit line). [s99f D-STATE] Every command refuses
STATE_ROOT_UNSET unless the config names one absolute state_root (shared by every tree).
[s109t] Every command except --stop then runs F5 (governed_config: --config must be the committed
config) before anything else; a named config is refused CONFIG_NOT_COMMITTED (exit 2).
--stop also works when the config does not load (attack P-8): it reads state_root/stop_file from
the raw JSON; if no stop path can be resolved it refuses and names the file to create by hand.

Exit codes: 0 done; 2 refused (nothing written); 3 a try ended ERROR (brief §2.4; under
journal_verdict_shape continue_only_masked, only when the ERROR is itself published, i.e. under
verdict_release full); 4 STOP present; 5 lock busy.

It launches only the wf driver and the grader on this machine (CPU, config `device`), never
the pipeline, ssh, scp or the fleet launcher (G31). It makes NO claim about TFM.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
REPO = HERE.parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from agents import walk_forward_gate as G  # noqa: E402

EXIT = {"LOCK_BUSY": 5, "STOP_PRESENT": 4}


def build_parser():
    ap = argparse.ArgumentParser(description="item 7 walk-forward gate (CPU verification build)")
    ap.add_argument("--config", default=str(REPO / "configs" / "walk_forward_gate.json"))
    cmd = ap.add_mutually_exclusive_group(required=True)
    cmd.add_argument("--test", metavar="CHALLENGER_JSON")
    cmd.add_argument("--serve", action="store_true")
    cmd.add_argument("--status", action="store_true")
    cmd.add_argument("--rollback", action="store_true")
    cmd.add_argument("--stop", action="store_true")
    cmd.add_argument("--clear-stop", action="store_true")
    cmd.add_argument("--reconcile", action="store_true")
    cmd.add_argument("--read-sealed", action="store_true")
    cmd.add_argument("--calibrate", action="store_true")
    cmd.add_argument("--restore-active", action="store_true")
    cmd.add_argument("--adopt-journal-head", action="store_true")   # [s104a owner F3]
    cmd.add_argument("--cancel-intent", metavar="DECISION_ID", default=None)
    ap.add_argument("--reason", default=None)
    ap.add_argument("--who", default=None)
    ap.add_argument("--slice", default=None)
    ap.add_argument("--poll-seconds", type=float, default=60.0)
    ap.add_argument("--max-cycles", type=int, default=None, help="service: stop after N polls")
    ap.add_argument("--blocks", default=None,
                    help="calibrate: comma list of origin block lengths (default: the geometry a "
                         "try on the active slice declares)")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--replicates", type=int, default=None,
                    help="calibrate: override (a record below the config value cannot pass)")
    return ap


def _print(obj):
    print(json.dumps(obj, indent=2, sort_keys=True, default=str), flush=True)


def _stop_without_config(a, err):
    """[s99f] attack P-8: --stop is the one stop switch and must not depend on a config that
    validates. The stop path rule (stop_file, else <state_root>/STOP) is read from the raw JSON;
    when it cannot be resolved (unreadable JSON, or no absolute state_root: D-STATE) it refuses
    and names the file to create by hand (a STOP made by hand is honoured, io.stop_present)."""
    try:
        raw = json.loads(Path(a.config).read_bytes())
    except (OSError, ValueError) as e:
        raise G.StateRootUnset(f"--stop: config {a.config} unreadable ({e}; load: {err}); no stop "
                               f"path can be resolved: create the STOP file by hand at the "
                               f"gate's stop_file or <state_root>/STOP")
    sub = {k: raw.get(k) for k in ("state_root", "stop_file")} if isinstance(raw, dict) else {}
    try:
        G.require_state_root(sub)
    except G.GateError:
        sf = sub.get("stop_file")
        raise G.StateRootUnset(f"--stop: config {a.config} does not load ({err}) and names no "
                               f"absolute state_root; create the STOP file by hand at "
                               f"{sf if isinstance(sf, str) else '<state_root>/STOP'}")
    io = G._io()
    return io.write_stop(io.gate_paths(sub, REPO), reason=a.reason, who=a.who)


def _calibration_blocks(a, cfg):
    """[s99f D12] --blocks, else the geometry a try on the active slice declares."""
    if a.blocks:
        try:
            blocks = [int(x) for x in a.blocks.split(",")]
        except ValueError:
            raise G.TryRefused(f"--blocks {a.blocks!r} is not a comma list of integers")
        if not blocks or any(b < 1 for b in blocks):
            raise G.TryRefused(f"--blocks {a.blocks!r}: every block length must be >= 1")
        return blocks
    active = [n for n, s in cfg["slices"].items() if s["state"] == "active"]
    ds = G._wf_arg(cfg, "--dataset")
    if not active or not ds:
        raise G.TryRefused("--calibrate without --blocks needs an active slice and --dataset in "
                           "wf.base_args (the geometry a try declares)")
    s = cfg["slices"][active[0]]
    return G.planned_geometry(cfg, [s["start"], s["end"]],
                              G.dataset_keys(G._abs(ds)))["block_lengths"]


def run(a) -> int:
    if a.stop:                                              # Q6: no lock, no reconcile
        if not a.reason or not a.who:
            raise G.TryRefused("--stop needs --reason and --who")
        try:
            cfg = G.load_gate_config(Path(a.config))
        except G.GateError as e:
            _print(_stop_without_config(a, e))
            return 0
        G.require_state_root(cfg)
        io = G._io()
        _print(io.write_stop(io.gate_paths(cfg, REPO), reason=a.reason, who=a.who))
        return 0
    cfg = G.load_gate_config(Path(a.config))
    G.require_state_root(cfg)                               # [s99f] R-4/R-5: one shared root
    # [s109t A6-1/A6-2] F5 before every mode (all but --stop, the one stop switch, which must
    # work even when the config does not load: P-8): --config must be the committed gate config
    # (key by key, except named_config_free_keys) before anything reads or writes gate state.
    cfg = G.governed_config(cfg, where="cli")
    io = G._io()
    paths = io.gate_paths(cfg, REPO)
    ap = G._apply_module()
    if a.restore_active:
        # [s99f3] U3 P-3 owner command; runs before reconcile (it repairs what readers refuse)
        if not a.reason:
            raise G.TryRefused("--restore-active needs --reason")
        _print(ap.restore_active(paths, cfg, reason=a.reason, who="owner"))
        return 0
    if a.adopt_journal_head:
        # [s104a owner F3] a missing or unreached head mark refuses every reader; the owner adopts
        # the journal as it stands, with a reason, never automatically. Runs before reconcile
        # (reconcile reads the journal and would refuse).
        if not str(a.reason or "").strip():
            raise G.TryRefused("--adopt-journal-head needs --reason")
        with io.journal_lock(paths, timeout_s=cfg["lock_timeout_s"]):
            _print(io.journal_head_adopt(paths, reason=a.reason, who="owner"))
        return 0
    rec = ap.reconcile(paths, cfg)
    if a.cancel_intent is not None:
        # [s99f3] U3 P-6 owner command: one ABORTED line for a change still only queued
        if not a.reason:
            raise G.TryRefused("--cancel-intent needs --reason")
        _print(ap.cancel_intent(paths, cfg, a.cancel_intent, reason=a.reason, who="owner"))
        return 0
    if a.reconcile:
        with io.instance_lock(paths, role="reconcile"):
            G.seed_inspected(paths, cfg)
            ended = G.reconcile_open_tries(paths, cfg)
        _print({"u3": rec, "u2_open_tries_ended": len(ended)})
        return 0
    if a.status:
        _print(G.status(paths, cfg))
        return 0
    if a.clear_stop:
        if not a.reason:
            raise G.TryRefused("--clear-stop needs --reason")
        _print(io.clear_stop(paths, reason=a.reason, who="owner"))
        return 0
    if a.rollback:
        if not a.reason:
            raise G.TryRefused("--rollback needs --reason")
        _print(ap.rollback(paths, cfg, reason=a.reason))
        return 0
    if a.read_sealed:
        if not a.slice or not a.reason:
            raise G.TryRefused("--read-sealed needs --slice and --reason")
        _print(G.read_sealed(paths, cfg, a.slice, reason=a.reason, who=a.who or "owner"))
        return 0
    if a.calibrate:
        # [s99f] D12: no built-in geometry (CLAUDE.md rule 4)
        blocks = _calibration_blocks(a, cfg)
        r = G.run_calibration(paths, cfg, block_lengths=blocks, workers=a.workers,
                              replicates=a.replicates)
        _print({"geometry_sha256": r["geometry_sha256"], "passed": r["passed"],
                "replicates_meet_config": r["replicates_meet_config"],
                "scenarios": [{k: s.get(k) for k in ("scenario", "required", "false_pass",
                                                     "replicates", "rate", "upper95",
                                                     "passed_rule", "status")}
                              for s in r["scenarios"]]})
        return 0
    if a.serve:
        return G.serve(paths, cfg, poll_seconds=a.poll_seconds, max_cycles=a.max_cycles)
    if a.test:
        p = Path(a.test)
        try:
            ch = json.loads(p.read_bytes())
        except (OSError, ValueError) as e:
            raise G.TryRefused(f"challenger {p}: {e}")
        res = G.test_once(paths, cfg, ch)
        _print({"slice_try": res["try_ended"].get("try_index"), "published": res["published"],
                "after": res.get("after")})
        if res["published"] == "ERROR" or (not G._masked(cfg) and
                                           res["try_ended"].get("verdict") == "ERROR"):
            return 3
        return 0
    return 2


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    try:
        return run(a)
    except G.GateError as e:
        code = getattr(e, "code", "GATE_ERROR")
        print(f"GATE REFUSED: {e}", file=sys.stderr, flush=True)
        return EXIT.get(code, 2)


if __name__ == "__main__":
    sys.exit(main())
