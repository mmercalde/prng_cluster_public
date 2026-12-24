#!/usr/bin/env python3
"""utils/step3_results.py -- [B137] Step 3: which pulled result files are taken, which rig is discarded.

Owner 2026-12-11 08:57 (verbatim): "the manifest records which job went to which machine, a dead rig's
results for the run are discarded, all of its jobs are re-scored on a checked machine, and the
after-jobs check runs again. It goes to Beta before commit." Owner 2026-12-11 12:11: "B137: yes to all
five recommendations. On 3, if the jobs to re-score would not fit in the 120-minute limit, the run
stops." (Design: SIZE_B137_s269a.md sections 2 and 5.)

Called by run_step3_full_scoring.sh after the pull (each rig's files go to <run>/pulled/<rig>/, never
straight into the folder the merge reads) and, in default mode, after the after-jobs check:

  decide        per rig that was sent jobs or pulled from:
                  accept   the check said "matched" (or, --step2-apply on or no check: not asked), and
                           every file the manifest's job record gives to that rig arrived and parses
                           -> those files, and only those, move into the run folder (closes B135: a
                           file for a job another machine scored is never taken)
                  discard  the check said "no_answer", "copies_gone" or "ready_gone", or a file the record gives it
                           is missing or does not parse -> its pulled files go to <run>/discarded/<rig>/
                           with their sha256 and the reason; its jobs are to be re-scored
                  stop     anything else (exit 3, ERROR line with "What to do:")
                prints "REDO <rigs>" ("REDO -" when nothing is to be re-scored), exit 0.
  limit-s       prints the Step 3 time limit in seconds, read from WATCHER's own setting
                (agents/watcher_agent.py WatcherConfig.get_step_timeout_minutes(3)); 0 when that limit
                is 0 or less, which WATCHER treats as no limit (watcher_agent.py:3768; s444a).
  after-rescore records localhost's after-re-score check (default mode); without --quiet it records
                accepted_sha256 of every re-scored job's result file (s444a; CLAUDE.md section 1 rule 9;
                owner 2026-12-19 19:28, point 5) and prints the WARNING.
  overran       prints the ERROR line of a re-score that ran past the time left and was stopped
                (owner 2026-12-19 12:55, point 3), from the manifest's last "rescored" entry; exit 3.
  moves         prints where each file the re-score moved really is, from the "moving"/"moved" lines of
                job_nodes.jsonl (owner 2026-12-19 19:28, point 4): a "moving" line without its "moved"
                line (the coordinator was killed between them) is settled by looking at both paths.

Exit 3 = stop, with one "ERROR: [B137] ..." line per reason. Nothing here measures hit rate.
"""
import argparse
import contextlib
import hashlib
import io
import json
import os
import sys
from pathlib import Path

TAG = "[B137]"
LOCAL = ("localhost", "127.0.0.1")
DISCARD_STATES = ("no_answer", "copies_gone", "ready_gone")   # SIZE 2.2; ready_gone: owner 2026-12-19 12:55 (point 1)
ACCEPT_STATES = ("matched", "no_jobs")                 # no_jobs: it was given nothing to send


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_atomic(path, obj):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "w") as f:
            json.dump(obj, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.is_file():
            tmp.unlink()


class Stop(Exception):
    """what happened, what to do, details"""


def _parses(path):
    """The coordinator's own test of a result (scripts_coordinator.py _check_output, localhost), on
    the whole file: a non-empty JSON list or an object."""
    try:
        with open(path) as f:
            data = json.load(f)
    except (OSError, ValueError) as e:
        return f"{type(e).__name__}: {e}"
    if not isinstance(data, (list, dict)) or (isinstance(data, list) and not data):
        return "not a non-empty JSON list or object"
    return None


def _record(man, manifest_path):
    rec = man.get("jobs") if isinstance(man, dict) else None
    if not isinstance(rec, dict) or not rec:
        raise Stop("the run manifest does not say which job went to which machine (no job record), so which "
                   "result file belongs to which machine is not proven",
                   "read what scripts_coordinator.py printed in this run's output; an older coordinator writes no "
                   "job record; then start Step 3 again", str(manifest_path))
    if man.get("jobs_expected") is not None and len(rec) != int(man["jobs_expected"]):
        raise Stop(f"the job record names {len(rec)} jobs, the run has {man['jobs_expected']}",
                   "start Step 3 again", str(manifest_path))
    none = sorted(j for j, r in rec.items() if not r.get("accepted_node"))
    if none:
        raise Stop(f"{len(none)} job(s) have no machine whose result was accepted", "read the coordinator's "
                   "failure lines in this run's output, then start Step 3 again", ", ".join(none[:6]))
    return rec


def decide(manifest_path, run_dir, pulled_nodes, states):
    manifest_path, run_dir = Path(manifest_path), Path(run_dir)
    with open(manifest_path) as f:
        man = json.load(f)
    rec = _record(man, manifest_path)
    expected = {}
    for jid, r in sorted(rec.items()):
        if r["accepted_node"] not in LOCAL:
            expected.setdefault(r["accepted_node"], []).append((jid, r["output_file"]))
    names = [r["output_file"] for r in rec.values()]
    if len(set(names)) != len(names) or any(Path(n).name != n or n in ("", ".", "..") for n in names):
        raise Stop("the job record gives two jobs the same result file, or a file name with a folder",
                   "start Step 3 again", str(manifest_path))
    rigs = sorted((set(expected) | set(pulled_nodes)) - set(LOCAL))
    accepted, discarded = {}, {}
    for rig in rigs:
        want = expected.get(rig, [])
        state = None if states is None else states.get(rig)
        folder = run_dir / "pulled" / rig
        if states is not None and want and state in (None, "no_jobs"):
            raise Stop(f"{rig} holds {len(want)} accepted result(s) but was not read by the after-jobs check "
                       f"({state or 'no value'})", "start Step 3 again", rig)
        if state in DISCARD_STATES:
            discarded[rig] = state
            continue
        if state is not None and state not in ACCEPT_STATES:
            raise Stop(f"{rig} ended the after-jobs check as {state}, which is never discarded and re-scored",
                       "read the guard's lines in this run's output, then start Step 3 again", rig)
        bad = []
        for jid, name in want:
            f = folder / name
            if not f.is_file():
                bad.append(f"{name}: missing")
            else:
                why = _parses(f)
                if why:
                    bad.append(f"{name}: {why}")
        if bad:
            discarded[rig] = "files_missing_or_unreadable: " + "; ".join(bad[:6]) + (
                f" and {len(bad) - 6} more" if len(bad) > 6 else "")
        else:
            accepted[rig] = want
    # every move is checked before the first one: a file of that name already in the run folder stops
    clash = [n for want in accepted.values() for _, n in want if (run_dir / n).exists()]
    if clash:
        raise Stop("a result file of a rig has the name of a file already in this run's results folder, so "
                   "which one is the job's result is not proven", "start Step 3 again", ", ".join(clash[:6]))
    for jid, r in rec.items():
        if r["accepted_node"] in LOCAL:
            f = run_dir / r["output_file"]
            if not f.is_file():
                raise Stop(f"localhost's result for job {jid} is not in this run's results folder",
                           "start Step 3 again", str(f))
            r["accepted_sha256"] = sha256(f)
    for rig, want in accepted.items():
        for jid, name in want:
            os.replace(run_dir / "pulled" / rig / name, run_dir / name)
            rec[jid]["accepted_sha256"] = sha256(run_dir / name)
    out = []
    for rig, reason in discarded.items():
        folder, files = run_dir / "pulled" / rig, {}
        if folder.is_dir():
            dst = run_dir / "discarded" / rig
            dst.parent.mkdir(exist_ok=True)
            os.replace(folder, dst)
            files = {p.name: sha256(p) for p in sorted(dst.iterdir()) if p.is_file()}
        jobs = [jid for jid, _ in expected.get(rig, [])]
        out.append({"node": rig, "reason": reason, "jobs": jobs, "files_set_aside": files})
    left = []
    pulled = run_dir / "pulled"
    if pulled.is_dir():
        for d in sorted(pulled.iterdir()):
            for p in sorted(d.iterdir()) if d.is_dir() else []:
                if p.is_file():
                    left.append({"node": d.name, "file": p.name, "sha256": sha256(p)})
            if d.is_dir() and not any(d.iterdir()):
                d.rmdir()
        if not any(pulled.iterdir()):
            pulled.rmdir()
    man["jobs"] = rec
    if out:
        man["discarded"] = out
    if left:
        man["pulled_not_taken"] = left      # B135: a rig's file for a job another machine scored
    write_atomic(manifest_path, man)
    for d in out:
        print(f"  {TAG} {d['node']} discarded for this run ({d['reason']}); {len(d['jobs'])} of its job(s) "
              f"go to localhost")
    for x in left:
        print(f"  {TAG} {x['node']}: {x['file']} not taken (the job record gives that job to another machine)")
    redo = [d["node"] for d in out if d["jobs"]]
    print("REDO " + (" ".join(redo) if redo else "-"))


def limit_s():
    """WATCHER's limit for Step 3, read from its own setting (no copy of the number here), in the tree
    Step 3 runs in (the working folder). Its import prints log lines; they are kept off stdout."""
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink):
        sys.path.insert(0, os.getcwd())     # the run tree, as the shell calls scripts_coordinator.py from it
        from agents.watcher_agent import WatcherConfig
        minutes = WatcherConfig().get_step_timeout_minutes(3)
    import math
    if isinstance(minutes, bool) or not isinstance(minutes, (int, float)) or not math.isfinite(minutes):
        raise Stop(f"WATCHER's Step 3 time limit is {minutes!r}, not a number of minutes",
                   "check WatcherConfig in agents/watcher_agent.py, then start Step 3 again", "")
    # [s444a; owner 2026-12-19 19:28, point 6] 0 or less: no limit, as WATCHER (watcher_agent.py:3768);
    # a limit above 0 is at least 1 s, so it is never read as no limit
    print(max(1, int(minutes * 60)) if minutes > 0 else 0)


def after_rescore(manifest_path, copies, quiet=False):
    with open(manifest_path) as f:
        man = json.load(f)
    if copies is not None:
        man["copies_after_rescore"] = copies
        write_atomic(manifest_path, man)
    if quiet:
        return
    # [s444a; CLAUDE.md section 1 rule 9; owner 2026-12-19 19:28, point 5] the sha256 of every re-scored
    # job's result file, as decide records it for the first pass, in the run folder the merge reads
    run_dir = Path(manifest_path).parent
    rec = man.get("jobs") or {}
    hashed = 0
    for r in man.get("rescored", []):
        if r.get("overran"):
            continue
        for jid in r.get("jobs", []):
            if jid in r.get("failed", []) or rec.get(jid, {}).get("accepted_node") not in LOCAL + (r.get("machine"),):
                continue
            f = run_dir / rec[jid]["output_file"]
            if not f.is_file():
                raise Stop(f"the re-scored result of job {jid} is not in this run's results folder",
                           "start Step 3 again", str(f))
            rec[jid]["accepted_sha256"] = sha256(f)
            hashed += 1
    if hashed:
        man["jobs"] = rec
        write_atomic(manifest_path, man)
    redone = {}
    for r in man.get("rescored", []):
        for n in r.get("nodes", []):
            redone.setdefault(n, []).extend(j for j in r.get("jobs", []) if j not in r.get("failed", []))
    for d in man.get("discarded", []):
        own = set(d.get("jobs", []))        # [B137 r3, Beta R1 Q9] this rig's own jobs only, not the entry's
        jobs = [j for j in redone.get(d["node"], []) if j in own]
        print(f"WARNING: {TAG} Step 3 finishes without {d['node']}: its results for this run were discarded "
              f"({d['reason']}); {len(jobs)} job(s) were re-scored on localhost"
              + (f" ({', '.join(jobs[:6])}{' and more' if len(jobs) > 6 else ''})" if jobs else "")
              + f". Record: discarded and rescored in {manifest_path}")


def overran(manifest_path, rigs, limit_s):
    """[owner 2026-12-19 12:55, point 3] the re-score was stopped at the time left: one ERROR line with
    the estimate, the time left at its start and the time it ran, from the record the coordinator wrote."""
    with open(manifest_path) as f:
        man = json.load(f)
    last = (man.get("rescored") or [{}])[-1]
    if last.get("overran") is not True:
        raise Stop("the re-score stopped for its time limit, but the run manifest does not record it",
                   "read the coordinator's lines in this run's output, then start Step 3 again", str(manifest_path))
    left = last.get("processes_left") or []
    raise Stop(f"the re-score on localhost of the jobs of {rigs}, whose results were discarded, overran WATCHER's "
               f"Step 3 limit of {limit_s}s less the {last.get('margin_seconds')}s margin of its stop "
               f"(owner 2026-12-19 19:28) and was stopped (estimate "
               f"{last.get('estimate_seconds')}s from "
               f"{last.get('estimate_source')}, {last.get('time_left_at_start_seconds')}s left at its start, "
               f"ran {last.get('ran_seconds')}s; owner 2026-12-19 12:55: the limit is enforced while the "
               f"re-score runs, as a stop); its job processes were stopped"
               + (f", but {len(left)} process(es) were still alive: {left}" if left else "")
               + f", and none of its {len(last.get('jobs', []))} result(s) is merged "
               f"({len(last.get('set_aside_after_stop', []))} file(s) set aside in stopped_rescore/)",
               "check these rigs and why localhost was slower than this run's measured jobs, then start Step 3 "
               "again", f"rescored.overran in {manifest_path}")


def moves(manifest_path, show=True):
    """[s444a; owner 2026-12-19 19:28, point 4] every file the re-score moved, and where it is now.
    The coordinator writes a "moving" line before each move and a "moved" line after it
    (scripts_coordinator.py _move_recorded). os.replace is atomic, so a file whose "moved" line is
    missing is at exactly one of its two paths; that is looked up here, never assumed."""
    manifest_path = Path(manifest_path)
    with open(manifest_path) as f:
        man = json.load(f)
    log = manifest_path.parent / (man.get("job_log") or "job_nodes.jsonl")
    lines = []
    if log.is_file():
        for raw in log.read_text().splitlines():
            try:
                x = json.loads(raw)
            except ValueError:
                continue                    # a line cut by a kill: the next one still reads
            if isinstance(x, dict) and x.get("event") in ("moving", "moved"):
                lines.append(x)
    out = []
    for x in lines:
        if x["event"] != "moving":
            continue
        done = any(y["event"] == "moved" and y.get("from") == x.get("from") and y.get("file") == x.get("file")
                   for y in lines)
        src, dst = Path(x["from"]), Path(x["file"])
        if dst.exists() and not src.exists():
            where, how = str(dst), "moved" if done else "moved; its 'moved' line is missing (checked on disk)"
        elif src.exists() and not dst.exists():
            where, how = str(src), ("not moved (checked on disk)" if not done
                                    else "back at its source after the record said moved")
        elif src.exists() and dst.exists():
            where, how = str(dst), "a file at both paths"
        else:
            where, how = None, "at neither path"
        out.append({"job_id": x.get("job_id"), "kind": x.get("kind"), "from": str(src), "to": str(dst),
                    "sha256": x.get("sha256"), "recorded_moved": done, "is_at": where, "status": how})
    if show:
        for m in out:
            print(f"  {TAG} {m['kind']}: job {m['job_id']}'s file is at {m['is_at']} ({m['status']}; "
                  f"sha256 {m['sha256']} when moved)")
    return out


def _states(text):
    if text is None:
        return None
    out = {}
    for item in text.split():
        node, _, value = item.rpartition("=")
        if node:
            out[node] = value
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("decide")
    d.add_argument("--manifest", required=True)
    d.add_argument("--run-dir", required=True)
    d.add_argument("--pulled-nodes", default="")
    d.add_argument("--states", default=None, help="node=value ... from the after-jobs check; omitted = not run")
    sub.add_parser("limit-s")
    a = sub.add_parser("after-rescore")
    a.add_argument("--manifest", required=True)
    a.add_argument("--copies", default=None, help="node=value ... of the second check; omitted = not run")
    a.add_argument("--quiet", action="store_true", help="record only, no WARNING")
    o = sub.add_parser("overran")
    o.add_argument("--manifest", required=True)
    o.add_argument("--rigs", default="")
    o.add_argument("--limit-s", default="")
    mv = sub.add_parser("moves")
    mv.add_argument("--manifest", required=True)
    args = ap.parse_args(argv)
    try:
        if args.cmd == "decide":
            decide(args.manifest, args.run_dir, args.pulled_nodes.split(), _states(args.states))
        elif args.cmd == "limit-s":
            limit_s()
        elif args.cmd == "overran":
            overran(args.manifest, args.rigs, args.limit_s)
        elif args.cmd == "moves":
            moves(args.manifest)
        else:
            after_rescore(args.manifest, _states(args.copies), args.quiet)
    except Stop as e:
        what, todo, details = e.args
        print(f"ERROR: {TAG} Step 3 FAILED, nothing merged: {what}. What to do: {todo}. Details: {details}")
        return 3
    except (OSError, ValueError, KeyError, TypeError) as e:
        print(f"ERROR: {TAG} Step 3 FAILED, nothing merged: the result files could not be sorted by machine. "
              f"What to do: read the Python error in the details and remove its cause, then start Step 3 again. "
              f"Details: {type(e).__name__}: {e}")
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
