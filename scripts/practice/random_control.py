#!/usr/bin/env python3
"""Random control pools of one practice run: really random pools, sealed and graded beside TFM's own.

run_practice_loop.py starts it (watcher_policies.json, random_control). It writes only below
predictions/random_control/ of the practice stream, with pool_contract's own seal and grader, and nothing
that trains, decides, approves or releases reads that folder:
  master_seed.json          one for each practice run (its workspace), made before the run's first seal
  sealed_pools.jsonl ...    the control pools, their receipts and their grades (pool_grades.jsonl)

  python3 scripts/practice/random_control.py start|seal|grade <workspace> <process id of the program that starts it>
start: make the master seed if no draw of the run is sealed yet, and grade what a stopped run left ungraded.
seal:  behind Step 6 and before the draw is revealed. One uniform ordering of 000 to 999 for the draw, cut at the
       counts of different numbers in TFM's sealed lines of that draw. grade: after the draw is released.
Anything that is not as it must be ends it with one line; that draw's control is then "not recorded".
"""
import ctypes
import os
import random
import re
import secrets
import signal
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[0] = str(ROOT)

import pool_contract as PC  # noqa: E402
from agents import watcher_loop as loop  # noqa: E402
from miner.dataset_authority import resolve_pointer  # noqa: E402

SCHEMA = "tfm.practice.random_control.v1"
ARM = "random_control_k%d"
SEED = "master_seed.json"


def end_with(starter):
    """The kernel ends this program when the one that started it ends (prctl, PR_SET_PDEATHSIG): a restarted run can
    reveal the draw, and one that is left behind must not seal after that. Asked first, so that no end is missed."""
    if ctypes.CDLL(None).prctl(1, ctypes.c_ulong(signal.SIGKILL)) or os.getppid() != int(starter):
        raise SystemExit("the program that started this one has ended")


def identity(marker):
    """The experiment: the fingerprint of the workspace's own marker, as the runner's binding.json holds it."""
    return loop.sha256_obj(marker)


def ordering(master_seed, experiment, date, session):
    """(the draw's own seed, 000 to 999 in the order that seed gives). Neither the global generator nor the stream's."""
    seed = PC.sha256_bytes(PC.canonical_json([master_seed, experiment, date, session]).encode("ascii"))
    order = list(range(PC.DRAW_SPACE))
    random.Random(int(seed, 16)).shuffle(order)
    return seed, order


def master_seed(path, experiment):
    """The run's master seed as it was written down, or an error."""
    body, why = loop.read_json(str(path))
    if body is None:
        raise SystemExit(f"no master seed ({why})")
    if (body.get("schema") != SCHEMA or body.get("experiment") != experiment
            or not re.fullmatch("[0-9a-f]{64}", str(body.get("master_seed")))):
        raise SystemExit("the master seed is damaged or of another experiment")
    return body["master_seed"]


def make_seed(ws, side, experiment):
    side.mkdir(exist_ok=True)
    path = side / SEED
    with PC.file_lock(path):                        # two starts at once make one
        if not path.exists():
            if PC.read_ledger(ws.ledger) or PC.read_ledger(side / loop.LEDGER_NAME):
                raise SystemExit("no master seed, and draws of this run are sealed already: none is made any more")
            loop.write_json_atomic(str(path), {
                "schema": SCHEMA, "experiment": experiment, "workspace": ws.root, "stream_id": ws.stream_id,
                "master_seed": secrets.token_hex(32), "made_at_utc": PC.utc_now_z()})
        master_seed(path, experiment)


def sealed_lines(ledger):
    """[record] of the whole lines that have their receipt."""
    receipts = PC.read_receipts(PC.receipts_path(ledger))
    return [row for number, digest, row, bad in PC.read_ledger(ledger) if not bad and (number, digest) in receipts]


def seal(ws, side, experiment):
    current = resolve_pointer(ws.watch_pointer)
    rows = PC.load_rows(current.path)
    key = PC.next_draw_key(PC.latest_draw_key(rows), loop.practice_sessions(ws.marker, rows))
    at = "%s %s" % key
    known = PC.OutcomeKnown(ws.known_log)
    if known.error or known.known(key) or PC.open_intake_intents(ws.known_log):
        raise SystemExit(f"{at}: the draw is revealed or may be; a control is never made afterwards")
    own = {}                                        # TFM's first sealed line of each pool size
    for row in sealed_lines(ws.ledger):
        if PC.draw_key(row["target"]) == key and row["dataset_sha256"] == current.sha256 \
                and re.fullmatch(r"step6_k\d+", row["arm_id"]):
            own.setdefault(row["arm_id"], row)
    ledger = side / loop.LEDGER_NAME
    there = {row["arm_id"] for row in sealed_lines(ledger) if PC.draw_key(row["target"]) == key}
    draw_seed, order = ordering(master_seed(side / SEED, experiment), experiment, *key)
    made = [PC.build_pool_record(
        arm_id=ARM % row["k_requested"], settings={"control": SCHEMA, "experiment": experiment},
        dataset_sha256=current.sha256, history_rows=rows, target_date=key[0], target_session=key[1],
        pool=order[:row["k_distinct"]], k_requested=row["k_requested"], dataset_version_id=row["dataset_version_id"],
        producer="scripts/practice/random_control.py", pool_order="uniform_random",
        extra={"experiment": experiment, "draw_seed": draw_seed, "beside_record_sha256": row["record_sha256"],
               "program_sha256": PC.sha256_file(__file__)})
        for row in own.values() if row["k_distinct"] and ARM % row["k_requested"] not in there]
    if not any(row["k_distinct"] for row in own.values()):
        raise SystemExit(f"{at}: TFM sealed no pool, so there is no control")
    if made:
        PC.append_sealed(ledger, made)
    return f"{at}: {len(made)} sealed, {len(there)} there already"


def grade(ws, side):
    if not (side / loop.LEDGER_NAME).exists():
        return "nothing sealed"
    current = resolve_pointer(ws.watch_pointer)
    folder = str(Path(current.path).parent)
    out = PC.grade_sealed_ledger(side / loop.LEDGER_NAME, side / loop.GRADES_NAME, current, PC.load_rows(current.path),
                                 search_dirs=[folder], publications=PC.Publications([folder]), outcome_known=ws.known_log)
    return f"{len(out['new'])} graded"


def main(action, root):
    ws = loop.load_workspace(root)
    if not loop.is_practice_workspace(root, {"dataset_pointer": ws.watch_pointer}):     # as for the training history
        raise SystemExit("this is no practice workspace: no control is made")
    side, experiment = Path(ws.ledger_dir) / "random_control", identity(ws.marker)
    if side.is_symlink() or side.is_dir() and any(p.is_symlink() or p.stat().st_nlink != 1 for p in side.iterdir()):
        raise SystemExit("its folder is a link or holds one")
    if action == "seal":
        return seal(ws, side, experiment)
    if action == "start":
        make_seed(ws, side, experiment)
    return grade(ws, side)


if __name__ == "__main__":
    end_with(sys.argv.pop())
    print(main(*sys.argv[1:]))
