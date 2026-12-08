#!/usr/bin/env python3
"""
S172 WINDOW-ANCHOR BRIEF I — §5 MUTATION EVIDENCE
=================================================
The brief's rule, applied literally:

    Prove each mutant actually APPLIED, EXECUTED the mutated path, and REACHED
    the credited assertion. A mutant that dies on import, on class identity, on a
    loader error, or on a TypeError before reaching the mutated line EARNS NO
    CREDIT — report it as an invalid mutant and replace it.

So every mutant here is classified into one of:

    DETECTED  — applied; the credited gate ran to ITS OWN assertion and failed
                there; the assertion text is captured
    SURVIVED  — applied and executed, but the credited gate stayed green.
                A DEFECT IN THE GATE, reported as such.
    INVALID   — did not apply, or died before reaching the credited assertion
                (import error, TypeError, wrong exception type). NO CREDIT.

Each mutant also carries a CLEAN CONTROL: the same gate is run on unmutated source
and must PASS, so a red can never be credited to a gate that was already failing.

Every gate runs in a FRESH INTERPRETER (subprocess), because an already-imported
module would defeat a source mutation and the pass would be meaningless.

[B43] Every mutant is applied inside a pristine TEMP COPY of the repo's
WORKING TREE (committed HEAD overlaid with every tracked file's current
working-tree bytes, uncommitted edits included), and every credited gate runs
against that copy. The tracked tree is never written — not even to "restore"
a tracked file that changed mid-run (the mutant is marked INVALID and the
suite fails loud instead) — and a SIGKILL leaves nothing behind that the next
run's startup sweep does not remove. The suite re-verifies the tracked
targets' sha256 at the end. The overlay refuses to build the temp tree on a
staged rename (`--no-renames` makes the deleted old path visible) or while any
untracked .py exists (named in the refusal), so a tree that does not match
the working tree can never be built silently — each refusal is proven by a
strict test at the top of every run.

CPU-only except where the credited gate itself needs a GPU (G-SEP-1).
"""
from __future__ import annotations

import glob
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from typing import Any, Callable, Dict, List, Optional, Tuple

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

GREEN, RED, YELLOW, RESET = "\033[92m", "\033[91m", "\033[93m", "\033[0m"

_RESULTS: List[Tuple[str, str, str]] = []          # (id, status, detail)


# ---------------------------------------------------------------------------
# running a credited gate in a fresh interpreter
# ---------------------------------------------------------------------------
_DRIVER = r'''
import importlib.util, json, sys, traceback
sys.path.insert(0, %(root)r)
out = {}
# LOAD BY PATH, not as a package. `tests/` has no __init__.py, so
# importlib.import_module("tests.<mod>") raises ModuleNotFoundError and every
# clean control reads as failed — which made the whole framework refuse credit
# for a reason that had nothing to do with any mutant.
try:
    _spec = importlib.util.spec_from_file_location("_brief_i_gates", %(gatefile)r)
    m = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(m)
except BaseException as e:
    print(json.dumps({"phase": "import", "exc": type(e).__name__, "msg": str(e)[:400]}))
    raise SystemExit(0)
for name in %(gates)r:
    try:
        fn = getattr(m, name)
    except AttributeError as e:
        out[name] = {"phase": "lookup", "exc": "AttributeError", "msg": str(e)[:400]}
        continue
    try:
        fn()
        out[name] = {"phase": "ran", "outcome": "PASS"}
    except BaseException as e:
        tb = traceback.extract_tb(sys.exc_info()[2])
        # the frame the failure came from — proof of WHERE it stopped
        last = tb[-1] if tb else None
        out[name] = {"phase": "ran", "outcome": "FAIL",
                     "exc": type(e).__name__, "msg": str(e)[:600],
                     "frame_file": (last.filename if last else None),
                     "frame_fn": (last.name if last else None),
                     "frame_line": (last.lineno if last else None)}
print(json.dumps(out))
'''


def _run_gates(gates: List[str], tree: str) -> Dict[str, Any]:
    code = _DRIVER % {"root": tree,
                      "gatefile": os.path.join(
                          tree, "tests", "test_s172_window_anchor_brief_i.py"),
                      "gates": gates}
    p = subprocess.run([sys.executable, "-c", code], cwd=tree,
                       capture_output=True, text=True, timeout=900)
    line = ""
    for ln in p.stdout.splitlines():
        ln = ln.strip()
        if ln.startswith("{"):
            line = ln
    if not line:
        return {"__driver__": {"phase": "driver", "outcome": "NO-JSON",
                               "stderr": p.stderr[-600:]}}
    return json.loads(line)


def _run_suite(rel: str, tree: str) -> int:
    """Whole-suite subprocess (used where the credited gate IS another suite)."""
    p = subprocess.run([sys.executable, rel], cwd=tree,
                       capture_output=True, text=True, timeout=1800)
    return p.returncode


# ---------------------------------------------------------------------------
# [B43] copy discipline — every mutant is applied inside a pristine TEMP COPY
# of the repo's WORKING TREE (uncommitted edits included) and every credited
# gate runs against that copy. The real tree is NEVER written — not even to
# "restore" a tracked file that changed mid-run — so a SIGKILL at any point
# cannot leave a mutated file behind, and a tracked file changed by something
# else (an editor save, a git checkout) stays changed and fails the suite.
# ---------------------------------------------------------------------------

_TREE_PREFIX = "brief_i_mutants_tree_"
_TRACKED_CHANGES: List[str] = []


# [B43, s128a F4] the longest kill window accepted, in seconds (one day). A kill
# proof needs tens of seconds; time.sleep() itself raises OverflowError above
# ~9.2e9 s (e.g. 1e20), so anything past this cap is a typo, refused at start.
_KILL_WINDOW_MAX_S = 86400.0


def _validated_kill_window(raw: Optional[str] = None,
                           max_s: Optional[float] = None) -> float:
    """[B43] TFM_MUTANT_KILL_WINDOW: unset -> 0.0 (no wait). A value that is not
    a finite number — `inf`, `nan`, `abc`, `1e999` — or that is larger than
    _KILL_WINDOW_MAX_S (e.g. `1e20`, which time.sleep() cannot take) is REFUSED
    with a clear message and a non-zero exit, instead of crashing mid-mutant.
    `raw`/`max_s` are proof seams (default: the environment and the cap)."""
    if raw is None:
        raw = os.environ.get("TFM_MUTANT_KILL_WINDOW", "")
    if max_s is None:
        max_s = _KILL_WINDOW_MAX_S
    if not raw:
        return 0.0
    try:
        hold = float(raw)
    except ValueError:
        hold = float("nan")
    if not math.isfinite(hold) or hold > max_s:
        print(f"{RED}TFM_MUTANT_KILL_WINDOW={raw!r} is not a finite number of at "
              f"most {max_s:g} seconds — REFUSING to run the suite. Unset it for "
              f"no wait, or set it to a finite number of seconds (e.g. 90)."
              f"{RESET}", flush=True)
        print("COMPLETION SENTINEL: FAIL", flush=True)
        raise SystemExit(1)
    return hold


def _mutant_hold():
    """Seam for the kill proof: sleep TFM_MUTANT_KILL_WINDOW seconds (default 0)
    while a mutant is applied to its copy, so a kill test can land mid-mutant.
    With nothing set in the shell this is a no-op."""
    hold = _validated_kill_window()
    if hold > 0:
        time.sleep(hold)


def _own_prefix() -> str:
    """[B43, s128a F6] every temp tree / strict scratch embeds THIS run's pid in
    its NAME, so it is owned from the instant mkdtemp creates it — before the
    RUNNING_PID marker exists (the mkdtemp -> marker gap a concurrent sweep
    could otherwise hit)."""
    return f"{_TREE_PREFIX}p{os.getpid()}_"


def _sweep_stale_temp_trees(tmpdir: Optional[str] = None,
                            honour_name_pid: bool = True):
    """[B43] a SIGKILL leaves the ~78 MB temp clone behind. On start, remove
    stale temp trees with THIS suite's prefix that are older than this run
    (never anything else), and say so. A tree whose NAME pid ([s128a F6]) or
    RUNNING_PID marker names a live pid belongs to a concurrent run and is
    never touched. `tmpdir`/`honour_name_pid` are proof seams."""
    tmp = tmpdir if tmpdir is not None else tempfile.gettempdir()
    name_pid_re = re.compile("^" + re.escape(_TREE_PREFIX) + r"p(\d+)_")
    run_start = time.time()
    removed, live = 0, 0
    for entry in glob.glob(os.path.join(tmp, _TREE_PREFIX + "*")):
        if not os.path.isdir(entry) or os.path.islink(entry):
            continue
        try:
            nm = name_pid_re.match(os.path.basename(entry))
            if (honour_name_pid and nm
                    and os.path.isdir(f"/proc/{nm.group(1)}")):
                live += 1
                continue
            marker = os.path.join(entry, "RUNNING_PID")
            if os.path.isfile(marker):
                try:
                    pid = int(io.open(marker, encoding="ascii").read().strip() or "0")
                except ValueError:
                    pid = 0
                if pid > 0 and os.path.isdir(f"/proc/{pid}"):
                    live += 1
                    continue
            if os.path.getmtime(entry) >= run_start:
                continue
            shutil.rmtree(entry, ignore_errors=True)
            print(f"[B43] removed stale temp tree from an earlier run (likely a "
                  f"SIGKILL): {entry}", flush=True)
            removed += 1
        except OSError:
            continue
    if removed or live:
        print(f"[B43] temp sweep: removed {removed} stale tree(s); {live} tree(s) "
              f"of a live concurrent run left untouched", flush=True)
    return removed, live


def _untracked_py_files(root: str) -> List[str]:
    """[B43] untracked, non-ignored .py files in `root`. The temp tree carries
    committed HEAD plus every TRACKED file's working-tree bytes — an untracked
    .py would be MISSING from the temp tree without a word (it never appears
    in `git diff`), so the suite refuses to run while any exist, naming them."""
    p = subprocess.run(["git", "-C", root, "ls-files", "-o",
                        "--exclude-standard", "-z"],
                       capture_output=True, timeout=120)
    if p.returncode != 0:
        raise RuntimeError(f"B43: cannot list untracked files — refusing to "
                           f"build a temp tree: {p.stderr[-400:]}")
    names = p.stdout.decode("utf-8", "replace").split("\0")
    return sorted(f for f in names if f and f.endswith(".py"))


def _build_temp_tree(root: str = _ROOT) -> str:
    """A pristine temp copy of THIS REPO'S WORKING TREE: committed HEAD plus
    every tracked file's CURRENT working-tree bytes (uncommitted and staged
    edits included), so a mutation proof sees the tree as it is — never just
    the last commit. No fallback path mutates the real tree: if the copy
    cannot be built the suite fails loud instead."""
    # [B43] an untracked .py would be MISSING from the temp tree (the clone
    # carries committed HEAD plus tracked-file overlays only) — refuse while
    # any exist, naming them, instead of silently building a tree that does
    # not match the working tree.
    untracked_py = _untracked_py_files(root)
    if untracked_py:
        shown = (", ".join(untracked_py[:8])
                 + (", ..." if len(untracked_py) > 8 else ""))
        raise RuntimeError(
            f"B43: {len(untracked_py)} untracked .py file(s) exist in the "
            f"working tree and would be silently MISSING from the temp tree — "
            f"refusing to run. `git add` them or remove them: {shown}")
    d = tempfile.mkdtemp(prefix=_own_prefix())          # [s128a F6] pid in name
    # [B43] ownership marker: the startup sweep skips a tree whose pid is
    # alive, so a concurrent run's tree is never removed.
    io.open(os.path.join(d, "RUNNING_PID"), "w", encoding="ascii").write(
        str(os.getpid()))
    tree = os.path.join(d, "tree")
    p = subprocess.run(["git", "clone", "--shared", "-q", root, tree],
                       capture_output=True, text=True, timeout=600)
    if p.returncode != 0:
        shutil.rmtree(d, ignore_errors=True)
        raise RuntimeError(f"B43: temp clone failed — refusing to mutate the "
                           f"real tree: {p.stderr[-400:]}")
    if os.path.realpath(tree) == os.path.realpath(root):
        shutil.rmtree(d, ignore_errors=True)
        raise RuntimeError("B43 guard: the temp tree resolves to the real tree")
    # ---- overlay the WORKING TREE onto the clone ----------------------------
    # `git clone --shared` copies committed HEAD only. Every tracked file whose
    # working-tree bytes differ from HEAD (uncommitted edits, staged changes)
    # is copied over the clone, so the mutation proof exercises exactly what
    # the working tree runs. `--no-renames`: with rename detection on (git's
    # default) a staged rename lists ONLY the new path and the old file stays
    # in the clone silently; with it off the rename is a deletion plus an
    # addition, and the deleted old path hits the refusal below.
    diff = subprocess.run(["git", "-C", root, "diff", "HEAD", "--no-renames",
                           "--name-only", "-z"], capture_output=True,
                          timeout=120)
    if diff.returncode != 0:
        shutil.rmtree(d, ignore_errors=True)
        raise RuntimeError(f"B43: cannot enumerate working-tree changes — "
                           f"refusing to build a temp tree: {diff.stderr[-400:]}")
    rels = [f for f in diff.stdout.decode("utf-8", "replace").split("\0") if f]
    for rel in rels:
        src = os.path.join(root, rel)
        dst = os.path.join(tree, rel)
        if not os.path.isfile(src):
            shutil.rmtree(d, ignore_errors=True)
            raise RuntimeError(
                f"B43: tracked file {rel} differs from HEAD but is not a file in "
                f"the working tree (deleted?) — refusing to build a temp tree "
                f"that cannot match the working tree")
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(src, dst)
    if rels:
        shown = ", ".join(rels[:6]) + (", ..." if len(rels) > 6 else "")
        print(f"[B43] temp tree overlays {len(rels)} working-tree file(s) that "
              f"differ from HEAD: {shown}", flush=True)
    return tree


def _strict_scratch(tag: str) -> str:
    """[B43 strict] a scratch CLONE of the real repo for the refusal proofs.
    Same temp-dir prefix and pid marker as the main tree, so the startup sweep
    treats it the same way; the real tree is never touched."""
    d = tempfile.mkdtemp(prefix=_own_prefix() + "strict_" + tag + "_")  # [s128a F6]
    io.open(os.path.join(d, "RUNNING_PID"), "w", encoding="ascii").write(
        str(os.getpid()))
    return d


def _strict_rename_refusal() -> None:
    """[B43 strict] RISK-1 proof: a STAGED RENAME in the source tree must
    refuse the temp-tree build. With rename detection on (git's default) the
    overlay listed only the new path and the old file stayed in the temp tree
    silently; `--no-renames` makes the old path a deletion, which hits the
    loud refusal. The proof runs in a scratch clone — the real tree is never
    touched."""
    d = _strict_scratch("rename")
    try:
        scratch = os.path.join(d, "repo")
        p = subprocess.run(["git", "clone", "--shared", "-q", _ROOT, scratch],
                           capture_output=True, text=True, timeout=600)
        if p.returncode != 0:
            raise AssertionError(f"strict rename: scratch clone failed: "
                                 f"{p.stderr[-300:]}")
        p = subprocess.run(["git", "-C", scratch, "mv", "README.md",
                            "README_renamed.md"],
                           capture_output=True, text=True, timeout=120)
        if p.returncode != 0:
            raise AssertionError(f"strict rename: git mv failed: {p.stderr[-300:]}")
        try:
            _build_temp_tree(root=scratch)
        except RuntimeError as e:
            msg = str(e)
            if "README.md" not in msg or "deleted" not in msg:
                raise AssertionError(
                    f"strict rename: refusal does not name the deleted old "
                    f"path: {msg[:200]}")
            print(f"  [{GREEN}PASS{RESET}] B43 strict: staged rename refused — "
                  f"{msg[:150]}", flush=True)
            return
        raise AssertionError("strict rename: staged rename was NOT refused — the "
                             "temp tree was built from a tree with a renamed "
                             "tracked file")
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _strict_untracked_refusal() -> None:
    """[B43 strict] RISK-2 proof: an untracked .py in the source tree must
    refuse the run (it would be silently MISSING from the temp tree — it never
    appears in `git diff`), and the refusal must name it. The proof runs in a
    scratch clone — the real tree is never touched."""
    d = _strict_scratch("untracked")
    try:
        scratch = os.path.join(d, "repo")
        p = subprocess.run(["git", "clone", "--shared", "-q", _ROOT, scratch],
                           capture_output=True, text=True, timeout=600)
        if p.returncode != 0:
            raise AssertionError(f"strict untracked: scratch clone failed: "
                                 f"{p.stderr[-300:]}")
        io.open(os.path.join(scratch, "tests", "untracked_helper.py"),
                "w", encoding="utf-8").write("# untracked .py\n")
        try:
            _build_temp_tree(root=scratch)
        except RuntimeError as e:
            msg = str(e)
            if "untracked_helper.py" not in msg:
                raise AssertionError(
                    f"strict untracked: refusal does not name the untracked "
                    f"file: {msg[:200]}")
            print(f"  [{GREEN}PASS{RESET}] B43 strict: untracked .py refused — "
                  f"{msg[:150]}", flush=True)
            return
        raise AssertionError("strict untracked: an untracked .py was NOT refused "
                             "— the temp tree was built without it")
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _verify_temp_tree_targets(tree: str, targets: List[str]) -> bool:
    """[B43] the temp tree must carry the WORKING TREE's bytes for every
    mutation target. Print both sha256s per target and assert equality — a
    mismatch means the proof would run on the wrong bytes, so it is refused."""
    import hashlib as _hl
    ok = True
    print(f"\n-- [B43] temp tree vs working tree: {len(targets)} mutation "
          f"target(s), sha256 --")
    for t in targets:
        wt = _hl.sha256(io.open(os.path.join(_ROOT, t), "rb").read()).hexdigest()
        tt = _hl.sha256(io.open(os.path.join(tree, t), "rb").read()).hexdigest()
        match, colour = ("OK", GREEN) if wt == tt else ("MISMATCH", RED)
        print(f"  [{colour}{match}{RESET}] {t}")
        print(f"        worktree {wt}")
        print(f"        temp     {tt}")
        if wt != tt:
            ok = False
    return ok


def _flag_tracked_change(msg: str):
    """[B43] a tracked file changed during a mutant. Print it and remember it
    for main()'s loud end-of-run report. The file is NEVER written back — the
    change stays put for the human (or their git checkout) to see."""
    print(f"{RED}B43 TRACKED-FILE CHANGE: {msg} — the file is NOT restored; "
          f"fix it in the working tree, then re-run.{RESET}", flush=True)
    _TRACKED_CHANGES.append(msg)


def _guard_copy_target(tree: str, target: str) -> str:
    """Refuse a mutation target that does not resolve INSIDE the temp tree
    (absolute targets and `..` escapes are how a broken copy step reaches a
    tracked file). Returns the resolved copy path."""
    copy_abs = os.path.realpath(os.path.join(tree, target))
    tree_abs = os.path.realpath(tree)
    if os.path.commonpath([tree_abs, copy_abs]) != tree_abs:
        raise AssertionError(
            f"B43 guard: mutation target {target!r} escapes the temp tree — "
            f"refusing to write {copy_abs}")
    return copy_abs


# ---------------------------------------------------------------------------
# mutation application
# ---------------------------------------------------------------------------
class Mutant:
    def __init__(self, mid, target, credited, description,
                 edits=None, fn=None, suites=None, invalid_reason=None):
        self.id = mid
        self.target = target                 # repo-relative file, or None
        self.credited = credited or []       # gate function names
        self.suites = suites or []           # whole suites, if that is the gate
        self.description = description
        self.edits = edits or []             # [(old, new)]
        self.fn = fn                         # callable(text) -> text
        self.invalid_reason = invalid_reason

    def apply(self, tree: str) -> str:
        path = _guard_copy_target(tree, self.target)
        text = io.open(path, encoding="utf-8").read()
        new = text
        for old, rep in self.edits:
            n = new.count(old)
            if n != 1:
                raise AssertionError(
                    f"{self.id}: mutation hunk matched {n} times, expected exactly 1 "
                    f"— the mutant DID NOT APPLY cleanly:\n{old[:160]!r}")
            new = new.replace(old, rep, 1)
        if self.fn is not None:
            new = self.fn(new)
        if new == text:
            raise AssertionError(f"{self.id}: mutation produced no change")
        io.open(path, "w", encoding="utf-8").write(new)
        print(f"[MUTANT-APPLIED {self.id.strip()} {self.target}]", flush=True)
        return text


def _record(mid, status, detail):
    _RESULTS.append((mid, status, detail))
    colour = {"DETECTED": GREEN, "SURVIVED": RED, "INVALID": YELLOW}[status]
    print(f"  [{colour}{status:<8}{RESET}] {mid}  {detail}")


def run_mutant(m: Mutant, controls: Dict[str, Any], tree: str):
    if m.invalid_reason:
        _record(m.id, "INVALID", m.invalid_reason)
        return

    # ---- clean control: every credited gate must be GREEN before we mutate ---
    for g in m.credited:
        c = controls.get(g, {})
        if c.get("outcome") != "PASS":
            _record(m.id, "INVALID",
                    f"clean control for {g} is not green ({c.get('outcome')}), so a "
                    f"red under mutation would be unattributable")
            return

    tracked = None
    _tracked_before = None
    path = None
    backup = None
    rec_idx = len(_RESULTS)
    try:
        # [B43] the target guard runs FIRST, before any filesystem access, so a
        # target that escapes the temp tree (absolute path or `..`) is refused
        # before the tracked file is even opened.
        if m.target:
            path = _guard_copy_target(tree, m.target)
            tracked = os.path.join(_ROOT, m.target)
            import hashlib as _hl
            _tracked_before = _hl.sha256(io.open(tracked, "rb").read()).hexdigest()
        backup = m.apply(tree)                                # raises if not exactly-1
        _mutant_hold()
        # ---- [B43] the copy step must never have touched the tracked file ----
        if tracked is not None:
            _tracked_after = _hl.sha256(io.open(tracked, "rb").read()).hexdigest()
            if _tracked_after != _tracked_before:
                # NEVER write the tracked file — no "restore". The mutant is
                # INVALID and the change stays put for the human to see.
                _flag_tracked_change(
                    f"during mutant {m.id.strip()}: {m.target} "
                    f"({_tracked_before[:12]}... -> {_tracked_after[:12]}...)")
                raise AssertionError(
                    f"B43 guard: the tracked file {m.target} changed during the "
                    f"mutant — NOT restored (B43 never writes a tracked file), "
                    f"refusing credit")
        applied_note = f"applied to a temp copy of {m.target}"
        if m.credited:
            res = _run_gates(m.credited, tree)
            if "__driver__" in res:
                _record(m.id, "INVALID",
                        f"driver produced no result: {res['__driver__'].get('stderr','')[:200]}")
                return
            # [s128a F8] the driver reports an import death at the TOP level
            # ({"phase": "import", ...}, no gate keys) — check it on `res`,
            # where it actually appears.
            if res.get("phase") == "import":
                _record(m.id, "INVALID",
                        f"module died on IMPORT ({res.get('exc')}) — the mutated "
                        f"line never executed, no credit")
                return
            caught, notes = [], []
            for g in m.credited:
                r = res.get(g, {})
                if r.get("outcome") == "PASS":
                    notes.append(f"{g}: SURVIVED")
                    continue
                exc = r.get("exc")
                if exc != "AssertionError":
                    notes.append(f"{g}: died on {exc} in {r.get('frame_fn')} — "
                                 f"not the credited assertion")
                    continue
                caught.append(g)
                notes.append(f"{g}: AssertionError in {r.get('frame_fn')}"
                             f":{r.get('frame_line')} -> {r.get('msg','')[:150]!r}")
            if not caught:
                status = "SURVIVED" if any("SURVIVED" in n for n in notes) else "INVALID"
                _record(m.id, status, f"{applied_note}; " + " | ".join(notes))
                return
            _record(m.id, "DETECTED",
                    f"{applied_note}; caught by {', '.join(caught)}; " + " | ".join(notes))
            return

        # ---- credited gate is a whole suite --------------------------------
        rcs = {s: _run_suite(s, tree) for s in m.suites}
        red = [s for s, rc in rcs.items() if rc != 0]
        if not red:
            _record(m.id, "SURVIVED", f"{applied_note}; suites stayed green: {rcs}")
        else:
            _record(m.id, "DETECTED", f"{applied_note}; suites RED: {red}")
    except AssertionError as e:
        _record(m.id, "INVALID", str(e)[:300])
    finally:
        if backup is not None and path is not None:
            io.open(path, "w", encoding="utf-8").write(backup)
        if tracked is not None:
            import hashlib as _hl2
            now = _hl2.sha256(io.open(tracked, "rb").read()).hexdigest()
            if now != _tracked_before:
                # [B43] the tracked file changed and is NEVER written back. If
                # the mutant was credited before the change was seen (change
                # landed during the gate run), withdraw that credit: a mutant
                # is only valid while its tracked target stays byte-identical.
                _flag_tracked_change(
                    f"after mutant {m.id.strip()}: {m.target} "
                    f"({_tracked_before[:12]}... -> {now[:12]}...)")
                if rec_idx < len(_RESULTS) and _RESULTS[rec_idx][1] != "INVALID":
                    _RESULTS[rec_idx] = (m.id, "INVALID",
                        f"tracked file {m.target} changed during the mutant — NOT "
                        f"restored, the recorded verdict is withdrawn")
                    print(f"  [{YELLOW}INVALID{RESET}] {m.id}  {_RESULTS[rec_idx][2]}")
                # no exception here: the remaining mutants still run and main()'s
                # end-of-run check fails the suite loudly on the same fact.


# ---------------------------------------------------------------------------
# the 14 mutants
# ---------------------------------------------------------------------------
W = "miner/range_miner_worker.py"
C = "miner/range_miner_coordinator.py"
N = "miner/range_miner_npz_writer.py"


def _kernel_byte(text: str) -> str:
    """M11 — insert bytes inside a REAL kernel body.

    THE FIRST FORM WAS INVALID AND IS RECORDED AS SUCH, NOT SILENTLY SWAPPED.
    It searched for the literal "kernel_source" and mutated the next triple
    quote it found. But `kernel_source` is a dict KEY pointing at a module
    constant -- `'kernel_source': XORSHIFT32_KERNEL` -- so the mutation landed
    on an unrelated docstring, NO kernel_source string changed, and
    G-ABI-FROZEN was correct to stay green. The mutant never executed the path
    it was credited against, so it earned no credit as an invalid mutant.

    This form targets a `*_KERNEL = r'\'\'` constant -- the actual kernel body --
    and ASSERTS the target was found, so a future rename makes M11 INVALID
    rather than silently vacuous."""
    m = re.search(r"^([A-Z0-9_]+_KERNEL) = r" + chr(39) * 3, text, re.M)
    assert m, "no *_KERNEL constant found -- M11 has no valid target"
    return text[:m.end()] + "\n// mutant\n" + text[m.end():]


# ---------------------------------------------------------------------------
# WHY M14 BECAME TWO MUTANTS (M14 + M15)
# ---------------------------------------------------------------------------
# The brief credits M14 to G-SEP-1 AND G-NO-FUSED. That dual credit cannot hold:
# the two gates assert the same property at DIFFERENT LEVELS — G-SEP-1 on the real
# `SieveExecutor.execute` path, G-NO-FUSED at the builder/BuildContext level — so
# a single mutation can only ever reach one of them, and crediting it to both
# would have produced a mutant that one gate structurally could not catch. That is
# the shape this suite exists to refuse, so the mutant is SPLIT rather than the
# credit widened:
#
#   M14  one-line fusion at the EXECUTE seam (+ the pin that exists only because
#        of the separation)            -> credited to G-SEP-1
#   M15  STRUCTURAL: put the anchor into BuildContext and emit it as a ScalarArg
#                                      -> credited to G-NO-FUSED
#
# M15 exists because G-NO-FUSED is AC5's repo-level proof and, without it, its
# non-vacuity rested on its own construction rather than on a mutant — which is
# precisely the "green on a fact it does not check" risk this brief keeps finding.
MUTANTS = [
    Mutant("M1 ", W, ["gate_domain_1_out_of_domain", "gate_domain_2_coordinator_side"],
           "restore the silent clamp",
           edits=[("    derived_max = n - window_size\n"
                   "    anchor = int(window_anchor)\n"
                   "    if anchor < 0 or anchor > derived_max:",
                   "    derived_max = n - window_size\n"
                   "    anchor = max(0, min(int(window_anchor), n - window_size))\n"
                   "    if False:")]),
    Mutant("M2 ", W, ["gate_reject_3_no_default"],
           "reinstate payload.get('window_anchor', 0)",
           edits=[('        window_anchor = require_window_anchor(\n'
                   '            payload, where="ResidueResolver.resolve")',
                   '        window_anchor = payload.get("window_anchor", 0)')]),
    Mutant("M3 ", W, ["gate_reject_1_legacy_key", "gate_reject_2_no_mapping"],
           "accept AND map offset -> window_anchor (also G-REJECT-2's injection proof)",
           edits=[('    if _LEGACY_OFFSET_KEY in (payload or {}):',
                   '    if False:'),
                  ('def require_window_anchor(payload: Dict[str, Any], *, where: str) -> int:\n'
                   '    """THE reader for `window_anchor` — the host-side residue-window start index."""\n'
                   '    return _require_int_key(payload, "window_anchor", where=where)',
                   'def require_window_anchor(payload: Dict[str, Any], *, where: str) -> int:\n'
                   '    """THE reader for `window_anchor` — the host-side residue-window start index."""\n'
                   '    if "window_anchor" not in payload and "offset" in payload:\n'
                   '        return int(payload["offset"])\n'
                   '    return _require_int_key(payload, "window_anchor", where=where)')]),
    Mutant("M4 ", W, ["gate_cap_3_phase_rejection"],
           "add java_lcg_hybrid to PHASE_CAPABLE_VARIANTS",
           edits=[('    "lcg32_hybrid",            # inline int32, position 17 of 17',
                   '    "lcg32_hybrid", "java_lcg_hybrid",   # MUTANT'),
                  ('    "java_lcg_hybrid", "minstd_hybrid", "xorshift32_hybrid", "xorshift128_hybrid",',
                   '    "minstd_hybrid", "xorshift32_hybrid", "xorshift128_hybrid",')]),
    Mutant("M5 ", W, ["gate_cap_1_arity", "gate_cap_4_pinned_delivery"],
           "drop the phase arg from _generator_phase_tail",
           edits=[('    return [ScalarArg(ctx.generator_phase, "int32")]\n\n\ndef _reverse_hybrid_tail',
                   '    return []\n\n\ndef _reverse_hybrid_tail')]),
    Mutant("M6 ", W, ["gate_cap_1_arity"],
           "move the phase arg one position earlier in build_lcg32",
           edits=[('            ScalarArg(ctx.params.get("m", 0xFFFFFFFF), "uint32"),\n'
                   '            ScalarArg(ctx.generator_phase, "int32"),',
                   '            ScalarArg(ctx.generator_phase, "int32"),\n'
                   '            ScalarArg(ctx.params.get("m", 0xFFFFFFFF), "uint32"),')]),
    Mutant("M7 ", W, ["gate_domain_3_session_scoped"],
           "compute derived_max BEFORE the session filter",
           edits=[('    if sessions:\n'
                   '        data = [e for e in data if e.get("session") in sessions]\n'
                   '    n = len(data)',
                   '    _pre = len(data)\n'
                   '    if sessions:\n'
                   '        data = [e for e in data if e.get("session") in sessions]\n'
                   '    n = _pre')]),
    Mutant("M8 ", None, [], "set the control_era ceiling to 149",
           invalid_reason=(
               "INVALID BY SCOPE — the scope argument, not just the label. "
               "THE MUTATION HAS NO BRIEF-I CODE SITE TO APPLY TO: `control_era`'s "
               "ceiling lives on the ERA-RESOLUTION surface, and v1.1 §4.2 places "
               "era subdomains with the Optuna/optimizer surface, which §3's "
               "firewall assigns to Brief II. At Brief I no production expression "
               "computes a control-era bound, so there is no line to mutate — this "
               "is an ABSENT TARGET, not a skipped test and not a gate that failed "
               "to catch something. G-ENVELOPE is correspondingly scoped to the "
               "bound ARITHMETIC (it asserts anchor 149 is NOT inside "
               "[0, min(100, N-w)], and that 149 = 100+50-1 is the record-envelope "
               "ceiling), which is the half of Q4 that carries the category error. "
               "CARRY-FORWARD: the era-ceiling mutant TRANSFERS TO BRIEF II with the "
               "era-resolution work and must be run there against the real bound; "
               "the coverage gap is inherited deliberately, not lost.")),
    Mutant("M9 ", N, ["gate_tuple", "gate_phase5_seam"],
           "revert _CONTEXT_FIELDS to 'offset'",
           edits=[('    "trial_number", "window_size", "window_anchor", "generator_phase",',
                   '    "trial_number", "window_size", "offset", "generator_phase",')]),
    Mutant("M10", "coordinator.py", ["gate_legacy_2_routes_closed"],
           "re-enable one legacy dispatch route",
           edits=[('            elif job.search_type == \'reverse_sieve\':\n'
                   '                # [WINDOW-ANCHOR BRIEF I §2.4] Route CLOSED.\n'
                   '                raise RuntimeError(',
                   '            elif job.search_type == \'reverse_sieve\':\n'
                   '                # [WINDOW-ANCHOR BRIEF I §2.4] Route CLOSED.\n'
                   '                _MUTANT_DISABLED = (')]),
    Mutant("M11", "prng_registry.py", ["gate_abi_frozen"],
           "change one byte of one kernel_source", fn=_kernel_byte),
    Mutant("M12", C, [], "add a new def to range_miner_coordinator.py",
           suites=["tests/test_s172_r1_drain_remedy.py",
                   "tests/test_s172_mp1_drain_attribution.py"],
           edits=[("class MinerLedger:",
                   "def _mutant_new_definition():\n    return 42\n\n\nclass MinerLedger:")]),
    Mutant("M13", C, ["gate_sep_3_public_schema_fail_closed"],
           "let generator_phase = 3 through the public schema",
           edits=[("        if int(generator_phase) != 0:", "        if False:")]),
    # M14'S FIRST FORM WAS INVALID and is recorded as such: a single hunk fusing
    # the anchor into generator_phase was caught by production's v1 POLICY PIN
    # (GeneratorPhaseNotPermittedError) BEFORE G-SEP-1 reached its assertion --
    # good news about production, but the mutant never exercised the credited
    # path. F-4 returning means BOTH halves of the separation revert at that
    # seam, since the pin exists only because of the separation.
    Mutant("M14", W, ["gate_sep_1_anchor_moves_args_do_not"],
           "make the anchor reach a kernel scalar (F-4 returns, pin reverted)",
           edits=[('        generator_phase = require_generator_phase(\n'
                   '            assign.payload, where="SieveExecutor.execute")',
                   '        generator_phase = require_window_anchor(\n'
                   '            assign.payload, where="SieveExecutor.execute")'),
                  ('        assert_generator_phase_permitted(assign.family_name, generator_phase)',
                   '        pass  # MUTANT: the v1 pin reverts with the separation')]),
    # M15 — the STRUCTURAL fusion mutant. Adds the host-side anchor to the
    # DEVICE-side build context and emits it as a kernel scalar: F-4's exact
    # architecture, reintroduced. The field carries a DEFAULT so every existing
    # BuildContext construction still works — without it the mutant would die on
    # TypeError at construction and earn no credit.
    Mutant("M15", W, ["gate_no_fused", "gate_cap_1_arity"],
           "STRUCTURAL: anchor enters BuildContext and reaches a kernel scalar",
           edits=[("    n_strategies: int = 0\n    hybrid_threshold: float = 0.0",
                   "    n_strategies: int = 0\n    hybrid_threshold: float = 0.0\n"
                   "    window_anchor: int = 11   # MUTANT: the host anchor, on the device side"),
                  ("    # forward constant: uint64 a, c + generator_phase\n"
                   "    return (\n"
                   "        _constant_prefix(ctx)\n"
                   "        + [\n"
                   "            ScalarArg(ctx.params.get(\"a\", 25214903917), \"uint64\"),\n"
                   "            ScalarArg(ctx.params.get(\"c\", 11), \"uint64\"),\n"
                   "        ]\n"
                   "        + _generator_phase_tail(ctx)\n"
                   "    )",
                   "    # forward constant: uint64 a, c + generator_phase\n"
                   "    return (\n"
                   "        _constant_prefix(ctx)\n"
                   "        + [\n"
                   "            ScalarArg(ctx.params.get(\"a\", 25214903917), \"uint64\"),\n"
                   "            ScalarArg(ctx.params.get(\"c\", 11), \"uint64\"),\n"
                   "            ScalarArg(ctx.window_anchor, \"int32\"),   # MUTANT: fused\n"
                   "        ]\n"
                   "        + _generator_phase_tail(ctx)\n"
                   "    )")]),
]


# ---------------------------------------------------------------------------
# [s128a] B43 harness proofs (Gemini X-B43-TESTFIX R1 findings 4, 5, 6, 8).
# Each runs in a private temp dir or on in-process seams; none touches the
# real /tmp entries of another run or any tracked file.
# ---------------------------------------------------------------------------
def _end_of_run_fails(tracked_changes: List[str], dirty: List[str]) -> bool:
    """[s128a F5] the run fails if ANY tracked target changed during a mutant
    (even if changed back by the end) or is not byte-identical at the end."""
    return bool(tracked_changes) or bool(dirty)


def _dead_pid() -> int:
    """A pid with no /proc entry (no live process can own it right now)."""
    try:
        top = int(io.open("/proc/sys/kernel/pid_max").read().strip())
    except (OSError, ValueError):
        top = 4194304
    for pid in range(top - 1, 1, -1):
        if not os.path.isdir(f"/proc/{pid}"):
            return pid
    raise RuntimeError("no free pid found")


def _proof_kill_window_cap() -> str:
    """[s128a F4] 1e20 refused at start; 90 accepted. Strict mutant: no cap ->
    accepted -> time.sleep overflows mid-mutant."""
    import contextlib
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            _validated_kill_window("1e20")
    except SystemExit as e:
        if e.code != 1 or "REFUSING" not in out.getvalue():
            raise AssertionError(f"kill window: 1e20 refusal wrong (code={e.code})")
    else:
        raise AssertionError("kill window: 1e20 was accepted")
    if _validated_kill_window("90") != 90.0:
        raise AssertionError("kill window: 90 s was not accepted")
    try:
        time.sleep(_validated_kill_window("1e20", max_s=math.inf))
    except OverflowError:
        return "1e20 refused; mutant without the cap overflows time.sleep"
    raise AssertionError("kill window mutant: uncapped 1e20 did not overflow")


def _proof_end_of_run_tracked_changes() -> str:
    """[s128a F5] a tracked change seen mid-run fails the run even when the end
    digests match. Strict mutant: the pre-fix rule (fail on `_dirty` only)
    passes that run."""
    if not _end_of_run_fails(["M1: target changed and changed back"], []):
        raise AssertionError("end of run: a mid-run tracked change did not fail")
    if _end_of_run_fails([], []):
        raise AssertionError("end of run: a clean run failed")
    if not _end_of_run_fails([], ["miner/range_miner_worker.py"]):
        raise AssertionError("end of run: a dirty target did not fail")
    pre_fix = lambda tracked_changes, dirty: bool(dirty)           # noqa: E731
    if pre_fix(["M1: target changed and changed back"], []):
        raise AssertionError("end of run mutant does not discriminate")
    return "mid-run tracked change fails; mutant (dirty-only) would pass it"


def _proof_sweep_name_pid() -> str:
    """[s128a F6] a tree whose NAME carries a live pid is kept even before its
    RUNNING_PID marker exists; a dead-pid tree is removed; a legacy tree with
    a live marker is kept. Strict mutant: ignoring the name pid sweeps it."""
    me, dead = os.getpid(), _dead_pid()
    if f"p{me}_" not in _own_prefix():
        raise AssertionError(f"own prefix lacks the pid: {_own_prefix()}")
    with tempfile.TemporaryDirectory(prefix="s128a_sweep_") as d:
        live = os.path.join(d, f"{_TREE_PREFIX}p{me}_gap1")          # no marker yet
        strict = os.path.join(d, f"{_TREE_PREFIX}p{me}_strict_rename_x_1")
        stale = os.path.join(d, f"{_TREE_PREFIX}p{dead}_old1")
        legacy = os.path.join(d, f"{_TREE_PREFIX}legacy1")
        for x in (live, strict, stale, legacy):
            os.mkdir(x)
        io.open(os.path.join(legacy, "RUNNING_PID"), "w").write(str(me))
        t = time.time() - 3600
        for x in (live, strict, stale, legacy):
            os.utime(x, (t, t))
        removed, kept = _sweep_stale_temp_trees(tmpdir=d)
        for x in (live, strict, legacy):
            if not os.path.isdir(x):
                raise AssertionError(f"sweep removed a live tree: {os.path.basename(x)}")
        if os.path.isdir(stale):
            raise AssertionError("sweep left a dead run's tree")
        _sweep_stale_temp_trees(tmpdir=d, honour_name_pid=False)    # mutant
        if os.path.isdir(live) or os.path.isdir(strict):
            raise AssertionError("sweep mutant (name pid ignored) kept the marker-"
                                 "less live trees — the check does not discriminate")
    return (f"name-pid trees kept before their marker ({kept} live), stale "
            f"removed ({removed}); mutant ignoring the name pid swept them")


def _proof_import_death_is_invalid() -> str:
    """[s128a F8] a mutant whose gate module dies on IMPORT is recorded INVALID
    with the import reason (the driver's top-level {"phase": "import"}), run
    end to end through run_mutant in a throwaway mini tree. The pre-fix check
    (on the per-gate entry) never fired and reported "died on None"."""
    gate_rel = os.path.join("tests", "test_s172_window_anchor_brief_i.py")
    with tempfile.TemporaryDirectory(prefix="s128a_import_") as d:
        os.makedirs(os.path.join(d, "tests"))
        io.open(os.path.join(d, gate_rel), "w", encoding="utf-8").write(
            "def gate_s128a():\n    pass\n")
        m = Mutant("S128A-IMPORT", gate_rel, ["gate_s128a"],
                   "proof: the gate module dies on import",
                   edits=[("def gate_s128a():",
                           "import _s128a_no_such_module\ndef gate_s128a():")])
        before = len(_RESULTS)
        run_mutant(m, {"gate_s128a": {"outcome": "PASS"}}, d)
        got = _RESULTS[before:]
        del _RESULTS[before:]
    if len(got) != 1:
        raise AssertionError(f"import proof: expected 1 record, got {got}")
    _, status, detail = got[0]
    if status != "INVALID" or "died on IMPORT" not in detail \
            or "ModuleNotFoundError" not in detail:
        raise AssertionError(f"import proof: import death not reported as such: "
                             f"{status} {detail[:200]}")
    return f"import death -> INVALID: {detail[:90]}"


_S128A_PROOFS = (_proof_kill_window_cap, _proof_end_of_run_tracked_changes,
                 _proof_sweep_name_pid, _proof_import_death_is_invalid)


def main() -> int:
    print("=" * 78)
    print("S172 WINDOW-ANCHOR BRIEF I — §5 MUTATION EVIDENCE (15 mutants)")
    print("=" * 78)

    # [B43] refuse a non-finite kill window BEFORE any work (RISK guard).
    _validated_kill_window()
    # [B43] sweep stale temp trees left by killed earlier runs (RISK guard).
    _sweep_stale_temp_trees()

    # [B43 strict] the two silent-drift cases the overlay could hide — a
    # staged rename (rename detection would drop the old path from the
    # overlay) and an untracked .py (never in `git diff`) — must each refuse
    # the temp-tree build. A case that does not refuse fails the suite.
    for strict_proof in (_strict_rename_refusal, _strict_untracked_refusal):
        try:
            strict_proof()
        except AssertionError as e:
            print(f"\n{RED}B43 STRICT PROOF FAILED: {e}{RESET}", flush=True)
            print("COMPLETION SENTINEL: FAIL", flush=True)
            return 1
    print(f"[B43] strict overlay refusals: 2/2 passed (staged rename, "
          f"untracked .py)", flush=True)

    # [s128a] B43 harness proofs — a proof that does not hold fails the suite.
    for proof in _S128A_PROOFS:
        try:
            note = proof()
        except AssertionError as e:
            print(f"\n{RED}B43 s128a PROOF FAILED ({proof.__name__}): {e}{RESET}",
                  flush=True)
            print("COMPLETION SENTINEL: FAIL", flush=True)
            return 1
        print(f"  [{GREEN}PASS{RESET}] B43 s128a {proof.__name__}: {note}",
              flush=True)
    print(f"[B43] s128a harness proofs: {len(_S128A_PROOFS)}/"
          f"{len(_S128A_PROOFS)} passed (kill-window cap, end-of-run tracked "
          f"changes, name-pid sweep, import death)", flush=True)

    # [B43] all mutation happens inside a pristine temp copy of the repo's
    # WORKING TREE (uncommitted edits included).
    try:
        tree = _build_temp_tree()
    except RuntimeError as e:
        print(f"\n{RED}{e}{RESET}", flush=True)
        print("COMPLETION SENTINEL: FAIL", flush=True)
        return 1
    _tracked_targets = sorted({m.target for m in MUTANTS if m.target})
    try:
        # [s128a F6] the tree is owned by name from the instant it exists
        if not os.path.basename(os.path.dirname(tree)).startswith(_own_prefix()):
            print(f"\n{RED}B43 VIOLATION: temp tree {os.path.dirname(tree)} does "
                  f"not carry this run's pid prefix {_own_prefix()}{RESET}")
            print("COMPLETION SENTINEL: FAIL")
            return 1
        if not _verify_temp_tree_targets(tree, _tracked_targets):
            print(f"\n{RED}B43 VIOLATION: the temp tree does not carry the "
                  f"working tree's bytes for every target — refusing to run any "
                  f"mutant.{RESET}")
            print("COMPLETION SENTINEL: FAIL")
            return 1
        import hashlib as _hl
        _tracked_sha0 = {t: _hl.sha256(io.open(os.path.join(_ROOT, t), "rb").read())
                         .hexdigest() for t in _tracked_targets}
        gates = sorted({g for m in MUTANTS for g in m.credited})
        print(f"\n-- clean controls: {len(gates)} credited gates on UNMUTATED source "
              f"(temp tree {os.path.basename(os.path.dirname(tree))}) --")
        controls = _run_gates(gates, tree)
        if controls.get("phase") == "import" or "__driver__" in controls:
            print(f"  {RED}CONTROL HARNESS BROKEN{RESET}: {controls}")
            print("COMPLETION SENTINEL: FAIL — no mutant can be credited")
            return 1
        for g in gates:
            r = controls.get(g, {})
            ok = r.get("outcome") == "PASS"
            print(f"  [{GREEN if ok else RED}{'PASS' if ok else 'FAIL'}{RESET}] {g}")

        print(f"\n-- mutants --")
        for m in MUTANTS:
            run_mutant(m, controls, tree)

        # [B43] any tracked file that changed while a mutant was running was
        # NEVER written back — say which, loudly. [s128a F5] and FAIL the run
        # (below), even if the file was changed back before the end-of-run
        # digest check: the mutant ran against a target that moved under it.
        if _TRACKED_CHANGES:
            print(f"\n{RED}B43 VIOLATION: tracked file(s) changed while a mutant "
                  f"was running and were NOT restored:{RESET}", flush=True)
            for msg in _TRACKED_CHANGES:
                print(f"  - {msg}", flush=True)

        # [B43] the real tree must be byte-identical to how it started.
        _dirty = []
        for t in _tracked_targets:
            now = _hl.sha256(io.open(os.path.join(_ROOT, t), "rb").read()).hexdigest()
            if now != _tracked_sha0[t]:
                _dirty.append(t)
        if _dirty:
            print(f"\n{RED}B43 VIOLATION: tracked files changed during the run: "
                  f"{_dirty}{RESET}")
        if _end_of_run_fails(_TRACKED_CHANGES, _dirty):
            print("COMPLETION SENTINEL: FAIL")
            return 1
        print(f"\nB43 copy discipline: {len(_tracked_targets)} tracked targets "
              f"byte-identical after the run (never written)")

        print("\n" + "=" * 78)
        det = [r for r in _RESULTS if r[1] == "DETECTED"]
        inv = [r for r in _RESULTS if r[1] == "INVALID"]
        sur = [r for r in _RESULTS if r[1] == "SURVIVED"]
        print(f"\nDETECTED {len(det)}/{len(MUTANTS)}   INVALID {len(inv)}   SURVIVED {len(sur)}")
        for mid, st, detail in _RESULTS:
            if st != "DETECTED":
                print(f"  {st}: {mid} — {detail[:260]}")
        if sur:
            print("\nSURVIVING MUTANTS ARE GATE DEFECTS — DO NOT COMMIT")
            print("COMPLETION SENTINEL: FAIL")
            return 1
        print("\nCOMPLETION SENTINEL: PASS — every mutant either DETECTED by its credited "
              "gate at its own assertion, or reported INVALID with a stated reason "
              "(pending Team Beta review).")
        return 0
    finally:
        shutil.rmtree(os.path.dirname(tree), ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
