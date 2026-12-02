#!/usr/bin/env python3
"""Gates and mutants for scripts/todo_landing_check.py.

CPU only. Every gate builds a small synthetic git repo in a temp dir with a
docs/TODO_CONSOLIDATED.md in the real file's format, then runs the check in it.

    pytest tests/test_todo_landing_check.py         # gates + mutant run
    python3 tests/test_todo_landing_check.py        # same, plain output
    python3 tests/test_todo_landing_check.py --gates-only

The mutant run copies the script, applies one source change per mutant, and
runs every gate against the copy. A mutant is killed when at least one gate
fails. Each check C1-C6 has an "off" mutant (the check is not called: the gate
is red without the check) and one targeted mutant.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
REAL_SCRIPT = os.path.join(os.path.dirname(HERE), "scripts", "todo_landing_check.py")
SCRIPT = REAL_SCRIPT  # swapped per mutant through run_gates(script=...)

TODO = "docs/TODO_CONSOLIDATED.md"

GIT_ENV = dict(
    os.environ,
    GIT_AUTHOR_NAME="fixture", GIT_AUTHOR_EMAIL="fixture@example.invalid",
    GIT_COMMITTER_NAME="fixture", GIT_COMMITTER_EMAIL="fixture@example.invalid",
    GIT_CONFIG_NOSYSTEM="1", HOME=tempfile.gettempdir(),
)


def sh(repo: str, *args: str) -> str:
    r = subprocess.run(["git", *args], cwd=repo, env=GIT_ENV, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {r.stderr}")
    return r.stdout.strip()


def write(repo: str, path: str, text: str) -> None:
    full = os.path.join(repo, path)
    os.makedirs(os.path.dirname(full) or repo, exist_ok=True)
    with open(full, "w", encoding="utf-8") as fh:
        fh.write(text)


def read(repo: str, path: str) -> str:
    with open(os.path.join(repo, path), encoding="utf-8") as fh:
        return fh.read()


def todo_text(cur: str, s0_rows: list[str], s3_rows: list[str] | None = None) -> str:
    s3_rows = s3_rows or ["| [2026-11-30: still OPEN] Some item | TM S1→S2 | OWNER | — | app.py:1 |"]
    return "\n".join([
        "# TFM consolidated to-do list",
        "",
        "State of the public clone at commit `0000000` (fixture).",
        "",
        f"**Brought current 2026-12-01 at `{cur}`** (fixture). Re-checked: section 0.",
        "",
        "TFM is functional mimicry of PRNG output.",
        "",
        "## 0. Build order (owner)",
        "",
        "Intro text, this commit is mentioned in prose only.",
        "",
        "| Item / pos | What | Status | Ruling / record |",
        "|---|---|---|---|",
        *s0_rows,
        "",
        "Not numbered: prose.",
        "",
        "## 1. Summary",
        "",
        "| Status | Entries |",
        "|---|---:|",
        "| OPEN | 1 |",
        "",
        "## 2. Can start today",
        "",
        "## 3. OPEN items",
        "",
        "### (a) Group",
        "",
        "| Item | Sources (first → last) | Waits on | Blocks | Anchor |",
        "|---|---|---|---|---|",
        *s3_rows,
        "",
        "## 4. UNKNOWN items",
        "",
        "## 5. SUPERSEDED items",
        "",
        "## 6. DONE items",
        "",
        "## 7. Sources read, and surfaces unavailable",
        "",
    ])


class Fixture:
    """c0 = app.py + docs/x.md; c1 = to-do file current at c0 (HEAD)."""

    def __init__(self) -> None:
        self.dir = tempfile.mkdtemp(prefix="todo_lc_")
        sh(self.dir, "init", "-q", "-b", "main")
        write(self.dir, "app.py", "x = 1\n")
        write(self.dir, "docs/x.md", "doc\n")
        write(self.dir, "tests/fixtures/f.txt", "fixture\n")
        sh(self.dir, "add", "-A")
        sh(self.dir, "commit", "-q", "-m", "c0")
        self.c0 = sh(self.dir, "rev-parse", "--short=7", "HEAD")
        self.rows = [
            f"| 1 / — | Part A; part B | LANDED `{self.c0}` | `OWNER_RULING_x.txt` |",
            "| 2 / — | One thing | NOT BUILT. Owed: new `tools/new_tool.py` | `OWNER_RULING_y.txt` |",
        ]
        self.set_todo()
        sh(self.dir, "add", "-A")
        sh(self.dir, "commit", "-q", "-m", "c1 todo")

    def set_todo(self, rows=None, s3=None, cur=None) -> None:
        write(self.dir, TODO, todo_text(cur or self.c0, rows if rows is not None else self.rows, s3))

    def commit_all(self, msg: str) -> None:
        sh(self.dir, "add", "-A")
        sh(self.dir, "commit", "-q", "-m", msg)

    def run(self, *args: str, script: str | None = None):
        r = subprocess.run([sys.executable, script or SCRIPT, *args], cwd=self.dir,
                           capture_output=True, text=True, env=GIT_ENV)
        return r.returncode, r.stdout + r.stderr

    def close(self) -> None:
        shutil.rmtree(self.dir, ignore_errors=True)


# ------------------------------------------------------------------- gates
# Each gate takes a script path and raises AssertionError on failure.

def g_clean_passes(s):
    f = Fixture()
    try:
        rc, out = f.run(script=s)
        assert rc == 0 and "pass" in out, out
    finally:
        f.close()


def g_c1_code_without_todo_red(s):
    f = Fixture()
    try:
        write(f.dir, "app.py", "x = 2\n")
        rc, out = f.run(script=s)
        assert rc == 1 and "C1" in out and "app.py" in out, out
    finally:
        f.close()


def g_c1_code_with_other_doc_only_red(s):
    f = Fixture()
    try:
        write(f.dir, "app.py", "x = 2\n")
        write(f.dir, "docs/x.md", "doc changed\n")
        rc, out = f.run(script=s)
        assert rc == 1 and "C1" in out, out
    finally:
        f.close()


def g_c1_code_with_todo_green(s):
    f = Fixture()
    try:
        write(f.dir, "app.py", "x = 2\n")
        write(f.dir, TODO, read(f.dir, TODO) + "\nA new note.\n")
        rc, out = f.run(script=s)
        assert rc == 0 and "C1" not in out, out
    finally:
        f.close()


def g_c1_doc_and_fixture_only_green(s):
    f = Fixture()
    try:
        write(f.dir, "docs/x.md", "doc changed\n")
        write(f.dir, "tests/fixtures/f.txt", "changed\n")
        write(f.dir, "logs/run.txt", "log\n")
        rc, out = f.run(script=s)
        assert rc == 0, out
    finally:
        f.close()


def g_c1_override_green(s):
    f = Fixture()
    try:
        write(f.dir, "app.py", "x = 2\n")
        rc, out = f.run("--no-todo-change-reason", "typo fix, no to-do item", script=s)
        assert rc == 0 and "typo fix, no to-do item" in out, out
        plan = os.path.join(f.dir, "..", os.path.basename(f.dir) + "_plan.txt")
        with open(plan, "w") as fh:
            fh.write("reason from the commit plan file\n")
        try:
            rc, out = f.run("--no-todo-change-reason", plan, script=s)
            assert rc == 0 and "reason from the commit plan file" in out, out
        finally:
            os.remove(plan)
    finally:
        f.close()


def g_c1_staged_new_file_red(s):
    f = Fixture()
    try:
        write(f.dir, "scripts/new.py", "pass\n")
        sh(f.dir, "add", "scripts/new.py")
        rc, out = f.run(script=s)
        assert rc == 1 and "scripts/new.py" in out, out
    finally:
        f.close()


def g_c1_base_flag(s):
    # Landing commit already made: HEAD has code and no to-do change; --base HEAD~1 sees it.
    f = Fixture()
    try:
        write(f.dir, "app.py", "x = 3\n")
        f.commit_all("code only")
        rc, out = f.run(script=s)
        assert rc == 0, out
        rc, out = f.run("--base", "HEAD~1", script=s)
        assert rc == 1 and "C1" in out, out
    finally:
        f.close()


def g_c2_old_row_this_commit_red(s):
    f = Fixture()
    try:
        f.set_todo(rows=f.rows + ["| 3 / — | Thing | LANDED this commit | `R.txt` |"])
        f.commit_all("row with this commit")
        rc, out = f.run(script=s)
        assert rc == 1 and "C2" in out and "line 17" in out, out
    finally:
        f.close()


def g_c2_landing_row_listed_green(s):
    f = Fixture()
    try:
        f.set_todo(rows=f.rows + ["| 3 / — | Thing | LANDED in This Commit | `R.txt` |"])
        rc, out = f.run(script=s)
        assert rc == 0 and "hash to fill in after landing" in out and "line 17" in out, out
    finally:
        f.close()


def g_c3_unresolved_hash_red(s):
    f = Fixture()
    try:
        f.set_todo(rows=f.rows + ["| 3 / — | Thing | landed at `deadbee` | `R.txt` |"])
        rc, out = f.run(script=s)
        assert rc == 1 and "C3" in out and "deadbee" in out, out
    finally:
        f.close()


def g_c3_chained_hash_red(s):
    f = Fixture()
    try:
        f.set_todo(rows=f.rows + [f"| 3 / — | Thing | LANDED `{f.c0}`, `abcdef1` | `R.txt` |"])
        rc, out = f.run(script=s)
        assert rc == 1 and "abcdef1" in out, out
    finally:
        f.close()


def g_c3_scope_green(s):
    # Not after a keyword, or outside section 0: not checked.
    f = Fixture()
    try:
        f.set_todo(
            rows=f.rows + ["| 3 / — | Thing | RECORDED, branch `fedcba9` unlanded | `R.txt` |"],
            s3=["| [OPEN] x | LANDED `1234567` | OWNER | — | a |"],
        )
        rc, out = f.run(script=s)
        assert rc == 0, out
    finally:
        f.close()


def g_c4_missing_line_red(s):
    f = Fixture()
    try:
        write(f.dir, TODO, read(f.dir, TODO).replace("Brought current", "Brought up"))
        rc, out = f.run(script=s)
        assert rc == 1 and "C4" in out and "no 'Brought current" in out, out
    finally:
        f.close()


def g_c4_unresolved_red(s):
    f = Fixture()
    try:
        f.set_todo(cur="1111111")
        rc, out = f.run(script=s)
        assert rc == 1 and "C4" in out and "does not resolve" in out, out
    finally:
        f.close()


def g_c4_not_ancestor_red(s):
    f = Fixture()
    try:
        tree = sh(f.dir, "rev-parse", "HEAD^{tree}")
        orphan = subprocess.run(["git", "commit-tree", tree, "-m", "orphan"], cwd=f.dir, env=GIT_ENV,
                                capture_output=True, text=True, check=True).stdout.strip()[:7]
        f.set_todo(cur=orphan)
        rc, out = f.run(script=s)
        assert rc == 1 and "C4" in out and "not an ancestor" in out, out
    finally:
        f.close()


def g_c4_behind_boundary(s):
    f = Fixture()
    try:
        sh(f.dir, "commit", "-q", "--allow-empty", "-m", "e1")
        sh(f.dir, "commit", "-q", "--allow-empty", "-m", "e2")  # c0 is now 3 behind HEAD
        rc, out = f.run("--max-behind", "3", script=s)
        assert rc == 0, out
        rc, out = f.run("--max-behind", "2", script=s)
        assert rc == 1 and "C4" in out and "3 commits behind" in out, out
        rc, out = f.run(script=s)  # default 15
        assert rc == 0, out
    finally:
        f.close()


def g_c5_landed_multipart_not_built_red(s):
    f = Fixture()
    try:
        rows = [f"| 6 / 5 | Loop; lane 3 | **LANDED** `{f.c0}`. Lane 3 is NOT BUILT | `R.txt` |"]
        f.set_todo(rows=rows)
        rc, out = f.run(script=s)
        assert rc == 1 and "C5 line 15" in out, out
    finally:
        f.close()


def g_c5_partly_and_single_green(s):
    f = Fixture()
    try:
        rows = [
            f"| 6 / 5 | Loop; lane 3 | **PARTLY LANDED** `{f.c0}`. Lane 3 is NOT BUILT | `R.txt` |",
            f"| 7 / 6 | One part only | LANDED `{f.c0}`. Follow-up not built | `R.txt` |",
        ]
        f.set_todo(rows=rows)
        rc, out = f.run(script=s)
        assert rc == 0 and "C5" not in out, out
    finally:
        f.close()


def g_c6_new_file_now_exists_red(s):
    f = Fixture()
    try:
        write(f.dir, "tools/new_tool.py", "pass\n")
        rc, out = f.run("--no-todo-change-reason", "fixture", script=s)
        assert rc == 1 and "C6 line 16" in out and "tools/new_tool.py" in out, out
    finally:
        f.close()


def g_c6_section3_bare_name_red(s):
    f = Fixture()
    try:
        f.set_todo(s3=["| [2026-11-27: NOT BUILT at `abc`] Proposer (`proposer.py`) | TM | REVIEW | — | a |"])
        write(f.dir, "selfplay/proposer.py", "pass\n")
        rc, out = f.run("--no-todo-change-reason", "fixture", script=s)
        assert rc == 1 and "C6" in out and "proposer.py" in out, out
    finally:
        f.close()


def g_c6_cited_lines_green(s):
    f = Fixture()
    try:
        rows = f.rows + ["| 8 / — | Practice | NOT STARTED. Runs only in (`app.py:1-2`), but K6 is not built | `R` |"]
        f.set_todo(rows=rows)
        rc, out = f.run(script=s)
        assert rc == 0 and "C6" not in out, out
    finally:
        f.close()


GATES = [
    g_clean_passes,
    g_c1_code_without_todo_red, g_c1_code_with_other_doc_only_red, g_c1_code_with_todo_green,
    g_c1_doc_and_fixture_only_green, g_c1_override_green, g_c1_staged_new_file_red, g_c1_base_flag,
    g_c2_old_row_this_commit_red, g_c2_landing_row_listed_green,
    g_c3_unresolved_hash_red, g_c3_chained_hash_red, g_c3_scope_green,
    g_c4_missing_line_red, g_c4_unresolved_red, g_c4_not_ancestor_red, g_c4_behind_boundary,
    g_c5_landed_multipart_not_built_red, g_c5_partly_and_single_green,
    g_c6_new_file_now_exists_red, g_c6_section3_bare_name_red, g_c6_cited_lines_green,
]

# (id, old text, new text). "off" = the check's call is removed from main().
MUTANTS = [
    ("M-C1-off", "    f, n = check_c1(a.base, a.include_untracked, reason)\n",
     "    f, n = [], []\n"),
    ("M-C1-any-doc", "    if TODO_PATH in paths:\n",
     "    if any(p.startswith(\"docs/\") for p in paths):\n"),
    ("M-C2-off", "    f, n = check_c2(rows, base_rows_text)\n", "    f, n = [], []\n"),
    ("M-C2-all-landing", "        if r.text not in base_rows_text:\n", "        if True:\n"),
    ("M-C3-off", "    findings += check_c3(rows)\n", ""),
    ("M-C3-first-hash-only", r"(?:\s*,\s*|\s+and\s+)?)+)", r"(?:\s*,\s*|\s+and\s+)?))"),
    ("M-C4-off", "    findings += check_c4(text, a.base, a.max_behind)\n", ""),
    ("M-C4-boundary", "    if behind > max_behind:\n", "    if behind >= max_behind:\n"),
    ("M-C4-no-ancestor", "    if git(\"merge-base\", \"--is-ancestor\", h, base, check=False).returncode != 0:\n",
     "    if False:\n"),
    ("M-C5-off", "    findings += check_c5(rows)\n", ""),
    ("M-C5-two-parts-ok", "        if len(parts) <= 1:\n", "        if len(parts) <= 2:\n"),
    ("M-C6-off", "    findings += check_c6(rows)\n", ""),
    ("M-C6-ignore-cited-lines", "                if m.group(2):\n                    continue\n", ""),
    ("M-C6-exact-path-only", "    if \"/\" not in p and p in basenames:\n", "    if False:\n"),
]


def run_gates(script: str) -> list[tuple[str, str | None]]:
    """Returns (gate name, error or None) for every gate, run side by side."""
    def one(g):
        try:
            g(script)
            return g.__name__, None
        except AssertionError as e:
            return g.__name__, (str(e).strip().splitlines() or ["assert"])[-1][:200]
    with ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as ex:
        return list(ex.map(one, GATES))


def run_mutants() -> list[tuple[str, list[str]]]:
    src = open(REAL_SCRIPT, encoding="utf-8").read()
    work = tempfile.mkdtemp(prefix="todo_lc_mut_")
    results = []
    try:
        for mid, old, new in MUTANTS:
            n = src.count(old)
            if n != 1:
                raise RuntimeError(f"{mid}: pattern found {n} times, expected 1")
            path = os.path.join(work, f"{mid}.py")
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(src.replace(old, new))
            killers = [name for name, err in run_gates(path) if err is not None]
            results.append((mid, killers))
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return results


# ------------------------------------------------------------------- pytest

def _make_test(g):
    def t():
        g(SCRIPT)
    t.__name__ = "test_" + g.__name__[2:]
    return t


for _g in GATES:
    globals()["test_" + _g.__name__[2:]] = _make_test(_g)


def test_every_mutant_killed():
    survivors = [mid for mid, killers in run_mutants() if not killers]
    assert not survivors, f"mutants not killed: {survivors}"


# ------------------------------------------------------------------- script

if __name__ == "__main__":
    res = run_gates(SCRIPT)
    bad = [(n, e) for n, e in res if e]
    for n, e in res:
        print(f"{'PASS' if e is None else 'FAIL'} {n}" + (f": {e}" if e else ""))
    print(f"gates: {len(res) - len(bad)}/{len(res)} pass")
    if "--gates-only" in sys.argv:
        sys.exit(1 if bad else 0)
    mres = run_mutants()
    for mid, killers in mres:
        print(f"{'KILLED' if killers else 'SURVIVED'} {mid}" + (f" by {', '.join(killers)}" if killers else ""))
    killed = sum(1 for _, k in mres if k)
    print(f"mutants: {killed}/{len(mres)} killed")
    sys.exit(1 if bad or killed != len(mres) else 0)
