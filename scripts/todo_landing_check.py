#!/usr/bin/env python3
"""Landing check for docs/TODO_CONSOLIDATED.md.

Owner ruling 2026-12-01 10:02 PST: "Landing check for the todo list."
Run from the repo root at every landing. Standard library only (Python 3.10).

It compares the working tree with --base (the commit being landed on top of,
default HEAD) and checks the to-do file:

  C1  a change to any tracked non-doc file (outside docs/, logs/, tests/fixtures/)
      needs a change to docs/TODO_CONSOLIDATED.md, or an explicit reason given
      with --no-todo-change-reason.
  C2  no table row may say "this commit"; a row changed by this landing may,
      and is listed as "hash to fill in after landing".
  C3  every backticked hash after LANDED / landed / commit / at in section 0
      must resolve to a commit.
  C4  the "Brought current <date> at `<hash>`" line exists near the top, its
      hash resolves and is an ancestor of --base at most --max-behind back.
  C5  a section 0 row with status LANDED and a multi-part "What" cell (parts
      split on ';') must not say NOT BUILT / not built (use PARTLY LANDED).
  C6  a row whose status says NOT BUILT / NOT STARTED must not name a .py or
      .sh file, described as new or absent, that now exists.

Exit 0: no findings. Exit 1: one plain line per finding. Exit 2: usage error.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys

TODO_PATH = "docs/TODO_CONSOLIDATED.md"
DOC_PREFIXES = ("docs/", "logs/", "tests/fixtures/")
CURRENCY_SCAN_LINES = 30
DEFAULT_MAX_BEHIND = 15

HEX_BT = r"`([0-9a-f]{7,40})`"
# A keyword, then one or more backticked hashes joined by ", " or " and ".
LANDING_REF_RE = re.compile(
    r"\b(?:LANDED|landed|commit|at)\s+((?:`[0-9a-f]{7,40}`(?:\s*,\s*|\s+and\s+)?)+)"
)
CURRENCY_RE = re.compile(r"Brought current\s+(\S+)\s+at\s+`([0-9a-f]{7,40})`")
THIS_COMMIT_RE = re.compile(r"\bthis\s+commit\b", re.IGNORECASE)
NOT_BUILT_RE = re.compile(r"NOT BUILT|not built")
STATUS_OPEN_RE = re.compile(r"NOT BUILT|NOT STARTED")
# Group 2 is a ":line" suffix; a row that cites lines of a file says it exists.
SCRIPT_PATH_RE = re.compile(r"`([A-Za-z0-9_./-]+\.(?:py|sh))(:[0-9][0-9,\-]*)?`")
ABSENT_WORDS_RE = re.compile(
    r"\bnew\b|\babsent\b|not built|not started|does not exist|doesn't exist|"
    r"no such|is missing|\bmissing\b|\bowed\b|to be written|not written|"
    r"not yet written|not landed|unlanded",
    re.IGNORECASE,
)
SECTION_RE = re.compile(r"^## (\d+)\.")


# ---------------------------------------------------------------- git helpers

def git(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=check)


def resolves(ref: str) -> bool:
    return git("cat-file", "-e", f"{ref}^{{commit}}", check=False).returncode == 0


def base_file_text(base: str, path: str) -> str | None:
    r = git("show", f"{base}:{path}", check=False)
    return r.stdout if r.returncode == 0 else None


def changed_paths(base: str, include_untracked: bool) -> list[str]:
    out = git("diff", "--name-only", base, "--").stdout.split("\n")
    paths = [p for p in out if p]
    if include_untracked:
        u = git("ls-files", "--others", "--exclude-standard").stdout.split("\n")
        paths += [p for p in u if p]
    return sorted(set(paths))


# ------------------------------------------------------------------ parsing

def split_cells(line: str) -> list[str]:
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    return [c.strip() for c in s.split("|")]


def is_separator(line: str) -> bool:
    return bool(re.fullmatch(r"\|[\s:|-]*\|?", line.strip())) and "-" in line


class Row:
    def __init__(self, lineno: int, text: str, section: int | None, header: list[str]):
        self.lineno = lineno
        self.text = text
        self.section = section
        self.header = header
        self.cells = split_cells(text)

    def cell(self, name: str) -> str | None:
        for i, h in enumerate(self.header):
            if h.strip().lower() == name.lower() and i < len(self.cells):
                return self.cells[i]
        return None

    def status(self) -> str:
        """Status cell (section 0), else the leading [bracket note] of the first cell."""
        st = self.cell("Status")
        if st is not None:
            return st
        first = self.cells[0] if self.cells else ""
        m = re.match(r"\[([^\]]*)\]", first)
        return m.group(1) if m else ""


def parse_rows(text: str) -> list[Row]:
    rows: list[Row] = []
    section: int | None = None
    header: list[str] | None = None
    prev_table = False
    lines = text.split("\n")
    for i, line in enumerate(lines, start=1):
        m = SECTION_RE.match(line)
        if m:
            section = int(m.group(1))
        if line.lstrip().startswith("|"):
            if not prev_table:
                header = split_cells(line)
            elif is_separator(line):
                pass
            else:
                rows.append(Row(i, line, section, header or []))
            prev_table = True
        else:
            prev_table = False
            header = None
    return rows


def strip_markup(s: str) -> str:
    return s.replace("*", "").strip()


# ------------------------------------------------------------------- checks

def check_c1(base: str, include_untracked: bool, reason: str | None) -> tuple[list[str], list[str]]:
    findings, notes = [], []
    paths = changed_paths(base, include_untracked)
    code = [p for p in paths if not p.startswith(DOC_PREFIXES)]
    if not code:
        return findings, notes
    if TODO_PATH in paths:
        return findings, notes
    if reason is not None and reason.strip():
        notes.append(f"C1 override: {TODO_PATH} unchanged; reason given: {reason.strip()}")
        return findings, notes
    shown = ", ".join(code[:5]) + (f" and {len(code) - 5} more" if len(code) > 5 else "")
    findings.append(
        f"C1: {len(code)} non-doc file(s) differ from {base} ({shown}) but {TODO_PATH} "
        f"does not; update the to-do file or pass --no-todo-change-reason"
    )
    return findings, notes


def check_c2(rows: list[Row], base_rows_text: set[str]) -> tuple[list[str], list[str]]:
    findings, notes = [], []
    for r in rows:
        if not THIS_COMMIT_RE.search(r.text):
            continue
        if r.text not in base_rows_text:
            notes.append(f"C2 line {r.lineno}: row says 'this commit': hash to fill in after landing")
        else:
            findings.append(
                f"C2 line {r.lineno}: row says 'this commit' but was not changed by this landing; "
                f"put the real landing hash in"
            )
    return findings, notes


def check_c3(rows: list[Row]) -> list[str]:
    findings = []
    seen: set[tuple[int, str]] = set()
    for r in rows:
        if r.section != 0:
            continue
        for m in LANDING_REF_RE.finditer(r.text):
            for h in re.findall(HEX_BT, m.group(1)):
                if (r.lineno, h) in seen:
                    continue
                seen.add((r.lineno, h))
                if not resolves(h):
                    findings.append(f"C3 line {r.lineno}: landing hash `{h}` does not resolve to a commit")
    return findings


def check_c4(text: str, base: str, max_behind: int) -> list[str]:
    head_lines = text.split("\n")[:CURRENCY_SCAN_LINES]
    m = None
    lineno = 0
    for i, line in enumerate(head_lines, start=1):
        m = CURRENCY_RE.search(line)
        if m:
            lineno = i
            break
    if not m:
        return [f"C4: no 'Brought current <date> at `<hash>`' line in the first {CURRENCY_SCAN_LINES} lines"]
    h = m.group(2)
    if not resolves(h):
        return [f"C4 line {lineno}: currency hash `{h}` does not resolve to a commit"]
    if git("merge-base", "--is-ancestor", h, base, check=False).returncode != 0:
        return [f"C4 line {lineno}: currency hash `{h}` is not an ancestor of {base}"]
    behind = int(git("rev-list", "--count", f"{h}..{base}").stdout.strip())
    if behind > max_behind:
        return [
            f"C4 line {lineno}: currency hash `{h}` is {behind} commits behind {base} "
            f"(limit {max_behind}); bring the file current"
        ]
    return []


def check_c5(rows: list[Row]) -> list[str]:
    findings = []
    for r in rows:
        if r.section != 0:
            continue
        status = strip_markup(r.cell("Status") or "")
        what = r.cell("What") or ""
        if not status.startswith("LANDED"):
            continue
        parts = [p for p in what.split(";") if p.strip()]
        if len(parts) <= 1:
            continue
        if NOT_BUILT_RE.search(r.text):
            findings.append(
                f"C5 line {r.lineno}: status LANDED, 'What' names {len(parts)} parts, and the row says "
                f"not built; use PARTLY LANDED or split the row"
            )
    return findings


def path_exists(p: str, all_files: set[str], basenames: set[str]) -> bool:
    if os.path.exists(p):
        return True
    if "/" not in p and p in basenames:
        return True
    return p in all_files


def check_c6(rows: list[Row]) -> list[str]:
    findings = []
    listing = git("ls-files", "--cached", "--others", "--exclude-standard").stdout.split("\n")
    all_files = {f for f in listing if f}
    basenames = {f.rsplit("/", 1)[-1] for f in all_files}
    for r in rows:
        if not STATUS_OPEN_RE.search(r.status()):
            continue
        # A path counts when its sentence also calls something new or absent and
        # the row does not cite line numbers in it (cited lines mean it exists).
        for sentence in re.split(r"\.\s+|\s\|\s", r.text):
            if not ABSENT_WORDS_RE.search(sentence):
                continue
            for m in SCRIPT_PATH_RE.finditer(sentence):
                p = m.group(1)
                if m.group(2):
                    continue
                if path_exists(p, all_files, basenames):
                    findings.append(
                        f"C6 line {r.lineno}: status says not built/started, but `{p}` "
                        f"(described as new or absent) exists; possible stale row"
                    )
    # de-duplicate, keep order
    out, seen = [], set()
    for f in findings:
        if f not in seen:
            seen.add(f)
            out.append(f)
    return out


# --------------------------------------------------------------------- main

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base", default="HEAD", help="commit being landed on top of (default HEAD)")
    ap.add_argument("--max-behind", type=int, default=DEFAULT_MAX_BEHIND)
    ap.add_argument(
        "--no-todo-change-reason", metavar="TEXT",
        help="C1 override: why the to-do file needs no change; if TEXT is a file, its contents are the reason",
    )
    ap.add_argument("--include-untracked", action="store_true",
                    help="C1 also counts untracked, not-ignored files")
    a = ap.parse_args(argv)

    if not os.path.isdir(".git") and not os.path.isfile(".git"):
        print("error: run from the repo root", file=sys.stderr)
        return 2
    if not resolves(a.base):
        print(f"error: --base {a.base} does not resolve to a commit", file=sys.stderr)
        return 2
    if not os.path.isfile(TODO_PATH):
        print(f"FAIL: {TODO_PATH} is missing from the working tree")
        return 1

    reason = a.no_todo_change_reason
    if reason is not None and os.path.isfile(reason):
        with open(reason, encoding="utf-8") as fh:
            reason = fh.read()

    with open(TODO_PATH, encoding="utf-8") as fh:
        text = fh.read()
    rows = parse_rows(text)
    base_text = base_file_text(a.base, TODO_PATH) or ""
    base_rows_text = {r.text for r in parse_rows(base_text)}

    findings: list[str] = []
    notes: list[str] = []
    f, n = check_c1(a.base, a.include_untracked, reason)
    findings += f
    notes += n
    f, n = check_c2(rows, base_rows_text)
    findings += f
    notes += n
    findings += check_c3(rows)
    findings += check_c4(text, a.base, a.max_behind)
    findings += check_c5(rows)
    findings += check_c6(rows)

    for line in notes:
        print(f"NOTE {line}")
    for line in findings:
        print(f"FAIL {line}")
    if findings:
        print(f"todo landing check: {len(findings)} finding(s) against base {a.base}")
        return 1
    print(f"todo landing check: pass against base {a.base}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
