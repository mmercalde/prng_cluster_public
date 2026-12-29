#!/usr/bin/env python3
"""Count the rows of docs/TODO_CONSOLIDATED.md by section and column, by each row's own words (documents set 5, l236a).
Reads only. Usage: python3 -I count_rows_l236a.py [LIST] [--rows] [--since OLDLIST]
Sections and columns are those of the recount of 2026-12-07 (redrawn 2026-12-10). A row is counted once. Its column is
taken from the newest part of its status that gives a verdict (dated notes newest first, the undated text last):
an explicit "counted X" / "waits on X" / "OPEN (X)" first, then SUPERSEDED, PARKED, open and closed words. An open row
takes its column from a column word in that part, else from the newest older "counted X" that is an open column, else it
is UNKNOWN. A row whose words give no verdict is UNKNOWN. Nothing is guessed: every UNKNOWN is listed with --rows.
l237a: a dated note "[2026-12-26 (documents set 5, corrected): RECORDED|SUPERSEDED|DONE ..." decides first; RECORDED is
counted in the DONE column (as the count of 2026-12-07 counts a record with nothing left to do) and named apart in the
first line printed, which says: open in all (with a column, without), not decided by their words, parked, closed, rows."""
import re
import subprocess
import sys
from collections import Counter

COLS = ["FLEET", "QUESTION", "LEAD-RECOMMENDS", "HAND", "CLEANUP", "REVIEW", "NONE", "PARKED", "DONE", "SUPERSEDED", "UNKNOWN"]
OPENCOLS = COLS[:7]
SECTIONS = [  # (label, heading that starts it)
    ("0 Build order", "## 0. Build order (owner)"),
    ("0b (A) built, not on main", "### (A) Built code and accepted text not on main"),
    ("0b (B) open items and owner questions", "### (B) Open items and owner questions"),
    ("0b (C) evidence held only in scratch", "### (C) Cited evidence held only in scratch"),
    ("3 (a)-(c)", "### (a) "), ("3 (a)-(c)", "### (b) "), ("3 (a)-(c)", "### (c) "),
    ("3 (d)-(e)", "### (d) "), ("3 (d)-(e)", "### (e) "),
    ("3 (f)", "### (f) "),
    ("4 Unknown", "## 4. UNKNOWN items"),
]
ENDS = ("## 1. Summary", "### Duplicates across sources", "## 5. SUPERSEDED items")
W = r"(FLEET|QUESTION|LEAD-RECOMMENDS|HAND|CLEANUP|REVIEW|NONE|PARKED|DONE|SUPERSEDED|UNKNOWN)"
EXPLICIT = [re.compile(p) for p in (
    r"\b[Cc]ount(?:ed|s)(?: as| under| it)? \**" + W + r"\b",
    r"\b(?:[Ss]tays|[Ss]till|[Rr]emains?) (?:open|OPEN),? (?:under |\()\**" + W + r"\b",
    r"\bOPEN,? \(" + W + r"\b",
    r"\b[Ww]aits on:? \**" + W + r"\b",
)]
SUPER = re.compile(r"(?<![\w-])(SUPERSEDED|DROPPED|WITHDRAWN)(?![\w-])")
PARK = re.compile(r"(?<![\w-])(PARKED|SET ASIDE|SUSPENDED|DEFERRED|HELD)(?![\w-])|\bparked (?:by|until)\b")
B, E = r"(?<![\w-])", r"(?![\w-])"
OFF = (r"|^\W*LANDED (?:`\w+`|this commit) \(\d{4}-\d\d-\d\d\), off\b|\bswitch(?:ed)? (?:stays )?off\b|\bthe switch off\b|\bstays? off\b|\bswitch(?:es)? (?:is|are) off\b|"
       r"\bswitched OFF\b|\bdefault off\b|\boff until\b|(?<![\w`-])OFF(?![\w`-])|\bnot started\b|\b[Ss]till (?:needed|open)\b|\bhas not run\b|\bnot exercised\b")
OPENW = re.compile(B + r"(OPEN|NOT BUILT|NOT STARTED|PARTLY|UNLANDED|NOT ON MAIN|BEING BUILT|RUNNING|NOT READ|NOT BACKED UP|"
                   r"ONE COPY|NO DURABLE HOME|NOT PINNED|UNVERIFIED|NOT LANDED|NOT ASSESSED|GAP)" + E +
                   r"|\b(?:stays|still|remains) open\b|\bnot built\b|\bnot landed\b|\b[Ll]eft: " + OFF)
STILL = re.compile(r"\b(?:[Ss]tays|[Ss]till|[Rr]emains?) (?:open|OPEN)\b|\b[Ll]eft: |\bPARTLY\b" + OFF)
CLOSEW = re.compile(B + r"(DONE|CLOSED|LANDED|DECIDED|RULED|ANSWERED|FIXED|RETIRED|REPAIRED|RULE)" + E + r"|^\W*(?:done|closed)\b")
LEAD_CLOSED = re.compile(r"^[\s*]*(DONE|CLOSED|LANDED|DECIDED|RULED|ANSWERED|RETIRED|done by|closed by)" + E)
NOTE5 = re.compile(r"^2026-12-26 \(documents set 5, corrected\): (RECORDED|SUPERSEDED|DONE)(?![\w-])")
COLWORD = re.compile(r"(?<![\w-])(FLEET|HAND|CLEANUP|REVIEW)(?![\w-])")
# Phrases that say what the open remainder waits on, by the definitions of the 2026-12-07 recount. A part that matches
# phrases of two different columns names no single column and the row is UNKNOWN.
PHRASES = [
    ("CLEANUP", re.compile(r"\b(retire|retired|back(?:ed)? ?up|backup|archive|archived|prune|let go|keep or|keep until|"
                           r"keep \(|cryptcheck|Drive copy|Drive upload|copy and check|copy with|copy:|only copy|no copy|"
                           r"worktree|branch(?:es)?)\b", re.I)),
    ("HAND", re.compile(r"owner's hand|by hand|hand-landed|owner edits|owner installs|owner's `git rm`|on the host\b|"
                        r"owner runs|owner lands|his own record")),
    ("QUESTION", re.compile(r"owner decision|owner's decision|owner rules|owner to rule|until the owner rules|"
                            r"ruling of its own|waits for the owner|owner's authori[sz]ation|his authori[sz]ation|"
                            r"owner: (?:TFM or not|where|review|archive)")),
    ("REVIEW", re.compile(r"\bBeta (?:review|round|R\d)|\bTB review|for review\b|ruling request\b")),
    ("FLEET", re.compile(r"\bon the fleet\b|\bfleet run\b|\bnext run\b|needs the rigs|on the rigs\b|real data\b")),
]


def phrase_col(seg):
    t = seg.split("Next:", 1)[1] if "Next:" in seg else seg
    hits = {col for col, rx in PHRASES if rx.search(t)}
    return hits.pop() if len(hits) == 1 else None


DATE = re.compile(r"(20\d\d-\d\d-\d\d)")


_dates = {}


def commit_date(text):
    """The commit date of the first backticked hash that git knows as a commit, else '0000'."""
    for h in re.findall(r"`([0-9a-f]{7,40})`", text[:400]):
        if h not in _dates:
            r = subprocess.run(["git", "show", "-s", "--format=%cs", h + "^{commit}"], capture_output=True, text=True)
            _dates[h] = r.stdout.strip() if r.returncode == 0 else ""
        if _dates[h]:
            return _dates[h]
    return "0000"


def segments(cell):
    """Split a cell into its top-level [notes] and the text between them; newest first by date, undated last."""
    segs, depth, cur = [], 0, ""
    for ch in cell:
        if ch == "[" and depth == 0:
            if cur.strip():
                segs.append(cur)
            cur = ""
        cur += ch
        if ch == "[":
            depth += 1
        elif ch == "]" and depth:
            depth -= 1
            if depth == 0:
                segs.append(cur)
                cur = ""
    if cur.strip():
        segs.append(cur)
    keyed = []
    for n, s in enumerate(segs):
        m = DATE.search(s[:90] if s.startswith("[") else s[:150])  # an undated text that names its date early
        when = m.group(1) if m else (commit_date(s) if not s.startswith("[") else "0000")
        keyed.append((when, -n, s))
    keyed.sort(reverse=True)
    return [s for _, _, s in keyed]


def verdict(seg):
    """('col', X) for an explicit column, ('class', name) for a status class, or None."""
    t = re.sub(r'"[^"]*"', '""', seg.strip("[] "))  # words quoted from elsewhere are not the row's verdict
    m = NOTE5.match(t)
    if m:  # a note of documents set 5, corrected, that takes the row off the list by its proof
        return ("col", "SUPERSEDED" if m.group(1) == "SUPERSEDED" else "DONE", "noted " + m.group(1))
    m = LEAD_CLOSED.match(re.sub(r"^\d{4}-\d\d-\d\d[^:]{0,80}:\s*", "", t))
    if m and not STILL.search(t):  # a status that opens with DONE, CLOSED, LANDED ... is newer than the text after it
        return ("col", "DONE", m.group(1))
    for rx in EXPLICIT:
        m = rx.search(t)
        if m:
            return ("col", m.group(1), m.group(0))
    for rx, name in ((SUPER, "SUPERSEDED"), (PARK, "PARKED")):
        m = rx.search(t)
        if m:
            return ("col", name, m.group(0))
    m = OPENW.search(t)
    if m:
        return ("open", None, m.group(0))
    m = CLOSEW.search(t)
    if m:
        return ("col", "DONE", m.group(0))
    return None


def classify(status, waits=None):
    segs = segments(status)
    for k, seg in enumerate(segs):
        v = verdict(seg)
        if not v:
            continue
        kind, col, why = v
        if kind == "col" and col != "OWNER":
            return col, why
        # open: the column from this part, the waits-on cell, or an older explicit open column
        words = set(COLWORD.findall(seg))
        if waits is not None:
            wc = waits_col(waits)
            if wc:
                return wc, f"{why}; waits on {waits[:40]}"
        if len(words) == 1:
            return words.pop(), f"{why}; says {list(set(COLWORD.findall(seg)))[0]}"
        pc = phrase_col(seg)
        if pc:
            return pc, f"{why}; its words say {pc}"
        for older in segs[k + 1:]:
            for rx in EXPLICIT:
                m = rx.search(older)
                if m and m.group(1) in OPENCOLS:
                    return m.group(1), f"{why}; earlier {m.group(0)}"
        return "UNKNOWN", f"open ({why}), its words name no column"
    if waits is not None:
        wc = waits_col(waits)
        if wc:
            return wc, f"waits on {waits[:40]}"
    return "UNKNOWN", "no verdict in its words"


def waits_col(w):
    w = w.strip()
    v = verdict(w) if w.startswith("[") else None
    if v and v[0] == "col":
        return v[1]
    w = re.sub(r"^(\[[^\]]*\]\s*)+", "", w)
    m = re.match(r"\**(FLEET|REVIEW|NONE|HAND|CLEANUP)\b", w)
    if m:
        return m.group(1)
    if re.match(r"OWNER \((?:credential|file is on the host|ruling text is outside the repo|manifest owner)", w):
        return "HAND"
    return None


def rows_of(text):
    lines = text.split("\n")
    label, out = None, []
    for n, line in enumerate(lines, 1):
        if line.startswith("#"):
            hit = [lab for lab, h in SECTIONS if line.startswith(h)]
            if hit:
                label = hit[0]
            elif line.startswith(ENDS) or line.startswith("## "):
                label = None
            continue
        if label is None or not line.startswith("|") or line.startswith("|---") or line.startswith("| Item"):
            continue
        cells = line.split(" | ")
        name = re.sub(r"\[[^\]]*\]\s*", "", cells[0][2:]).strip()[:70]
        if label.startswith("3 "):
            col, why = classify(cells[0][2:], waits=cells[2])
        elif label.startswith("4 "):
            col, why = classify(cells[0][2:])
            if col not in ("DONE", "SUPERSEDED", "PARKED"):
                col, why = "UNKNOWN", "section 4: not settled"
        else:
            status = " | ".join(cells[2:-1]) if len(cells) >= 4 else cells[2].rstrip(" |")
            col, why = classify(status)
        key = cells[0][2:].split(" / ")[0].strip() if re.match(r"\| [ABC]\d+ /", line) else \
            re.sub(r"\[[^\]]*\]\s*", "", cells[1] if label.startswith("0 ") else cells[0][2:]).strip()[:120]
        out.append((label, n, name, col, why, key))
    return out


def main():
    argv = sys.argv[1:]
    if "--since" in argv:
        i = argv.index("--since")
        argv = argv[:i] + argv[i + 2:]
    args = [a for a in argv if not a.startswith("--")]
    path = args[0] if args else "docs/TODO_CONSOLIDATED.md"
    rows = rows_of(open(path, encoding="utf-8").read())
    order = list(dict.fromkeys(lab for lab, _ in SECTIONS))
    table = {lab: Counter() for lab in order}
    for lab, _, _, col, _, _ in rows:
        table[lab][col] += 1
    unk = [r for r in rows if r[3] == "UNKNOWN"]
    nocol = sum(1 for r in unk if r[4].startswith("open"))
    tot0 = Counter(r[3] for r in rows)
    withcol = sum(tot0[c] for c in OPENCOLS)
    rec = sum(1 for r in rows if r[4] == "noted RECORDED")
    print(f"Counted on {path}: open {withcol + nocol} in all ({withcol} with a column, {nocol} without); "
          f"{len(unk) - nocol} not decided by their words; PARKED {tot0['PARKED']}; closed {tot0['DONE'] + tot0['SUPERSEDED']} "
          f"(DONE {tot0['DONE']}, of them {rec} RECORDED by a dated note; SUPERSEDED {tot0['SUPERSEDED']}); {len(rows)} rows.")
    print("| Section | " + " | ".join(COLS) + " | Rows |")
    print("|---|" + "---:|" * (len(COLS) + 1))
    tot = Counter()
    for lab in order:
        tot.update(table[lab])
        print(f"| {lab} | " + " | ".join(str(table[lab][c]) for c in COLS) + f" | {sum(table[lab].values())} |")
    print("| **Total** | " + " | ".join(f"**{tot[c]}**" for c in COLS) + f" | **{sum(tot.values())}** |")
    print(f"open {sum(tot[c] for c in OPENCOLS)}; PARKED {tot['PARKED']}; DONE {tot['DONE']}; SUPERSEDED {tot['SUPERSEDED']}; "
          f"UNKNOWN {tot['UNKNOWN']}; rows {sum(tot.values())}")
    print(f"of the UNKNOWN, open by their own words but naming no column: {sum(1 for r in rows if r[3] == 'UNKNOWN' and r[4].startswith('open'))}")
    if "--since" in sys.argv:
        old = rows_of(open(sys.argv[sys.argv.index("--since") + 1], encoding="utf-8").read())
        oldcol = {}
        for r in old:
            oldcol.setdefault(r[5], r[3])
        closed = ("DONE", "SUPERSEDED")
        added = [r for r in rows if r[5] not in oldcol]
        shut = [r for r in rows if r[5] in oldcol and r[3] in closed and oldcol[r[5]] not in closed]
        print(f"since {sys.argv[sys.argv.index('--since') + 1]}: rows before {len(old)}, now {len(rows)}; rows added {len(added)} "
              f"(of them closed now {sum(1 for r in added if r[3] in closed)}); rows there before and closed since {len(shut)}; "
              f"rows not found again by their words {len(set(oldcol) - {r[5] for r in rows})}")
    if "--rows" in sys.argv:
        for lab, n, name, col, why, _ in rows:
            print(f"ROW\t{lab}\t{n}\t{name}\t{col}\t{why[:120]}")


if __name__ == "__main__":
    main()
