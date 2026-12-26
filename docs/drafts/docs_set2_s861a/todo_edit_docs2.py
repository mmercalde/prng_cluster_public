#!/usr/bin/env python3
"""The to-do edit of documents set 2 (s861a, s863a, s865a).
Usage: python3 -I todo_edit_docs2.py IN OUT --prev HASH [--date YYYY-MM-DD] [--final] [--item21]
--item21 (s862a) closes the row of M1 item 21; it is used at this landing. The notes on the owner's texts of 2026-12-25,
4:05 to 6:20 PM (section 0; rows B8, B111, B112, B118, B128, B175; the rows on attribution activation and on diagnostic-guided
learning; s863a, s865a) are always made. s865a: this set lands first, alone, on 53f2404.
IN is docs/TODO_CONSOLIDATED.md, OUT a new file. --prev is the landing before this one: its hash goes where that
landing left "this commit" in its top line and in table rows. The edit works before or behind the edits of M1 item 26,
of the join (items 25 and 31) and of item 27; it leaves "at this commit" in its own top line only, and none in a row.
Without --date the mark @DATE@ stays; add_late.py fills the chat file's sum. --final refuses to write while a mark is left.
Every anchor must be there exactly once, or the script stops and writes nothing. Standard library only."""
import argparse
import re
import sys

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("source")
ap.add_argument("out")
ap.add_argument("--prev", required=True)
ap.add_argument("--date", default="@DATE@")
ap.add_argument("--final", action="store_true")
ap.add_argument("--item21", action="store_true", help="also note M1 item 21 in the open row on audit-only triggers (s862a)")
a = ap.parse_args()

RULING = "`OWNER_RULING_four_track_lanes_20261209.txt`"
SET = "docs/drafts/docs_set2_s861a/"
PRACTICE = "docs/drafts/practice_run_20261225/"
CHAT = "docs/exchange/from_beta/CHAT_BETA_MESSAGES_20261224.md"
CHAT_SHA = "2a3d229369095ad9f344119ec49a76aa2bff82c23c0726fb71c3c790c5543820"
AT = " at this commit**"


def stop(why):
    sys.exit(f"STOP, nothing written: {why}")


if not re.fullmatch(r"[0-9a-f]{7,40}", a.prev):
    stop("--prev is not a commit hash")
if a.date != "@DATE@" and not re.fullmatch(r"\d{4}-\d\d-\d\d", a.date):
    stop("--date is not YYYY-MM-DD")

TOP = (f"**Brought current {a.date} at this commit** by the lead: documents set 2 (s817a, s845a, s861a, s863a, s865a), documents only "
       "apart from one `curl` line in two installer scripts. Row A15 noted: M1 item 62 was done on the three rig hosts by the owner's "
       "hand (2026-12-24, 3:01 PM); netconsole now arms itself at boot, and the host boot message tries again; the netconsole row in "
       "section 3 and `docs/RUNBOOK_NETCONSOLE_REARM.md` say so. New row A26: M1 item 61 set aside by the owner (2026-12-24, 5:23 "
       "PM). Row B97 noted: the owner's cutover of the stop flag is done, and the two sums in the Stage 4 session runbook are "
       "corrected. Row B129 noted: what the first practice run showed about Chapter 13's triggers, kept, no redesign now. Row B139 "
       "noted: the backup's waiting is installed. Row B234 noted: the first practice run, 2026-12-25; its record and the "
       f"conversations of that day are in `{PRACTICE}`. The row on the red S172 suites noted: nine miner test files are put right "
       "with the next package that touches the miner's tests. Section 0 has the owner's texts of 2026-12-25, 4:05 to 6:20 PM, one line "
       "each. After them rows B111, B112, B118 and B128 noted (Observation Console, calibration research, full training curves), rows B8 "
       "and attribution activation (P0-C) noted (the attribution call in the loop), row B175 noted (his ruling of 2026-12-19 amended), "
       "and the parked row on Chapter 14 diagnostic-guided learning noted (kept as future research). Ready, not landed, and behind this "
       "landing: M1 items 26, the join (25 and 31), 27, 19, 4, 43 with 35, and 8 part A, and M2's first play. Being built, not landed: "
       "the console part, the curves, the attribution call and item 16's last round. Row B158 and five older records: wording only. Item 59's record has a "
       "note on four test files run after its landing, all green. Team Beta's messages are recorded unchanged as "
       f"`{CHAT}` (sha256 `{CHAT_SHA}`; not binding; no ledger line, as for the chat file of 2026-12-04). Record "
       f"`{SET}READY_docs2.md`.@FILLED@ No other row changes. Section 1 counts not recomputed.")

A15 = (f" [2026-12-24, M1 item 62, done on the three rig hosts by the owner's hand, 3:01 PM (record `{SET}i62/ITEM62_BOOT_FIX.md`). "
       "Netconsole now arms itself at boot, once `vmbr0` is up: the early load in `/etc/modules-load.d/netconsole.conf` is commented "
       "out, and one `post-up` line in the `vmbr0` stanza of `/etc/network/interfaces` loads it. The host boot message now tries again "
       "for up to 100 s, and its unit shows `failed` if no message got through. Seen working on `pve-rig6600` only: at 2:59:29 PM, "
       "lines from 192.168.3.121 were in `logs/netconsole_all_rigs.log` 43 seconds after the host started, and no hand armed it. "
       "`.155` and `.163` are not yet seen; each shows it at its next ordinary boot (paper section 5). The boot message itself is not "
       "reported seen on any host. The repository's two copies of the `curl` line get the same change "
       "(`scripts/install_boot_notify_amd.sh`, `scripts/update_boot_notify_v2.sh`). Arming by hand stays in "
       "`docs/RUNBOOK_NETCONSOLE_REARM.md` §2 for a boot where this fails.]")

A26 = ("| A26 / not placed (practice runs; M1 item 61) [track B; lane Selfplay] | M1 item 61: in a practice run, the learner cannot "
       "open the answers (the practice vault of unseen draws). Built, not on main, all on VM101: package `~/tfm_inbox/cx/cx-lz61`; "
       "attacks `~/tfm_inbox/kr/l105a` and `~/tfm_inbox/kr/l122a`; paper `~/tfm_inbox/vm/s789a` | SET ASIDE by the owner, 2026-12-24 "
       '5:23 PM: "yes- set item 61 aside until after the first practice run-documented". The first practice run was made on 2026-12-25 '
       f"and its record is `{PRACTICE}`; the item stays set aside until it is called up again. The first question when it comes back is "
       f"Team Beta's (2026-12-24, `{CHAT}`): do ordinary file permissions, or what the system already has, meet it? Until then the "
       "separation that exists holds: the answers go to their own truth folder, never inside the learner's workspace "
       "(`scripts/practice/practice_streams.py:28-33`, rule P7). It is not a condition of M1 items 54, 55 or 16 | owner 2026-12-24 "
       "5:23 PM (quoted in brief s817a); `~/tfm_inbox/vm/s789a` |")

B97_WORDS = (
    ("unset, so nothing changes at a reboot until the owner's cutover (note of 2026-12-24 below).",
     "unset; the owner did the cutover on 2026-12-24, 9:16 PM (last note below)."),
    ("**Still waiting:** the owner's cutover (runbook ", "**The owner's cutover is done** (last note below; runbook "),
    ("until then a reboot still clears every stop. Also waiting: ", "before it, a reboot cleared every stop. Still waiting: "),
    ("literally), and the derived-script hash in the Stage 4 session runbook (the ",
     "literally); the derived-script hash in the Stage 4 session runbook is corrected (note below; the "),
)
B97 = (f" [{a.date}: the derived-script hash in the Stage 4 session runbook is corrected, "
       "`docs/drafts/pwc_backup_stage4_v1/SESSION_RUNBOOK.md:326` (the diff) and `:363` (the patched launcher), to the files of "
       "`cbe9799`.] [2026-12-25: the owner did the cutover by his own hand on 2026-12-24, 9:16 PM: the stop flag now lies at a place "
       "that a restart does not clear, and his test flag survived the restart of 2026-12-25 (his check, 8:08 AM).]")

B129 = ("[2026-12-25, parked: in the first practice run (row B234) Chapter 13's triggers asked for a retrain on every draw from the "
        "first graded miss on (`hit_rate_collapse`, `confidence_drift`, `llm_proposed`, from the fifth miss `consecutive_misses`); "
        "only the pause of 3 draws after a retrain held them back. Team Beta, 1:05 PM: preserve the finding, do not redesign the "
        "triggers at this stage. The second practice run has a pause of 50. This note adds no gate, wait or authority. Record "
        f"`{PRACTICE}CONVERSATIONS_20261225.md` section 7] ")

B139 = " [2026-12-25: the waiting under his ruling of 2026-12-24, 6:51 PM, was installed by his own hand at 8:44 AM.]"

B234 = f" [2026-12-25: the first practice run was made on this day; its record stands in `{PRACTICE}`.]"

NETCONSOLE = ("[2026-12-24: done by M1 item 62 (the owner's hand, 3:01 PM): each rig host now arms netconsole itself at boot, seen on one "
              "host so far (row A15).] ")
SUITES = ("[2026-12-25, advisor, 8:23 AM: nine miner test files, two of them named in this row, hold a made-up trial without "
          "`window_anchor` and `generator_phase`; they are put right with the next package that touches the miner's tests.] ")


# The owner's texts of 2026-12-25, 4:05 to 6:20 PM (s863a, brought up to 6:25 PM by s865a).
BUILD_ORDER = [
    f"**The owner's texts of 2026-12-25, 4:05 to 6:20 PM**, in short; word for word in {RULING} (under `logs/e2e_session/`):",
    "",
    f"- **4:05 PM** ({RULING}): the 300-draw practice run goes from a private test copy. He started it himself at 4:48 PM, with WATCHER "
    "as approver of retrains in that practice workspace only; real draws are not touched.",
    f"- **5:29 PM** ({RULING}): the Observation Console takes in the finished records of that run after each training, by its existing "
    "read-only import; what is missing is shown as missing (rows B111, B112). Being built.",
    f"- **5:49 PM** ({RULING}): the calibration research of row B118 (c) starts right after that run, on the saved scores and grades, "
    "without delaying M1 or M2; until then the console says \"Not yet calibrated\".",
    f"- **6:09 PM** ({RULING}): his ruling of 2026-12-19 on row B175 is amended for items 43 and 35: a running search may finish on the "
    "valid, frozen draw history it started with. Six conditions: the dataset's identity stays the same through the search; no newer data "
    "is put in silently; an ordinary new draw does not make a search invalid; his stop and the checks of the dataset stay in force; the "
    "next authorized search takes the latest eligible history; the order in time holds through scoring, training and grading.",
    f"- **6:17 PM** ({RULING}): item 16 gets one more correction round, for Beta's five faults only, with one targeted test for each.",
    f"- **6:20 PM** ({RULING}): the existing attribution report is joined to the learning loop, on for later authorized practice runs. It "
    "only watches: it changes no training, no ranking and no acceptance (row on attribution activation, P0-C). Being built. The Chapter 14 "
    "research proposal v2.0 is kept as future research (section 3(b)).",
    "",
]
B8 = (f"[2026-12-25, 6:20 PM, the owner ({RULING}): the attribution report is joined to the loop for practice runs, with \"the correct "
      "model loader, feature ordering and normalization\"; being built, not landed. This row stays OPEN: the default of "
      "`--c13-model-loader` is still `legacy` (`chapter_13_orchestrator.py:1505`)] ")
B111 = (f"[2026-12-25, 5:29 PM, the owner's yes ({RULING}): the console takes the 300-draw practice experiment "
        "while it runs. His words: \"Allow the console to import completed, stable diagnostic records after each training and retraining "
        "cycle, using its existing read-only import mechanism.\" The running experiment is not touched, and what is missing is shown as "
        "missing, not as zero. 6:20 PM: finished attribution records of later practice runs are to be open to the console too. "
        "Being built on the Kamrui, not landed. The comparison and the replay view stay OPEN] ")
B112 = (f"[2026-12-25, 5:29 PM, the owner's yes ({RULING}): the console takes in the 300-draw practice experiment "
        "after each finished training, being built on the Kamrui, not landed (row B111). It copies finished records and does not watch the "
        "running program, so this phase stays OPEN] ")
B118 = (f"[2026-12-25, two answers of the owner ({RULING}). **(b)**, 5:29 PM: measured figures from real "
        "grades go into the console, the cumulative results of the pools of 20, 100 and 300; practice, historical and live results stay "
        "apart; being built (row B111), not landed. **(c)**, 5:49 PM, his yes: the calibration research starts right after the 300-draw "
        "practice run, on the saved scores and Chapter 13's grades, no new scoring. The observations that fit a calibration do "
        "not also prove it, and sample size and uncertainty are stated. His words: \"Until calibration is scientifically supported, the "
        "console should display \"Not yet calibrated\" alongside the measured performance indicators.\" It holds up neither M1 nor M2. "
        "Still OPEN] ")
B128 = ("[2026-12-25: **(c), the full training curves for each round, is taken up**, as a switch, default off. The owner's yes is that of "
        "2026-12-09, 8:46 AM (next note); its condition, after O2 lands, has been met since `f1fb8ca` (2026-12-11), and he asked for it "
        f"again on 2026-12-25, 5:29 PM ({RULING}). Being built, not landed. The other recordings of (c) stay OPEN] ")
B175 = (f" [2026-12-25, 6:09 PM, amended by the owner ({RULING}): \"A running search may finish on the valid, frozen draw history it "
        "started with, even when a newer version is published.\" His six conditions: \"Preserve the original dataset identity throughout "
        "the search.\" \"Do not silently substitute newer data during execution.\" \"Ordinary publication of a new draw does not "
        "invalidate an existing search.\" \"Existing owner stop authority and dataset validity protections remain in force.\" \"The next "
        "authorized search uses the latest eligible draw history.\" \"Preserve chronological integrity throughout downstream scoring, "
        "training and prediction grading.\" Items 43 and 35 are ready, not landed; their landing closes this row, this note does not]")
DIAGNOSTIC_ROW = "Chapter 14 diagnostic-guided learning: Chapter 14 observations propose experiments"
# The brief's words, one for one.
DIAGNOSTIC = ("[2026-12-25 (owner and Beta, 6:20 and 6:22 PM): kept as future research, no implementation authorized, M1 and M2 first. "
              "The row covers four directions of proposal v2.0, each an extension of the existing network and trainer: (1) Residual MLP as "
              "a selectable alternative, the present MLP stays the default (5.1); (2) warm-start training and experience retention (5.2, "
              "5.10); (3) multi-task research (5.5); (4) diagnostic-guided architecture exploration through Chapter 14 and Selfplay, judged "
              "by the walk-forward gate (5.3, section 6)] ")
ATTRIBUTION_ROW = "Attribution activation P0-C: ranked-prediction artifact"
ATTRIBUTION = (
    f"[2026-12-25, 6:20 PM, the owner ({RULING}): the existing attribution report is joined to the learning loop and is on for later "
    "authorized practice runs. **Being built, not landed**: the call only watches, it is on in practice workspaces and off for real draws, "
    "and it changes no training, no ranking and no acceptance; records are kept across retrains and are open to the Observation Console. "
    "What stood in the way (s863a, on his question of 5:29 PM): the code exists (`per_survivor_attribution.py`). Four gaps keep it from running in the loop, checked by lines on "
    "`53f2404`; most of it is in `docs/CHAPTER_13_AUDIT.md`, B15: (1) no step writes `predictions/ranked_predictions.json`, which "
    "Chapter 13 reads (`chapter_13_orchestrator.py:1265`); Step 6 writes `next_draw_prediction.json`, and the vote harness, by a switch "
    "that is off, a `ranked_predictions.jsonl`. (2) The trigger never opens: it wants `hit_at_20` below `previous_hit_at_20` "
    "(`:911-914`), and no program writes either into the diagnostics; its other way, a flag with \"hit_rate\" and \"drop\" (`:905-908`), "
    "is not among the flags that are made (`chapter_13_diagnostics.py:1114-1197`). (3) Nobody marks which of the 20 survivors hit "
    "(read at `:1070` and `:1098`); without the marks all 20 count as misses, and the answer is always `training_issue` (`:1139-1141`). "
    "(4) The loop does not pass `--c13-model-loader canonical` (`grade_argv` in `agents/watcher_loop.py`), and the default is `legacy` "
    "(`:1505`); the owner decided for canonical as the default on 2026-12-07 (row B8, open). "
    "`docs/CHAPTER_13_AUDIT.md`, S6, has the ruling against closing them one by one. Real draws: still OPEN] ")


# M1 item 21 (l189a), the lead's sentence word for word; only with --item21.
ITEM21_ROW = "Audit-only triggers still reach the approval call"
ITEM21 = (" [" +
          'DONE, no package (l189a, 2026-12-25): the loop, which is the counted route, writes every Chapter 13 request as '
          'a record only, and no reader turns a record into an approval or a start, except the practice hand-over to '
          "WATCHER's approver by the owner's word of 2026-12-25, 1:21 PM. Limit: Chapter 13's own daemon and a run by hand "
          'still write requests a person can act on; the "governing rule" named in this row was superseded on 2026-12-10 '
          '(`docs/CHAPTER_13_AUDIT.md:192`), and the counted route uses neither.'
          " The hand-over is the join of items 25 and 31, ready, not landed. Team Beta's position of 2026-12-23, beside it: \"Keep the "
          "master row open and the independent counted route out of use.\" "
          "(`docs/exchange/from_beta/X-M1-ITEM21_R1_BETA_REVIEW.md:45`, on the package that was cancelled the same day)]")
ITEM21_OLD = "RECORDED, measured by Beta R2 Q4 (stubbed approval)."
ITEM21_STATUS = "CLOSED 2026-12-25, no gap (M1 item 21, last note of this cell; Beta's position is named there). Before: "


def one(lines, start, inside=""):
    found = [i for i, line in enumerate(lines) if line.startswith(start) and inside in line]
    if len(found) != 1:
        stop(f"{len(found)} lines start with {start!r} and hold {inside!r}, want 1")
    return found[0]


def note(lines, number, text, first=False):
    """A dated note at the end, or at the beginning, of the third cell of a numbered row."""
    i = one(lines, f"| {number} /")
    cells = lines[i].split(" | ")
    if len(cells) != 4:
        stop(f"row {number} has {len(cells)} cells, want 4")
    if first and not cells[2].startswith("["):
        stop(f"row {number}: the note cell does not begin with a dated note")
    cells[2] = text + cells[2] if first else cells[2] + text
    lines[i] = " | ".join(cells)


def front(lines, number, text):
    """A dated note before the newest one in the third cell; later cells may hold any text."""
    i = one(lines, f"| {number} /")
    cells = lines[i].split(" | ", 2)
    if len(cells) != 3 or not cells[2].startswith("["):
        stop(f"row {number}: the note cell does not begin with a dated note")
    lines[i] = " | ".join(cells[:2] + [text + cells[2]])


with open(a.source, encoding="utf-8") as f:
    lines = f.read().split("\n")
if any(SET in line for line in lines):
    stop("this edit is already in the list")

# 1. The landing before this one: its hash in its top line and in the rows it left open.
filled = []
still = [i for i, line in enumerate(lines) if line.startswith("**Brought current ") and AT in line]
if len(still) > 1:
    stop("more than one top line says 'at this commit'")
for i in still:
    lines[i] = lines[i].replace(AT, f" at `{a.prev}`**", 1)
    filled.append("the line below")
i = one(lines, "| B224 /")  # M1 item 20 part b landed as 53f2404; item 26's edit leaves this row open
if re.search(r"\bthis commit\b", lines[i]):
    lines[i] = re.sub(r"\bthis commit\b", "`53f2404`", lines[i])
    filled.append("B224 (`53f2404`)")
for i, line in enumerate(lines):
    if line.startswith("|") and re.search(r"\bthis commit\b", line):
        lines[i] = re.sub(r"\bthis commit\b", f"`{a.prev}`", line)
        m = re.match(r"\| *([A-Z]?\d+) */", line)
        filled.append(m.group(1) if m else f"line {i + 1}")

# 2. The rows.
note(lines, "A15", A15)
i = one(lines, "| B97 /")
for old, new in B97_WORDS:
    if lines[i].count(old) != 1:
        stop(f"row B97 holds {lines[i].count(old)} times {old!r}, want 1")
    lines[i] = lines[i].replace(old, new)
note(lines, "B97", B97)
note(lines, "B129", B129, first=True)
note(lines, "B139", B139)
for number, text in (("B111", B111), ("B112", B112), ("B118", B118), ("B128", B128), ("B8", B8)):
    front(lines, number, text)
note(lines, "B234", B234)
i = one(lines, "| B175 /")  # in the second cell: the edit of items 43 and 35 needs the status cell as it is
cells = lines[i].split(" | ")
if len(cells) != 4 or cells[2] != "OPEN, not built":
    stop("row B175 is not as it was")
cells[1] += B175
lines[i] = " | ".join(cells)
for inside, text in (("Re-arm netconsole on power-on and confirm three NCPROOF lines", NETCONSOLE),
                     (ATTRIBUTION_ROW, ATTRIBUTION),
                     (DIAGNOSTIC_ROW, DIAGNOSTIC),
                     ("Red S172 suites: `test_s172_phase5_d6_production_adapter`", SUITES)):
    i = one(lines, "| [", inside)
    lines[i] = "| " + text + lines[i][2:]
if a.item21:
    i = one(lines, "| \u2014 / not placed [track A; lane WATCHER] | " + ITEM21_ROW)
    cells = lines[i].split(" | ")
    if len(cells) != 4:
        stop(f"the row on audit-only triggers has {len(cells)} cells, want 4")
    if not cells[2].startswith(ITEM21_OLD):
        stop("the status words of the row on audit-only triggers are not as they were")
    cells[2] = ITEM21_STATUS + cells[2] + ITEM21
    lines[i] = " | ".join(cells)
i = one(lines, "| B158 /")
lines[i], n = re.subn(r"(moved or edited by hand; )[^.;|]*( routine \(owner\)\. Analysis: s382a)", r"\1restarts are\2", lines[i])
if n != 1:
    stop("row B158 is not as it was")
if any(line.startswith("| A26 /") for line in lines):
    stop("row A26 is taken")
lines.insert(one(lines, "| A25 /") + 1, A26)
head = one(lines, "## 0. Build order (owner)")
i = one(lines, "**What governs every item below (owner, 2026-12-24")
if i < head or lines[i + 1] != "":
    stop("the paragraph 'What governs every item below' is not where it was")
lines[i + 2:i + 2] = BUILD_ORDER

# 3. The top line.
top = next((i for i, line in enumerate(lines[:30]) if line.startswith("**Brought current ")), None)
if top is None:
    stop("no 'Brought current' line in the first 30 lines")
said = f" Landing hash `{a.prev}` filled in for {', '.join(filled)}." if filled else ""
if a.item21:
    said = f" The row \"{ITEM21_ROW}\" closed: M1 item 21 needs no package; Beta's position of 2026-12-23 stands beside it." + said
lines[top:top] = [TOP.replace("@FILLED@", said), ""]

text = "\n".join(lines)
marks = sorted(set(re.findall(r"@DATE@|@HASH_\w+@|<LEAD\b[^>]*>", text)))
if a.final and marks:
    stop(f"open marks: {', '.join(marks)}")
with open(a.out, "x", encoding="utf-8") as f:
    f.write(text)
print(f"written: {a.out}; hash filled in for: {', '.join(filled) or 'nothing'}; open marks: {', '.join(marks) or 'none'}")
