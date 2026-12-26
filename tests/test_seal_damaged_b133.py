#!/usr/bin/env python3
"""
Row B133 (s423a): a damaged seal or a lost receipt is its own outcome (ERROR_SEAL_DAMAGED), the
owner is told (a notice record), the release does not wait and the draw is not counted; a
candidate refused on a state that is not final can be graded again on the same candidate (s218a
item 12). CPU only, synthetic draws only (the seeded values of tests/test_stage_release_k3.py),
written under this test's own scratch dir. Nothing here measures hit rate.

Owner, verbatim (logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt):
  2026-12-10 18:59 "A damaged seal or lost receipt must never pass as 'not sealed'. Record it as
                   its own outcome (seal damaged) and tell me, so a draw that had a valid pool
                   cannot drop out of the hit count unnoticed."
  2026-12-10 19:33 "The release does not wait. Write me the notice, release the draw as not
                   counted, and carry on."

  SD1  damaged ledger line (bad JSON), no good seal for the key
  SD2  receipts file lost after a good seal
  SD3  tampered record (line bytes changed after the seal; the receipt names other bytes)
  SD4  readable line for the key with no receipt, next to a good seal of another arm
  SD5  retryable state, then final, on the same candidate (s218a item 12)
  SD6  hit count: a valid sealed pool damaged after its first grade is its own outcome in the
       summary, in no hit-rate denominator; the pinned first decision cannot move
  SD7  nothing shows a seal: ERROR_MISSING stays, no notice (control of the guard's other side)
  SD8  receipted record that fails its own check: ERROR_SEAL_DAMAGED, not a final ERROR_MALFORMED
  SD9  one notice per damage; the release writes it if the grader's line is not on disk
  SD10 a torn line followed by a good reseal grades and counts normally
  SD11 receipts path that cannot be read (a directory)
  SD12 ledger and receipts gone while the grade file shows a seal
  SD13 the pin of the first decision still holds for a grade file written by the grader on main
       before this build (f7546c4), when an earlier line's receipt appears later (a repair)
  B133 fix round 1 (s437a; owner 2026-12-19 3:31 PM answers 1-5; ATTACK_s430a):
  SD14 F1: six damages after the PENDING grade and before any grade: seal damaged, released now
  SD15 F2/F3: a final hit whose line shows the checked seal stands (one notice); one whose line
       cannot show it (no seal_durable_utc) is seal damaged
  SD16 F4: released as not counted stays not counted when the receipts come back (and when the
       release record cannot be read); restored before any release: counted (no ruling)
  SD17 F6: a notice that cannot be written is reported in Chapter 13's record; grading goes on
  SD18 X02/X07: ERROR_MISSING, then seal damaged, then more evidence, on one version
  SD19 X12  SD20 X13  SD21 X19  SD22 X06  SD23 X04  SD24 F5: --release needs --primary-arm
  SD25 X10: a cut append with no receipt is seal damaged, not missing
  B133 fix round 2 (s452a; owner 2026-12-19 10:41 PM, items 1-15; ATTACK_s443a):
  SD26 item 5 (F7, A1, T1): the pin is by line number and line_sha256; (a) the PENDING variant
  SD27 item 7 (A2, T2): the hold reads 'releasing' lines   SD28 item 8 (A3, T3): file position, not stamp
  SD29 item 8 + answer 2 (T4)   SD30 item 9 (A4, T5): every damaged line's notice is retried
  SD31 item 11 (A7, T6)   SD32 item 3 (A5): an unreadable release record decides nothing
  SD33 item 6 (X16): the summaries follow the due grade's governing grade   SD34 item 12 (A8)
  SD35 item 8: damaged again after a restore   SD36 Y13: a released key stays not counted when not due
  K03 K08 K12 K21 K23 K24: the attack's kill tests
  B133 fix round 3 (s460a; owner 2026-12-20 8:19 AM; Beta R1 Q2, Q3, Q5, Q7, Q10, E2):
  SD37 Q2: a key released as not counted stays uncounted although another version's hit was written
       before the release   SD38 Q2: released as ERROR_MISSING, seal files put back: never counted
  SD39 Q3: no grade on this version: due unsettled, not counted   SD40 Q5: a fresh decision when the
  governing side changes, none on an unchanged retry   SD41 Q10: grade and release serialised, both
  orders   SD42 Q7: a null, a bad member or an undecodable line is an error, not 'nothing held'
  SD35 re-made for E2 (fresh damage line after the restored line); K03 checks the persisted
  positions and stamps (Q9)
  B133 fix round 4 (s479a; owner 2026-12-20 1:05 PM, item 1; ATTACK_s474a F2, F3, F5):
  SD43 F2: an unusable release-record line holds only the damaged keys it could name (a later
       draw restored before its release is counted; bound by a later line's stamp or the mtime)
  SD44 F3: no SEAL_DAMAGED_AFTER_FINAL_GRADE notice for a key held as not counted (or held by
       the record error that run)   SD45 F5: an unsettled due key: Chapter 13's legacy
       prediction_validation reports no other version's hit
  B133 fix round 5 (s487a; owner 2026-12-20 3:16 PM block, item 3; Beta R2 Q1, Q6, Q10):
  SD46 Q1 (a): SD37 through release, then the release record unreadable (mode 000, or one
       undecodable closed line in place of both phases): re-reading V3 and grading the next candidate
       count nothing; with the record readable again the confirmed decision (not counted) governs
  SD47 Q1 (b): an ERROR_MISSING release, seal pair put back, the record unreadable (both ways):
       the released pointer gets no counted answer; readable again: not counted (the hold)
  SD48 Q6: the second receipt loss before and after the release: every
       SEAL_DAMAGED_AFTER_FINAL_GRADE notice agrees with the governing decision of the version it names
  SD49 Q10: an ERROR_MISSING release whose 'released' line is lost: the 'releasing' line alone holds it
  B133 fix round 5c (s498a; owner 2026-12-20 6:48 PM block, item 1; attack s495a F1, F3):
  SD50 F3: a standing grade line with no version id (hand-edited): no after-final notice or entry
       is signed with None. Y.. gates (F1: Y05, Y06) run tests/test_attack_s495a.py
  SD41 (c) and SD45 tightened for Q10 (the lock probe at the pointer replacement; exact pool size,
       state and null membership)

Row B193 (s511a; Beta R3 Q7) tightened: _no_count reads no missing field as zero; SD50 requires the stated
limit exactly (no notice and no entry for the key).

Run:  python3 -u tests/test_seal_damaged_b133.py               all gates
      python3 -u tests/test_seal_damaged_b133.py --mutants      every mutant against its gate
      pytest tests/test_seal_damaged_b133.py                    the same gates (no mutants)
Mutants are applied in memory to the source text, never written as .py; KILLED only if the
credited gate fails on its own tag and the mutated text was found.
"""
import contextlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import traceback
import fcntl
import types
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[1]
WORK = Path(os.environ.get("B133_SELFTEST_DIR") or tempfile.mkdtemp(prefix="b133_"))
os.environ["K3_SELFTEST_DIR"] = str(WORK / "k3")
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))
import test_stage_release_k3 as K          # noqa: E402  (helpers; its own gates do not run)

MUTANT = os.environ.get("B133_MUTANT") or None
HITS = {"n": 0}
PCF, SRF = "pool_contract.py", "scripts/stage_release.py"
ARM = "step6_k20"

# id: (file, old text, new text, gate, guard)
MUTANTS = {
    "MB01": (PCF, "                if ev:\n                    codes = sorted(",
             "                if False:\n                    codes = sorted(", "SD1",
             "a due target with damage evidence gets ERROR_MISSING (not sealed)"),
    "MB02": (PCF, '                ambiguous.append({"code": DMG_LINE_UNREADABLE, "ledger_line": lineno,',
             '                (lambda *a: None)({"code": DMG_LINE_UNREADABLE, "ledger_line": lineno,', "SD1",
             "an unreadable ledger line is not evidence"),
    "MB03": (PCF, "                        unreceipted.setdefault(key, []).append(ev)",
             "                        pass", "SD4", "a readable unreceipted line naming the key is not evidence"),
    "MB04": (PCF, '        damage.append({"code": DMG_RECEIPTS_LOST, "file": rpath.name})',
             "        pass", "SD2", "a lost receipts file is not evidence"),
    "MB05": (PCF, '            damage.append({"code": DMG_RECEIPT_OTHER_BYTES, "ledger_line": ln, "line_sha256": ls})',
             "            pass", "SD3", "a receipt naming other bytes is not evidence"),
    "MB06": (PCF, '            damage.append({"code": DMG_GRADED_LINE_CHANGED, "ledger_line": ln, "line_sha256": ls})',
             "            pass", "SD12", "a graded line that vanished is not evidence"),
    "MB07": (PCF, "        damaged_pins = {k: ln for k, ln in (pinned_first or {}).items()\n                        if ln not in good or (psha.get(k) is not None and line_sha.get(ln) != psha[k])}",
             "        damaged_pins = {}", "SD6", "a pinned first record that lost its seal still claims the key"),
    "MB08": (PCF, "                if damage_on and first_for_key and g[\"state\"] == ERROR_MALFORMED:",
             "                if False:", "SD8", "a receipted malformed record stays final ERROR_MALFORMED"),
    "MB09": (PCF, "                if prev.get(\"state\") in FINAL_STATES:\n                    continue\n                if (prev",
             "                if True:\n                    continue\n                if (prev", "SD5", "a key already graded on this version is never regraded (main today)"),
    "MB10": (SRF, "        elif st not in RELEASE_STATES:", "        elif False:", "SD5",
             "release accepts any grade state (main today)"),
    "MB11": (SRF, "            PC.append_owner_notice(p[\"notices\"], n)", "            pass", "SD9",
             "the release does not write a missing notice"),
    "MB12": (PCF, "                    if append_owner_notice(npath, n):", "                    if False:", "SD1",
             "the grader writes no notice"),
    "MB13": (PCF, '            "seal_damaged": counts[ERROR_SEAL_DAMAGED]}', "            }", "SD6",
             "the summary has no seal-damaged number"),
    "MB14": (PCF, "        if rpath.exists() and not rpath.is_file():\n            raise IsADirectoryError",
             "        if False:\n            raise IsADirectoryError", "SD11", "a receipts path that cannot be read is ignored"),
    "MB15": (PCF, '        damage.append({"code": DMG_LEDGER_MISSING, "file": lp.name})', "        pass", "SD12",
             "a missing ledger while another record shows a seal is not evidence"),
    "MB16": (SRF, "        if st in RELEASE_WITH_NOTICE:\n            damaged.append(g)",
             "        if st in RELEASE_WITH_NOTICE:\n            pass", "SD1",
             "the release does not mark the key as seal damaged, not counted"),
    "MB18": (PCF, '                pinned.setdefault(k, g["ledger_line"])\n', "                pass\n", "SD13",
             "the first decision in the grade file is not pinned (test_grading_link M62's change)"),
    "MB17": ("chapter_13_diagnostics.py", "    if gov is not None:\n        grade = gov",
             "    if False:\n        grade = gov", "SD15",
             "Chapter 13 reports a line-level grade as the due grade, not the governing one"),
    # ---- B133 fix round 1 (s437a): the attack's own mutants X01-X27 re-made on this code, and
    # one per new guard. Credited gate = the gate that kills it.
    "MB19": (PCF, "        return gs[dmg[-1]]\n    if first:",
             "        return gs[dmg[0]]\n    if first:", "SD18",
             "X02: governing_grade takes the oldest target-level grade"),
    "MB20": (PCF, '            "target": {"date": tgt.get("date"), "session": tgt.get("session")},\n            "state": g.get("state")}',
             '            "state": g.get("state")}', "SD23", "X04: notice_key leaves out the target"),
    # MB21 (X06: notices only for grade lines new in this run) is retired in fix round 2: item 9's retry
    # of every ERROR_SEAL_DAMAGED line in the grade file writes the same notice_key, so it is equivalent
    # (measured: survives SD22; READY_s452a "Mutants")
    "MB22": (PCF, "(prev.get(\"state\"), prev.get(\"reason\")) == (g.get(\"state\"), g.get(\"reason\"))",
             "prev.get(\"state\") == g.get(\"state\")", "SD18", "X07: the regrade compares the state only"),
    "MB23": (PCF, '                    ambiguous.append({"code": DMG_RECORD_MALFORMED, "ledger_line": lineno,',
             '                    (lambda *a: None)({"code": DMG_RECORD_MALFORMED, "ledger_line": lineno,', "SD19",
             "X12: a receipted record naming no arm/target is not evidence"),
    "MB24": (SRF, "PC.ERROR_TARGET_MISMATCH, PC.ERROR_VALUE, PC.ERROR_MISSING)",
             "PC.ERROR_TARGET_MISMATCH, PC.ERROR_VALUE, PC.ERROR_MISSING, PC.ERROR_STALE)", "SD20",
             "X13: the release goes through on ERROR_STALE"),
    "MB25": (PCF, "    latest = {}\n    for i, g in enumerate(existing_r + new):",
             "    if not write:\n        for g in grades:\n            if g.get(\"state\") == ERROR_SEAL_DAMAGED:\n"
             "                append_owner_notice(owner_notices_path(ledger_path), owner_notice_for_grade(g, written_by=\"grader\"))\n"
             "    latest = {}\n    for i, g in enumerate(existing_r + new):", "SD21",
             "X19: the grader writes notices under write=False (Chapter 13 --dry-run)"),
    "MB26": (PCF, "    except OSError as e:\n        damage.append({\"code\": DMG_RECEIPTS_UNREADABLE",
             "    except IsADirectoryError as e:\n        damage.append({\"code\": DMG_RECEIPTS_UNREADABLE", "SD14",
             "X24: a receipts file unreadable by permission crashes the grader"),
    "MB27": (PCF, '            "seal_damaged": counts[ERROR_SEAL_DAMAGED]}',
             '            "seal_damaged": sum(1 for g in grades if g["state"] == ERROR_SEAL_DAMAGED and g.get("ledger_line") is None)}',
             "SD8", "X26: the summary's seal_damaged leaves out line-level damage"),
    "MB29": (PCF, "                first_for_key = first == lineno and key not in damaged_pins",
             "                first_for_key = first == lineno", "SD14",
             "F1: the line at a damaged pin still claims the slot"),
    # row B193 (s511a): the line now also requires md is None (a disproved 'missing' is graded instead)
    "MB30": (PCF, "                    if md is None and after_final is not None and (aid, d, s) in (standing_final or ()):",
             "                    if False:", "SD15",
             "owner answer 2: a final counted grade under a checked seal does not stand"),
    "MB31": (PCF, "            and parse_utc(g.get(\"seal_durable_utc\")) is not None)",
             "            and True)", "SD15",
             "owner answer 2: a counted line with no seal_durable_utc is taken to show the checked seal"),
    "MB32": (PCF, "                g[\"recorded_only\"] = True      # kept as evidence; governs nothing, counts nothing\n",
             "                pass\n", "SD16", "owner answer 3: a restored receipt's regrade is counted"),
    "MB33": (PCF, "            if k in dmg_wins and g.get(\"ledger_line\") is not None:\n                continue",
             "            if False:\n                continue", "SD15",
             "F3: the summaries count a hit and seal damaged for one key"),
    "MB34": (PCF, "                except OSError as e:\n                    notice_failures.append(",
             "                except ZeroDivisionError as e:\n                    notice_failures.append(", "SD17",
             "owner answer 4: a notice that cannot be written stops the grading"),
    "MB35": ("chapter_13_diagnostics.py", "    if out.get(\"owner_notice_failures\"):\n",
             "    if False:\n", "SD17", "owner answer 4: Chapter 13's record does not show the notice failure"),
    "MB36": (SRF, "    if not (a.primary_arm or \"\").strip():\n",
             "    if False:\n", "SD24", "owner answer 5: --release runs with no --primary-arm"),
    "MB39": (PCF, "    if dmg and (not first or dmg[-1] > first[-1]):",
             "    if dmg:", "SD16", "a good seal that took the slot after the seal-damaged grade never governs"),
    "MB40": (PCF, "        locked, release_record_error, err_bound = _read_release_record(\n"
                  "            rrp, rr_disproved, timed_out=timed_out, confirmed=confirmed)",
             "        locked, release_record_error, err_bound = set(), None, None", "SD16",
             "owner answer 3: the release record's not-counted keys are not held"),
    "MB41": (PCF, "        if release_record_error:\n            err_keys =", "        if False:\n            err_keys =",
             "SD16", "item 3: an unreadable release record holds nothing (a line grade is written and decides)"),
    "MB42": ("chapter_13_diagnostics.py", "    if out.get(\"release_record_error\"):\n", "    if False:\n",
             "SD16", "Chapter 13's record does not say the release record could not be read"),
    "MB38": ("chapter_13_diagnostics.py", "        if isinstance(rec, dict) and isinstance(rec.get(\"pool\"), list):\n",
             "        if True:\n", "SD15", "a standing hit whose ledger line is gone crashes Chapter 13"),
    "MB37": (PCF, "    if dmg and (not first or dmg[-1] > first[-1]):",
             "    if dmg and not first:", "SD15",
             "owner answers 1/2: a hit that cannot show its seal governs over a target-level seal damage"),
    # ---- B133 fix round 2 (s452a): one per new guard (owner 2026-12-19 10:41 PM items 3-12)
    "MB44": (PCF, "                        if ln not in good or (psha.get(k) is not None and line_sha.get(ln) != psha[k])}",
             "                        if ln not in good}", "SD26", "item 5: the pin is by line number only (F7)"),
    "MB45": (PCF, "            elif first == lineno and key in damaged_pins and psha.get(key) is not None \\",
             "            elif False and first == lineno and key in damaged_pins and psha.get(key) is not None \\", "SD26",
             "item 5: other bytes at a damaged pin are graded as a record (counted) instead of superseded"),
    "MB46": (PCF, "        grades = [g for g in grades\n                  if not (g.get(\"ledger_line\") is not None and _grade_target_key(g) in err_held)]",
             "        grades = list(grades)", "SD32", "item 3: the unreadable-record run writes the held key's line grade"),
    "MB47": ("chapter_13_diagnostics.py", "    view = PC.counted_view(out[\"current\"], decided)",
             "    view = PC.counted_view(out[\"current\"])", "SD33",
             "item 6: the summaries do not follow the due grade's governing grade"),
    "MB48": ("chapter_13_diagnostics.py",
             "    this_v = PC.key_grade_lines(out[\"all\"], due[0], due[1], primary, frozen.version_id, frozen.sha256)",
             "    this_v = [g for g in out[\"all\"] if (g.get(\"target\") or {}).get(\"date\") == due[0] and "
             "(g.get(\"target\") or {}).get(\"session\") == due[1] and g.get(\"arm_id\") == primary]", "SD33",
             "X16: Chapter 13's governing grade reads every grading version"),
    "MB49": (PCF, "RELEASE_HOLD_PHASES = (\"releasing\", \"released\")", "RELEASE_HOLD_PHASES = (\"released\",)", "SD27",
             "item 7: the hold reads only 'released' lines"),
    "MB50": (PCF, "    if dmg and (not first or dmg[-1] > first[-1]):",
             "    if dmg and (not first or (parse_utc(gs[dmg[-1]].get(\"graded_at_utc\")) or datetime(1970, 1, 1, tzinfo=timezone.utc))"
             " >= (parse_utc(gs[first[-1]].get(\"graded_at_utc\")) or datetime(1970, 1, 1, tzinfo=timezone.utc))):", "K03",
             "item 8: governing_grade orders by graded_at_utc (round 1), not file position"),
    "MB51": (PCF, "    dmg_wins = {k for k, i in dmg_t.items() if k not in first_t or i > first_t[k]}",
             "    dmg_wins = {k for k, i in dmg_t.items() if k not in first_t or (kept[i].get(\"graded_at_utc\") or \"\")"
             " >= (kept[first_t[k]].get(\"graded_at_utc\") or \"\")}", "SD29",
             "item 8: counted_view orders by graded_at_utc (round 1), not file position"),
    "MB52": (SRF, "        g = PC.governing_grade(lines)",
             "        g = PC.governing_grade([x for x in grades if (x.get(\"target\") or {}).get(\"date\") == k[0] and "
             "(x.get(\"target\") or {}).get(\"session\") == k[1] and x.get(\"arm_id\") == a.primary_arm])",
             "SD33", "item 8: K3 hands governing_grade another list than Chapter 13 (every grading version)"),
    "MB53": (PCF, "            for g in existing:\n                if g.get(\"state\") == ERROR_SEAL_DAMAGED:\n                    n = owner_notice_for_grade(",
             "            for g in []:\n                if g.get(\"state\") == ERROR_SEAL_DAMAGED:\n                    n = owner_notice_for_grade(", "SD30",
             "item 9: a failed notice is retried only for this run's damaged grades"),
    "MB54": (PCF, "            if not isinstance(nc, list):\n                err = err or (",
             "            if False:\n                err = err or (", "SD31", "item 11: a non-list not-counted value raises TypeError"),
    "MB55": (SRF, "    if not (a.primary_arm or \"\").strip():\n", "    if not a.primary_arm:\n", "SD34",
             "item 12: a whitespace-only --primary-arm is not refused"),
    "MB57": (PCF, "    kept = [g for g in grades if not g.get(\"recorded_only\")]\n    dmg_t, first_t = {}, {}",
             "    kept = list(grades)\n    dmg_t, first_t = {}, {}", "SD36",
             "Y13: counted_view keeps recorded_only lines (a released key counted once it is not due)"),
    # MB56 (every grade of a line holds the slot, not only its newest; round 2, SD35) is retired in fix
    # round 3: with Q5's fresh decision the target-level damage is written again after a restored
    # first-slot line, so the newest-per-line rule changes no primary-arm result (measured: survives
    # all 48 gates; READY_s460a "Mutants"). The rule stays (Beta R1 Q5: keep newest-per-line).
    # ---- B133 fix round 3 (s460a; owner 2026-12-20 8:19 AM; Beta R1): one per fix, killed by its new gate
    "MB58": (PCF, "                      else g for g in existing]\n",
             "                      else g for g in existing][:0] + list(existing)\n", "SD37",
             "Q2: the hold covers only this run's new grades, not grades already in the file"),
    "MB59": (SRF, "        if info[\"not_counted\"]:\n            base[\"not_counted\"]",
             "        if False:\n            base[\"not_counted\"]", "SD38",
             "Q2: K3 records only notice-eligible keys (an ERROR_MISSING release holds nothing)"),
    "MB60": ("chapter_13_diagnostics.py", "and grade[\"state\"] in PC.IN_HIT_RATE and due_unsettled is None)",
             "and grade[\"state\"] in PC.IN_HIT_RATE)", "SD39",
             "Q3: with no grade on this version, another version's grade is the counted due grade"),
    "MB61": (PCF, "                        and not _side_changed(existing, prev, g):",
             "                        and True:", "SD40",
             "Q5: a repeat is suppressed although the governing side changed"),
    "MB66": (PCF, "                        and not _side_changed(existing, prev, g):",
             "                        and True:", "SD35",
             "E2: no fresh decision when the governing side changes (SD35's sequence)"),
    "MB62": (SRF, "        grade_lock.enter_context(PC.file_lock(p[\"grades\"]))\n", "        pass\n", "SD41",
             "Q10: K3 does not hold the grade-file lock from its grade read through 'releasing'"),
    "MB63": (PCF, "            if field not in o:\n                continue\n            nc = o[field]\n",
             "            nc = o.get(field)\n            if nc is None:\n                continue\n", "SD42",
             "Q7: a present null hold field is read as absent"),
    "MB64": (PCF, "            err = err or f\"ValueError: release record line {n} cannot be decoded ({type(e).__name__})\"\n",
             "            pass\n", "SD42", "Q7: an undecodable closed release line is skipped silently"),
    "MB65": (PCF, "                    err = err or (f\"ValueError: release record line {n}: a {field} member does \"",
             "                    err = err if True else (f\"ValueError: release record line {n}: a {field} member does \"",
             "SD42", "Q7: a bad hold-list member is skipped silently"),
    "MB67": (PCF, "            if line.endswith(TORN_CLOSER.rstrip(b\"\\n\")):\n",
             "            if False:\n", "SD27",
             "Q7 side: a torn tail K3 closed is read as an undecodable line (an error on every run)"),
    # ---- B133 fix round 4 (s479a; owner 2026-12-20 1:05 PM, item 1; attack s474a F2, F3, F5)
    "MB68": (PCF, "                        if _could_be_named(k, existing, err_bound)}",
             "                        if True}", "SD43",
             "F2: the record error's hold widened back to every damaged key (round 3)"),
    "MB69": (PCF, "            later = [t for t in stamps[i:] if t is not None]\n",
             "            later = []\n", "SD43",
             "F2: a readable later line's stamp does not bound a bad line (mtime only)"),
    "MB70": (PCF, "            b = min(later) if later else mtime\n",
             "            b = min(later) if later else None\n", "SD43",
             "F2: a bad last line is unbounded (no mtime bound)"),
    "MB71": (PCF, "        for g in existing_v:\n            k = _grade_target_key(g)\n",
             "        for g in existing:\n            k = _grade_target_key(g)\n", "SD48",
             "F3: standing read from the full grade file, not the held view (round 3); re-credited in round 5 "
             "from SD44 (round 5's notice check also drops that notice; SD48 'after' sees the missing damage line)"),
    "MB72": (PCF, "        after_final[:] = [af for af in after_final\n",
             "        after_final[:] = after_final or [af for af in after_final\n", "SD44",
             "F3: a key held by the record error still gets an after-final notice"),
    "MB73": ("chapter_13_diagnostics.py",
             "    if grade is not None and grade[\"state\"] in PC.IN_HIT_RATE and due_unsettled is None:\n",
             "    if grade is not None and grade[\"state\"] in PC.IN_HIT_RATE:\n", "SD45",
             "F5: the pool is read while the due answer is unsettled (exact_hits = another version's hit)"),
    "MB74": ("chapter_13_diagnostics.py", "        if sealed_block.get(\"due_unsettled\"):\n",
             "        if False:\n", "SD45",
             "F5: the unsettled flag is not carried into prediction_validation (grade_state, membership_hit)"),
    # ---- B133 fix round 5 (s487a; owner 2026-12-20 3:16 PM block, item 3; Beta R2 Q1, Q6, Q10)
    "MB75": (PCF, "        if release_record_error:\n            err_keys = {_grade_target_key(g) for g in existing} - locked - confirmed - {None}\n",
             "        if False:\n            err_keys = {_grade_target_key(g) for g in existing} - locked - confirmed - {None}\n", "SD46",
             "Q1: the read-error unsettled rule removed (round 4 had it for damaged keys only; here none)"),
    "MB76": (PCF, "            err_keys = {_grade_target_key(g) for g in existing} - locked - confirmed - {None}\n",
             "            err_keys = {_grade_target_key(g) for g in existing if _is_target_damage(g)} - locked - confirmed - {None}\n",
             "SD47", "Q1: unsettled only for damaged keys (round 4): a possible missing release is not covered"),
    "MB77": (PCF, "                      else g for g in existing_v]\n",
             "                      else g for g in existing_v][:0] + list(existing_v)\n", "SD46",
             "Q1: the unsettled rule applied to new grades only (an existing hit still counts)"),
    "MB78": ("chapter_13_diagnostics.py",
             "    if primary is not None and [primary, due[0], due[1]] in (out.get(\"release_record_unsettled\") or []):\n",
             "    if False:\n", "SD47", "Q1: Chapter 13 does not mark an unsettled due key unsettled"),
    "MB79": (PCF, "        after_final[:] = [af for af in after_final\n                          if _after_final_told(",
             "        after_final[:] = after_final or [af for af in after_final\n                          if _after_final_told(",
             "SD48", "Q6: the notice check removed (re-pointed in round 5b: the filter calls _after_final_told)"),
    "MB80": ("chapter_13_diagnostics.py", '            "pool_size": 0,\n', '            "pool_size": 100,\n', "SD45",
             "Q10 (Beta's surviving mutation): pool size 100 while unsettled"),
    "MB81": ("chapter_13_diagnostics.py", '                prediction_validation["grade_state"] = GRADE_STATE_UNSETTLED\n',
             '                prediction_validation["grade_state"] = "GRADED_MISS"\n', "SD45",
             "Q10 (Beta's surviving mutation): GRADED_MISS instead of UNSETTLED"),
    "MB82": ("chapter_13_diagnostics.py", '            prediction_validation["membership_hit"] = None\n',
             '            prediction_validation["membership_hit"] = False\n', "SD45",
             "Q10: membership not null while unsettled"),
    "MB83": (SRF, '            _append_line(p["release"], dict(decision, phase="releasing"))\n',
             '            _append_line(p["release"], dict({k: v for k, v in decision.items() if k != "not_counted"}, '
             'phase="releasing"))\n', "SD49",
             "Q10 (Beta's surviving mutation): not_counted removed from the first phase only"),
    "MB84": (SRF, "        grade_lock.close()          # fix round 3 (Q10): the 'releasing' line is durable; the hold is on disk\n"
             "        _move_release(a, p, cand, cand_bytes, decision if observations else base, real)\n",
             "        _move_release(a, p, cand, cand_bytes, decision if observations else base, real)\n        grade_lock.close()\n", "SD41",
             "Q10 (Beta's surviving mutation, N12): the grade lock kept through the pointer move"),
    "MB85": (SRF, "        raise NotReady(f\"no grade line made against candidate {cand.version_id} for \"",
             "        raise Refused(f\"no grade line made against candidate {cand.version_id} for \"", "A07",
             "Q10: K3 refuses (exit 2) instead of waiting (exit 3) on a candidate with no grade line"),
    # ---- B133 fix round 5b (s493a; owner 2026-12-20 4:55 PM block, item 2; attack s490a F2). X.. gates run
    # tests/test_attack_s490a.py
    "MB86": (PCF, "    if (gvid, gsha) == (version_id, dataset_sha256):\n        return True\n    t = g.get(\"target\") or {}\n",
             "    if (gvid, gsha) == (version_id, dataset_sha256):\n        return True\n    return False\n"
             "    t = g.get(\"target\") or {}\n", "X06",
             "F2: round 5's filter back (a standing grade on another version gets no notice: A07 told nowhere)"),
    "MB87": (PCF, "                              grading_version_id=sg.get(\"grading_version_id\"),\n"
                  "                              grading_dataset_sha256=sg.get(\"grading_dataset_sha256\"))\n",
             "                              grading_version_id=_ident(grading_identity, \"version_id\"),\n"
             "                              grading_dataset_sha256=gsha)\n", "X06",
             "F2: the notice signed with this run's identity (V2), as round 4 did (Q6)"),
    "MB88": (PCF, "    return own is None or (own.get(\"ledger_line\") is not None and own.get(\"state\") not in FINAL_STATES)\n",
             "    return True\n", "SD48",
             "F2 x Q6: a cross-version notice also while this version governs its own grade (SD48 'before'; "
             "re-pointed in round 5c)"),
    # ---- B133 fix round 5c (s498a; owner 2026-12-20 6:48 PM block, item 1; attack s495a F1, F3). Y.. gates run
    # tests/test_attack_s495a.py
    "MB89": (PCF, "    return own is None or (own.get(\"ledger_line\") is not None and own.get(\"state\") not in FINAL_STATES)\n",
             "    return own is None\n", "Y05",
             "F1: round 5b's rule back (a non-final line of this version blocks the notice: told nowhere)"),
    "MB90": (PCF, "    if gvid is None or not _stands_on_this_version(g, gs, gvid, gsha):\n",
             "    if not _stands_on_this_version(g, gs, gvid, gsha):\n", "SD50",
             "F3: the None guard removed (a notice signed with None)"),
    "MB43": (PCF, "        for lineno, lsha, obj, err in norm:\n            if err is not None or not isinstance(obj, dict):\n",
             "        for lineno, lsha, obj, err in norm:\n            if err == OPEN_TAIL:\n                continue\n"
             "            if err is not None or not isinstance(obj, dict):\n", "SD25",
             "ATTACK X10: a cut append with no receipt is not evidence (ERROR_MISSING)"),
}


def check(cond, tag, msg=""):
    if not cond:
        raise AssertionError(f"[{tag}] {msg}")


def _load(fname, modname):
    src = (REPO / fname).read_text(encoding="utf-8")
    m = MUTANTS.get(MUTANT)
    if m and m[0] == fname and m[1] in src:
        HITS["n"] += 1
        src = src.replace(m[1], m[2], 1)
    mod = types.ModuleType(modname)
    mod.__file__ = str(REPO / fname)
    sys.modules[modname] = mod
    exec(compile(src, str(REPO / fname), "exec"), mod.__dict__)
    return mod


def _mods():
    if "pc" not in K._MODS:
        K._MODS["pc"] = _load(PCF, "pool_contract")
        K._MODS["sr"] = _load(SRF, "stage_release")
        K._MODS["c13"] = _load("chapter_13_diagnostics.py", "chapter_13_diagnostics")
    return K._MODS["pc"], K._MODS["sr"]


# ------------------------------------------------------------------------------ helpers ----
def P(root):
    pr = root / "predictions"
    return {"led": pr / "sealed_pools.jsonl", "rec": pr / "sealed_pools.receipts.jsonl",
            "grades": pr / "pool_grades.jsonl", "notices": pr / "owner_notices.jsonl",
            "known": pr / "outcome_known.jsonl", "release": pr / "release_record.jsonl"}


def stage(root, vault):
    rc, _o, e = K.run_sr(K.base_args(root) + ["--stage", "--source", f"vault:{vault}"])
    check(rc == 0, "SETUP", f"stage rc {rc}: {e[-200:]}")


def grade(root, pointer="daily3_candidate.json", known=None):
    pc, _sr = _mods()
    q = P(root)
    return K.C13().load_sealed_grading(dataset_pointer=str(root / pointer), sealed_ledger=str(q["led"]),
                                       pool_grades=str(q["grades"]), sealed_arm=ARM,
                                       outcome_known_log=str(known or q["known"]))[2]


def release(root, dc):
    return K.run_sr(K.base_args(root) + ["--release", "--delay-config", str(dc), "--primary-arm", ARM])


def grades_for_target(root, state=None):
    out = [g for g in K.read_grades(P(root)["grades"])
           if (g.get("target") or {}).get("date") == K.TARGET[0]
           and (g.get("target") or {}).get("session") == K.TARGET[1]]
    return [g for g in out if state is None or g["state"] == state]


def notices(root):
    f = P(root)["notices"]
    return [json.loads(x) for x in f.read_text().splitlines() if x.strip()] if f.is_file() else []


def codes(g):
    return sorted({e.get("code") for e in ((g or {}).get("damage") or {}).get("evidence", [])})


def released(root):
    return (root / "daily3_current.json").read_bytes() == (root / "daily3_candidate.json").read_bytes()


def release_lines(root):
    f = P(root)["release"]
    out = []
    for x in (f.read_text().splitlines() if f.is_file() else []):
        try:
            out.append(json.loads(x))
        except ValueError:
            continue                       # a torn tail closed by K3 (SD27), or a damaged line (SD42)
    return out


DMG = "ERROR_SEAL_DAMAGED"


def damaged_then_released(tag, root, dc, want_codes):
    """The common check: the target's outcome is ERROR_SEAL_DAMAGED (never ERROR_MISSING), with
    the evidence codes wanted, a notice on disk after grading, and the release goes through with
    the key recorded as not counted."""
    blk = grade(root)
    st = (blk.get("due_grade") or {}).get("state")
    tl = [g for g in grades_for_target(root) if g.get("ledger_line") is None]
    check(not any(g["state"] == "ERROR_MISSING" for g in tl), tag,
          f"a target-level ERROR_MISSING was written: {[g['state'] for g in tl]}")
    dm = grades_for_target(root, DMG)
    check(dm, tag, f"no {DMG} grade for the target; due state {st}; target-level {[g['state'] for g in tl]}")
    check(st == DMG, tag, f"Chapter 13 reports the due grade as {st}, not {DMG}")
    sm = blk.get("summary_current") or {}
    check(sm.get("seal_damaged") == 1 and sm.get("graded") == 0, tag,
          f"summary_current seal_damaged {sm.get('seal_damaged')} graded {sm.get('graded')}")
    have = set().union(*[set(codes(g)) for g in dm])
    check(set(want_codes) <= have, tag, f"evidence codes {sorted(have)} lack {sorted(set(want_codes) - have)}")
    ns = [n for n in notices(root) if n.get("code") == "SEAL_DAMAGED"]
    check(ns and all(n["target"] == {"date": K.TARGET[0], "session": K.TARGET[1]} for n in ns), tag,
          f"no owner notice on disk after grading ({len(ns)})")
    rc, o, e = release(root, dc)
    check(rc == 0 and released(root), tag, f"release rc {rc} released {released(root)}: {(o + e)[-300:]}")
    rl = [r for r in release_lines(root) if r.get("phase") == "released"]
    nc = (rl[-1] if rl else {}).get("seal_damaged_not_counted") or []
    check(len(nc) == 1 and nc[0]["outcome"] == DMG and nc[0]["arm_id"] == ARM, tag,
          f"release line does not record the key as seal damaged, not counted: {nc}")
    check(nc[0]["notice_key"] in {n["notice_key"] for n in notices(root)}, tag, "release names no notice on disk")
    return {"due": st, "codes": sorted(have), "notices": len(ns)}


# -------------------------------------------------------------------------------- gates ----
def test_SD1_damaged_line():
    _mods()
    w, root, vault, dc = K.practice_root("sd1")
    q = P(root)
    q["led"].parent.mkdir(parents=True, exist_ok=True)
    q["led"].write_text('{"arm_id": "step6_k20", broken\n')
    stage(root, vault)
    return damaged_then_released("SD1", root, dc, ["LINE_UNREADABLE"])


def test_SD2_receipts_lost():
    _mods()
    w, root, vault, dc = K.practice_root("sd2")
    K.seal_now(root)
    P(root)["rec"].unlink()
    stage(root, vault)
    return damaged_then_released("SD2", root, dc, ["RECEIPTS_FILE_LOST", "LINE_NO_RECEIPT"])


def test_SD3_tampered_record():
    _mods()
    w, root, vault, dc = K.practice_root("sd3")
    K.seal_now(root)
    led = P(root)["led"]
    o = json.loads(led.read_text())
    o["settings"] = {"selftest": "tampered"}          # valid JSON, other bytes than the receipt names
    led.write_text(json.dumps(o, sort_keys=True, separators=(",", ":")) + "\n")
    stage(root, vault)
    return damaged_then_released("SD3", root, dc, ["RECEIPT_NAMES_OTHER_BYTES", "LINE_NO_RECEIPT"])


def test_SD4_unreceipted_line():
    pc, _sr = _mods()
    w, root, vault, dc = K.practice_root("sd4")
    K.seal_now(root, arm="other_arm")                  # a good seal of another arm: receipts exist
    rec = K.make_record(K.pool_hit(), pc.utc_now_z(), arm=ARM)
    with open(P(root)["led"], "a") as f:              # the line reached disk, its receipt did not
        f.write(json.dumps(rec, sort_keys=True, separators=(",", ":")) + "\n")
    stage(root, vault)
    r = damaged_then_released("SD4", root, dc, ["LINE_NO_RECEIPT"])
    other = [g for g in K.read_grades(P(root)["grades"]) if g.get("arm_id") == "other_arm"
             and g["state"] in ("GRADED_HIT", "GRADED_MISS")]
    check(other, "SD4", "the other arm's good seal was not graded normally")
    return r


def test_SD5_retryable_then_final():
    _mods()
    w, root, vault, dc = K.practice_root("sd5")
    K.seal_now(root)
    stage(root, vault)
    grade(root, known=w / "not_there.jsonl")           # outcome-known log not found: retryable
    st1 = [g["state"] for g in grades_for_target(root)]
    check(st1 == ["ERROR_SEAL_UNPROVEN"], "SD5", f"first grade {st1}")
    rc, o, e = release(root, dc)
    check(rc == 3 and not released(root), "SD5", f"release on a retryable state: rc {rc}, released {released(root)}")
    grade(root)                                        # the same candidate, the log found
    st2 = [(g["state"], g.get("regrade_of_state")) for g in grades_for_target(root)]
    check(st2 == [("ERROR_SEAL_UNPROVEN", None), ("GRADED_HIT", "ERROR_SEAL_UNPROVEN")], "SD5",
          f"same-candidate regrade did not write the final state: {st2}")
    n = len(K.read_grades(P(root)["grades"]))
    grade(root)
    check(len(K.read_grades(P(root)["grades"])) == n, "SD5", "grading twice without a change added a line")
    rc, o, e = release(root, dc)
    check(rc == 0 and released(root), "SD5", f"release after the final grade: rc {rc} {(o + e)[-200:]}")
    return {"states": st2}


def test_SD6_hit_count():
    pc, _sr = _mods()
    out = {}
    for name, damage in (("sd6_ok", False), ("sd6_dmg", True)):
        w, root, vault, dc = K.practice_root(name)
        K.seal_now(root)
        grade(root, pointer="daily3_current.json")     # first decision pinned (PENDING on V1)
        if damage:
            led = P(root)["led"]
            led.write_bytes(led.read_bytes()[:-40] + b"#\n")   # the valid sealed line is damaged
        stage(root, vault)
        grade(root)
        latest = {}                                    # the latest grade per ledger line / target
        for g in K.read_grades(P(root)["grades"]):
            t = g.get("target") or {}
            lk = (("line", g["ledger_line"], g["line_sha256"]) if g.get("ledger_line") is not None
                  else ("missing", g.get("arm_id"), t.get("date"), t.get("session")))
            latest[lk] = g
        mine = [g for g in latest.values() if g.get("arm_id") == ARM
                and ((g.get("target") or {}).get("date"), (g.get("target") or {}).get("session")) == K.TARGET]
        out[name] = (pc.summarize(mine), pc.miss_streak(mine, ARM), mine)
    ok, dmg = out["sd6_ok"][0], out["sd6_dmg"][0]
    check(ok["graded"] == 1 and ok.get("seal_damaged") == 0, "SD6", f"undamaged summary {ok}")
    check(dmg.get("seal_damaged") == 1, "SD6", f"the damaged draw is not its own number in the summary: {dmg}")
    check(dmg["graded"] == 0 and dmg["hits"] == 0 and dmg["expected_hits"] == 0, "SD6",
          f"the damaged draw entered a hit-rate denominator: {dmg}")
    check(dmg["counts"].get("ERROR_MISSING", 0) == 0, "SD6", "the damaged draw reads as not sealed")
    check(out["sd6_dmg"][1]["counted"] == 0, "SD6", "the miss streak counted the damaged draw")
    tl = [g for g in out["sd6_dmg"][2] if g["state"] == DMG]
    check(tl and "PINNED_LINE_LOST" in codes(tl[-1]), "SD6", f"pinned line damage not named: {[codes(g) for g in tl]}")
    return {"ok": {k: ok[k] for k in ("graded", "seal_damaged")}, "dmg": {k: dmg[k] for k in ("graded", "seal_damaged")}}


def test_SD7_nothing_shows_a_seal():
    _mods()
    w, root, vault, dc = K.practice_root("sd7")
    stage(root, vault)
    blk = grade(root)
    st = (blk.get("due_grade") or {}).get("state")
    check(st == "ERROR_MISSING", "SD7", f"no seal files and no grades: state {st}")
    check(not notices(root), "SD7", "a notice was written with no damage")
    rc, o, e = release(root, dc)
    check(rc == 0 and released(root), "SD7", f"release rc {rc}")
    return {"due": st}


def test_SD8_receipted_malformed():
    pc, _sr = _mods()
    w, root, vault, dc = K.practice_root("sd8")
    rec = K.make_record(K.pool_hit(), pc.utc_now_z(), arm=ARM)
    rec["record_sha256"] = "0" * 64                    # fails its own digest; sealed with a receipt
    pc.append_sealed(P(root)["led"], [rec])
    stage(root, vault)
    r = damaged_then_released("SD8", root, dc, ["RECEIPTED_RECORD_MALFORMED"])
    check(not grades_for_target(root, "ERROR_MALFORMED"), "SD8", "a final ERROR_MALFORMED was written")
    return r


def test_SD9_one_notice_release_writes_missing():
    _mods()
    w, root, vault, dc = K.practice_root("sd9")
    K.seal_now(root)
    P(root)["rec"].unlink()
    stage(root, vault)
    grade(root)
    grade(root)
    n1 = notices(root)
    check(len(n1) == 1, "SD9", f"two grade runs gave {len(n1)} notices for one damage")
    P(root)["notices"].unlink()                        # the grader's line lost (crash window)
    rc, o, e = release(root, dc)
    n2 = notices(root)
    check(rc == 0 and released(root), "SD9", f"release rc {rc}")
    check(len(n2) == 1 and n2[0]["notice_key"] == n1[0]["notice_key"] and n2[0]["written_by"] == "release",
          "SD9", f"the release did not write the missing notice: {[(n['written_by'], n['notice_key'][:8]) for n in n2]}")
    blob = json.dumps(n2)
    check(not re.search(r'"(draw|value|raw_value|actual_value)"', blob), "SD9", "a notice carries a value field")
    return {"notice": n2[0]["notice_key"][:12]}


def test_SD10_torn_then_reseal():
    pc, _sr = _mods()
    w, root, vault, dc = K.practice_root("sd10")
    led = P(root)["led"]
    led.parent.mkdir(parents=True, exist_ok=True)
    led.write_bytes(b'{"arm_id":"step6_k20","target":')   # a cut append (open tail)
    K.seal_now(root)                                       # closes the tail, seals again
    stage(root, vault)
    blk = grade(root)
    st = (blk.get("due_grade") or {}).get("state")
    check(st in ("GRADED_HIT", "GRADED_MISS"), "SD10", f"a good reseal after a torn line: state {st}")
    rc, o, e = release(root, dc)
    check(rc == 0, "SD10", f"release rc {rc}")
    rl = [r for r in release_lines(root) if r.get("phase") == "released"]
    check(not rl[-1].get("seal_damaged_not_counted"), "SD10", "a counted draw was marked seal damaged")
    return {"due": st}


def test_SD11_receipts_unreadable():
    _mods()
    w, root, vault, dc = K.practice_root("sd11")
    K.seal_now(root)
    rp = P(root)["rec"]
    rp.unlink()
    rp.mkdir()                                             # cannot be read as a file
    stage(root, vault)
    return damaged_then_released("SD11", root, dc, ["RECEIPTS_FILE_UNREADABLE"])


def test_SD12_files_gone_grade_shows_seal():
    _mods()
    w, root, vault, dc = K.practice_root("sd12")
    K.seal_now(root)
    grade(root, pointer="daily3_current.json")             # the grade file now shows the seal
    P(root)["led"].unlink()
    P(root)["rec"].unlink()
    stage(root, vault)
    return damaged_then_released("SD12", root, dc, ["LEDGER_MISSING_SEAL_SHOWN", "GRADED_LINE_CHANGED",
                                                    "PINNED_LINE_LOST"])


def _git_pc(rev):
    src = subprocess.run(["git", "-C", str(REPO), "show", f"{rev}:pool_contract.py"], capture_output=True,
                         check=True).stdout.decode("utf-8")
    m = types.ModuleType("pool_contract_" + rev)
    m.__file__ = str(REPO / "pool_contract.py")
    exec(compile(src, f"{rev}:pool_contract.py", "exec"), m.__dict__)
    return m


def test_SD13_pin_holds_for_old_grade_file():
    pc, _sr = _mods()
    w, root, vault, dc = K.practice_root("sd13")
    q = P(root)
    q["led"].parent.mkdir(parents=True, exist_ok=True)
    line1 = json.dumps(K.make_record(K.pool_hit(), pc.utc_now_z(), arm=ARM), sort_keys=True,
                       separators=(",", ":"), ensure_ascii=True).encode("ascii")
    q["led"].write_bytes(line1 + b"\n")               # line 1: on disk, its receipt lost for now
    old = _git_pc("f7546c4")                           # the grader on main before this build
    from miner.dataset_authority import resolve_pointer

    def old_grade():                                   # load_sealed_grading's call, old grader
        fr = resolve_pointer(str(root / "daily3_current.json"))
        rows = old.load_rows(fr.path)
        dirs = [os.path.dirname(fr.path)]
        old.grade_sealed_ledger(q["led"], q["grades"], fr, rows, search_dirs=dirs,
                                due_targets=[old.latest_draw_key(rows)], arms=[ARM],
                                publications=old.Publications(dirs), outcome_known=old.OutcomeKnown(q["known"]))
    old_grade()                                        # line 1: PENDING on V1 (not final)
    miss = [(K.VAL[K.TARGET] + 500 + j) % 1000 for j in range(20)]
    old.append_sealed(q["led"], [K.make_record(miss, old.utc_now_z(), arm=ARM)])
    old_grade()                                        # line 2 takes the first slot and is pinned
    with open(q["rec"], "a") as f:                     # the repair: line 1's receipt appears
        f.write(json.dumps({"schema": "tfm.e2e.pool_seal_receipt.v1", "ledger_line": 1,
                            "line_sha256": K.sha256_bytes(line1), "record_sha256": None,
                            "durable_utc": pc.utc_now_z()}) + "\n")
    stage(root, vault)
    blk = grade(root)
    l1 = [g["state"] for g in K.read_grades(q["grades"]) if g.get("ledger_line") == 1]
    st = (blk.get("due_grade") or {}).get("state")
    check(l1[-1:] == ["SUPERSEDED"] and st == "GRADED_MISS", "SD13",
          f"the first decision moved after the repair: line 1 {l1}, due {st}")
    return {"line1": l1, "due": st}


# ------------------------------------------------- B133 fix round 1 (s437a) gates ----
# Owner 2026-12-19 3:31 PM, answering ATTACK_s430a "For the owner" 1-6 (word for word in the READY):
#   1 seal-damaged governs: release now, not counted, with the notice
#   2 a final counted grade stands, with one notice, only when the grade line shows the seal
#     still checked out when it was made; else seal-damaged governs
#   3 released as not counted is never counted later; a restored receipt is recorded only
#   4 a notice that cannot be written is recorded where WATCHER and the owner see it; grading goes on
#   5 K3's release refuses to run without the primary arm


def _grade_or_fail(gate, tag, root):
    """A grade run that raises is this gate's failure (the guard under test is 'does not stop')."""
    try:
        return grade(root)
    except Exception as e:  # noqa: BLE001
        check(False, gate, f"{tag}: the grade run raised {type(e).__name__}: {str(e)[:160]}")


def _rewrite_receipts(root, fn):
    rp = P(root)["rec"]
    rs = [json.loads(x) for x in rp.read_text().splitlines() if x.strip()]
    rp.write_text("".join(json.dumps(fn(r)) + "\n" for r in rs))


def _dmg_rec_empty(root):
    P(root)["rec"].write_bytes(b"")


def _dmg_rec_other_hash(root):
    _rewrite_receipts(root, lambda r: dict(r, line_sha256="0" * 64))


def _dmg_rec_other_line(root):
    _rewrite_receipts(root, lambda r: dict(r, ledger_line=r["ledger_line"] + 1))


def _dmg_rec_mode000(root):
    os.chmod(P(root)["rec"], 0)


def _dmg_rec_deleted(root):
    P(root)["rec"].unlink()


def _dmg_line_rewritten(root):
    led = P(root)["led"]
    led.write_text(json.dumps(json.loads(led.read_text()), sort_keys=True) + "\n")   # same JSON, other bytes


F1_ROWS = (("receipts_emptied", _dmg_rec_empty), ("receipt_other_hash", _dmg_rec_other_hash),
           ("receipt_other_line", _dmg_rec_other_line), ("receipts_mode000", _dmg_rec_mode000),
           ("receipts_deleted", _dmg_rec_deleted), ("line_rewritten", _dmg_line_rewritten))


def test_SD14_f1_matrix_both_orders():
    """ATTACK F1 (A1, A2) and owner answer 1: the six damages of the attack's matrix, made before
    any grade (pre=0) and after the loop's normal PENDING grade on the released version (pre=1):
    the due grade is ERROR_SEAL_DAMAGED, the line at the damaged pin claims no slot, a second
    grade run adds nothing, the release goes through at once as not counted, with one notice."""
    _mods()
    res = {}
    for pre in (0, 1):
        for name, dmg in F1_ROWS:
            tag = f"SD14 {name} pre={pre}"
            w, root, vault, dc = K.practice_root(f"sd14_{name}_{pre}")
            K.seal_now(root)
            if pre:
                grade(root, pointer="daily3_current.json")
                st0 = [g["state"] for g in grades_for_target(root)]
                check(st0 == ["PENDING"], "SD14", f"{tag}: fixture PENDING grade {st0}")
            dmg(root)
            try:
                stage(root, vault)
                blk = _grade_or_fail("SD14", tag, root)
                n_lines = len(K.read_grades(P(root)["grades"]))
                blk2 = grade(root)
                due = (blk.get("due_grade") or {}).get("state")
                check(due == DMG and (blk2.get("due_grade") or {}).get("state") == DMG, "SD14",
                      f"{tag}: due grade {due}")
                check(len(K.read_grades(P(root)["grades"])) == n_lines, "SD14",
                      f"{tag}: a second grade run on unchanged damage added a line")
                cand = json.loads((root / "daily3_candidate.json").read_text())["sha256"]
                claim = [g for g in grades_for_target(root) if g.get("ledger_line") is not None
                         and g.get("grading_dataset_sha256") == cand and g.get("first_for_key")]
                check(not claim, "SD14", f"{tag}: a line on the candidate still claims the slot "
                      f"{[(g['state'], g['ledger_line']) for g in claim]}")
                sm = blk2.get("summary_current") or {}
                check(sm.get("graded") == 0 and sm.get("seal_damaged") == 1, "SD14",
                      f"{tag}: summary graded {sm.get('graded')} seal_damaged {sm.get('seal_damaged')}")
                rc, o, e = release(root, dc)
                check(rc == 0 and released(root), "SD14", f"{tag}: release rc {rc}: {(o + e)[-200:]}")
                rl = [r for r in release_lines(root) if r.get("phase") == "released"]
                nc = rl[-1].get("seal_damaged_not_counted") or []
                check(len(nc) == 1 and nc[0]["outcome"] == DMG, "SD14", f"{tag}: release line {nc}")
                ns = notices(root)
                check(len(ns) == 1 and ns[0]["code"] == "SEAL_DAMAGED"
                      and "released without waiting" not in ns[0]["message"], "SD14",
                      f"{tag}: notices {[(n['code'], n['written_by']) for n in ns]}")
                res[f"{name}/{pre}"] = due
            finally:
                if P(root)["rec"].exists():
                    os.chmod(P(root)["rec"], 0o644)
    return res


def _hit_on_candidate(name):
    w, root, vault, dc = K.practice_root(name)
    K.seal_now(root)
    stage(root, vault)
    blk = grade(root)
    check((blk.get("due_grade") or {}).get("state") == "GRADED_HIT", "SETUP", f"{name}: no hit")
    return w, root, vault, dc


def test_SD15_final_grade_before_damage():
    """ATTACK F2 (A4), F3 (A3) and owner answer 2, both sides.
    (a) a final hit whose grade line shows it was made under a checked seal (state GRADED_HIT,
        first_for_key, ledger_line + line_sha256 + grade_key naming the bytes graded, and
        seal_durable_utc, which the live grader writes only after matching a receipt to those
        bytes): after the receipts are lost, the line is rewritten, or the ledger is gone (Chapter
        13 then gives no prediction list and does not crash), the hit stands and is counted,
        exactly one notice (SEAL_DAMAGED_AFTER_FINAL_GRADE, state GRADED_HIT), no seal-damaged
        number, released counted; grading the released version adds no notice.
    (b) the same hit line without seal_durable_utc (a line that cannot show it: replay mode, a
        grader before fix 4; made here by removing the field from the stored line): seal damaged
        governs: due ERROR_SEAL_DAMAGED, summary graded 0 and seal_damaged 1, no miss counted,
        released as not counted with a SEAL_DAMAGED notice.
    (c) a hit graded by the grader on main before this build (f7546c4) writes seal_durable_utc,
        so it shows the checked seal: it stands like (a)."""
    pc, _sr = _mods()
    res = {}
    for name, dmg in (("lost", _dmg_rec_deleted), ("rewritten", _dmg_line_rewritten),
                      ("ledger_gone", lambda r: P(r)["led"].unlink()), ("main_grader", _dmg_rec_deleted)):
        tag = f"SD15 {name}"
        if name == "main_grader":
            w, root, vault, dc = K.practice_root("sd15c")
            K.seal_now(root)
            stage(root, vault)
            _old_grade(root)
        else:
            w, root, vault, dc = _hit_on_candidate(f"sd15a_{name}")
        hit = [g for g in grades_for_target(root) if g["state"] == "GRADED_HIT"][-1]
        check(pc.grade_shows_checked_seal(hit) and hit.get("seal_durable_utc"), "SD15",
              f"{tag}: the hit's line does not show the checked seal: {sorted(hit)}")
        dmg(root)
        blk = _grade_or_fail("SD15", tag, root)
        blk = _grade_or_fail("SD15", tag, root)
        due = (blk.get("due_grade") or {}).get("state")
        sm = blk.get("summary_current") or {}
        check(due == "GRADED_HIT" and sm.get("graded") == 1 and sm.get("hits") == 1
              and sm.get("seal_damaged") == 0, "SD15",
              f"{tag}: due {due}, summary graded {sm.get('graded')} seal_damaged {sm.get('seal_damaged')}")
        check(not grades_for_target(root, DMG), "SD15", f"{tag}: an {DMG} grade was written beside the hit")
        ns = notices(root)
        check(len(ns) == 1 and ns[0]["code"] == "SEAL_DAMAGED_AFTER_FINAL_GRADE" and ns[0]["state"] == "GRADED_HIT",
              "SD15", f"{tag}: notices {[(n['code'], n['state']) for n in ns]}")
        check([x["state"] for x in blk.get("seal_damaged_after_final") or []] == ["GRADED_HIT"], "SD15",
              f"{tag}: Chapter 13 block {blk.get('seal_damaged_after_final')}")
        rc, o, e = release(root, dc)
        rl = [r for r in release_lines(root) if r.get("phase") == "released"]
        check(rc == 0 and released(root) and not rl[-1].get("seal_damaged_not_counted"), "SD15",
              f"{tag}: release rc {rc} {(o + e)[-200:]} {rl[-1:] and rl[-1].get('seal_damaged_not_counted')}")
        try:
            blk = grade(root, pointer="daily3_current.json")
        except Exception as e:  # noqa: BLE001
            check(False, "SD15", f"{tag}: grading the released version raised {type(e).__name__}")
        check(len(notices(root)) == 1 and (blk.get("summary_current") or {}).get("seal_damaged") == 0, "SD15",
              f"{tag}: after release {len(notices(root))} notices")
        res[tag] = due
    # (b) the record cannot show it
    w, root, vault, dc = _hit_on_candidate("sd15b")
    q = P(root)
    lines = q["grades"].read_text().splitlines()
    out = []
    for x in lines:
        o = json.loads(x)
        if o.get("state") == "GRADED_HIT":
            o.pop("seal_durable_utc", None)
        out.append(json.dumps(o, sort_keys=True, separators=(",", ":")))
    q["grades"].write_text("".join(x + "\n" for x in out))
    hit = [g for g in grades_for_target(root) if g["state"] == "GRADED_HIT"]
    check(hit and not pc.grade_shows_checked_seal(hit[-1]), "SD15", "SD15b: fixture still shows the seal")
    q["rec"].unlink()
    blk = _grade_or_fail("SD15", "SD15b", root)
    due = (blk.get("due_grade") or {}).get("state")
    sm = blk.get("summary_current") or {}
    check(due == DMG and sm.get("graded") == 0 and sm.get("hits") == 0 and sm.get("seal_damaged") == 1
          and sm["counts"].get("GRADED_HIT") == 0, "SD15",
          f"SD15b: due {due}, summary {sm.get('graded')} graded {sm.get('seal_damaged')} seal_damaged")
    check(blk["miss_streak"]["counted"] == 0, "SD15", f"SD15b: miss streak counted {blk['miss_streak']}")
    rc, o, e = release(root, dc)
    rl = [r for r in release_lines(root) if r.get("phase") == "released"]
    nc = (rl[-1] if rl else {}).get("seal_damaged_not_counted") or []
    ns = notices(root)
    check(rc == 0 and len(nc) == 1 and len(ns) == 1 and ns[0]["code"] == "SEAL_DAMAGED", "SD15",
          f"SD15b: release rc {rc} not_counted {nc} notices {[(n['code'], n['state']) for n in ns]}")
    res["SD15b"] = due
    return res


def _old_grade(root, pointer="daily3_candidate.json"):
    """load_sealed_grading's call, made with the grader on main before this build (f7546c4)."""
    q = P(root)
    old = _git_pc("f7546c4")
    from miner.dataset_authority import resolve_pointer
    fr = resolve_pointer(str(root / pointer))
    rows = old.load_rows(fr.path)
    dirs = [os.path.dirname(fr.path)]
    old.grade_sealed_ledger(q["led"], q["grades"], fr, rows, search_dirs=dirs,
                            due_targets=[old.latest_draw_key(rows)], arms=[ARM],
                            publications=old.Publications(dirs), outcome_known=old.OutcomeKnown(q["known"]))


def test_SD16_released_not_counted_stays():
    """ATTACK F4 (A6) and owner answer 3.
    (a) released as seal damaged, not counted; the receipts file is restored; Chapter 13 grades
        the released version twice: the regrade is on disk (recorded_only, in_hit_rate false,
        recorded_only_why), the due grade stays ERROR_SEAL_DAMAGED, the summary counts no hit and
        one seal-damaged draw, the miss streak counts nothing; the release record says not counted.
    (b) the release record cannot be read (a directory) when the receipts come back: fix round 2
        (owner 2026-12-19 10:41 PM item 3): those runs write no line grade for a key graded seal
        damaged, Chapter 13's record says why and names the key; once the record reads again, it
        decides (here: released not counted, so the regrade is recorded only).
    (c) NOT covered by a ruling (READY 'For the owner'): the receipts come back BEFORE any release:
        the regrade is newer than the seal-damaged grade and governs (counted, one outcome), the
        release goes through counted; the notice already written stays."""
    _mods()
    res = {}
    for case in ("a", "b", "c"):
        w, root, vault, dc = K.practice_root(f"sd16{case}")
        K.seal_now(root)
        rp = P(root)["rec"]
        saved = rp.read_bytes()
        rp.unlink()
        stage(root, vault)
        grade(root)
        if case != "c":
            rc, o, e = release(root, dc)
            rl = [x for x in release_lines(root) if x.get("phase") == "released"]
            check(rc == 0 and rl and rl[-1].get("seal_damaged_not_counted"), "SD16",
                  f"{case}: setup: not released as not counted")
        if case == "b":
            rr = P(root)["release"]
            keep = rr.read_bytes()
            rr.unlink()
            rr.mkdir()
        rp.write_bytes(saved)
        ptr = "daily3_candidate.json" if case == "c" else "daily3_current.json"
        for _ in range(2):
            blk = grade(root, pointer=ptr)
            sm = blk.get("summary_current") or {}
            due = (blk.get("due_grade") or {}).get("state")
            if case == "c":
                check(due == "GRADED_HIT" and sm.get("graded") == 1 and sm.get("seal_damaged") == 0, "SD16",
                      f"c: restored before release: due {due}, graded {sm.get('graded')} "
                      f"seal_damaged {sm.get('seal_damaged')}")
                continue
            check(due == DMG and sm.get("graded") == 0 and sm.get("hits") == 0 and sm.get("seal_damaged") == 1,
                  "SD16", f"{case}: released as not counted, now: due {due}, summary graded {sm.get('graded')} "
                  f"seal_damaged {sm.get('seal_damaged')}")
            check(blk["miss_streak"]["counted"] == 0 and blk["counted_due"] is False, "SD16",
                  f"{case}: miss streak {blk['miss_streak']} counted_due {blk['counted_due']}")
            check((case == "b") == bool(blk.get("release_record_error")), "SD16",
                  f"{case}: release_record_error {blk.get('release_record_error')}")
        if case == "b":
            # fix round 2 (item 3): the unreadable runs wrote no line grade for the key; the next
            # run that reads the record decides (released not counted: recorded only)
            hit = [g for g in grades_for_target(root) if g.get("ledger_line") is not None and g["state"] == "GRADED_HIT"]
            check(not hit and blk.get("release_record_held") == [[ARM, *K.TARGET]], "SD16",
                  f"b: line grades written while the record was unreadable: {len(hit)}; held {blk.get('release_record_held')}")
            rr.rmdir()
            rr.write_bytes(keep)
            blk = grade(root, pointer=ptr)
            check(_due(blk) == DMG and _sm(blk) == (0, 1) and not blk.get("release_record_error"), "SD16",
                  f"b: readable again: due {_due(blk)} summary {_sm(blk)}")
        rec = [g for g in grades_for_target(root) if g.get("ledger_line") is not None and g["state"] == "GRADED_HIT"]
        if case == "c":
            check(len(rec) == 1 and not rec[0].get("recorded_only"), "SD16", f"c: regrade {rec}")
            rc, o, e = release(root, dc)
            rl = [x for x in release_lines(root) if x.get("phase") == "released"]
            check(rc == 0 and not rl[-1].get("seal_damaged_not_counted"), "SD16", f"c: release rc {rc}")
        else:
            check(len(rec) == 1 and rec[0].get("recorded_only") is True and rec[0].get("in_hit_rate") is False
                  and rec[0].get("recorded_only_why"), "SD16",
                  f"{case}: the restored receipt's regrade is not kept as recorded only: "
                  f"{[(g['state'], g.get('recorded_only')) for g in rec]}")
        check(len(notices(root)) == 1, "SD16", f"{case}: {len(notices(root))} notices")
        res[case] = due
    return res


def test_SD17_notice_cannot_be_written():
    """ATTACK F6 and owner answer 4: the notices path is a directory (and, separately, the append
    fails with ENOSPC): Chapter 13 does not raise; the grade lines are on disk (the damaged draw and
    another arm's good seal); Chapter 13's summary record (and so the --result-json 'sealed' block)
    carries owner_notice_failures; K3 does not release the damaged draw without its notice (exit 2);
    once the path is good the next grade run writes the notice, the field is absent again, and the
    release goes through."""
    import errno
    pc, _sr = _mods()
    res = {}
    for how in ("directory", "enospc"):
        tag = f"SD17 {how}"
        w, root, vault, dc = K.practice_root(f"sd17_{how}")
        K.seal_now(root, arm="other_arm")
        K.seal_now(root)
        P(root)["rec"].write_bytes(b"".join(x + b"\n" for x in P(root)["rec"].read_bytes().splitlines()[:1]))
        stage(root, vault)
        real = pc.append_owner_notice
        if how == "directory":
            P(root)["notices"].mkdir(parents=True)
        else:
            def full(path, notice):
                raise OSError(errno.ENOSPC, "No space left on device (injected)")
            pc.append_owner_notice = full
        try:
            blk = _grade_or_fail("SD17", tag, root)
            rc, o, e = release(root, dc)
        finally:
            pc.append_owner_notice = real
        fl = blk.get("owner_notice_failures") or []
        check(len(fl) == 1 and fl[0]["code"] == "SEAL_DAMAGED" and fl[0]["arm_id"] == ARM and fl[0]["error"],
              "SD17", f"{tag}: Chapter 13 block failures {fl}")
        check((blk.get("due_grade") or {}).get("state") == DMG, "SD17", f"{tag}: due {blk.get('due_grade')}")
        other = [g for g in K.read_grades(P(root)["grades"]) if g.get("arm_id") == "other_arm"]
        check(other and other[-1]["state"] == "GRADED_HIT", "SD17", f"{tag}: the other draw was not graded")
        check(rc == 2 and not released(root), "SD17", f"{tag}: released without its notice: rc {rc}")
        if how == "directory":
            P(root)["notices"].rmdir()
        blk = grade(root)
        check("owner_notice_failures" not in blk and len(notices(root)) == 1
              and notices(root)[0]["written_by"] == "grader", "SD17",
              f"{tag}: the next run did not write the notice: {blk.get('owner_notice_failures')} {len(notices(root))}")
        rc, o, e = release(root, dc)
        check(rc == 0 and released(root), "SD17", f"{tag}: release after the retry rc {rc}")
        res[how] = fl[0]["error"][:40]
    return res


def test_SD18_missing_then_damaged_same_version():
    """Mutants X02 (oldest target-level grade governs) and X07 (regrade compares the state only):
    the due key is ERROR_MISSING on the candidate; then an unreceipted line for it appears
    (ERROR_SEAL_DAMAGED, regrade_of_state ERROR_MISSING); then an unreadable line too (the damage
    codes change: a new ERROR_SEAL_DAMAGED line, regrade_of_state ERROR_SEAL_DAMAGED). One notice;
    the due grade names the newest evidence; the release records the key as not counted."""
    pc, _sr = _mods()
    w, root, vault, dc = K.practice_root("sd18")
    stage(root, vault)
    st = (grade(root).get("due_grade") or {}).get("state")
    check(st == "ERROR_MISSING", "SD18", f"fixture: {st}")
    led = P(root)["led"]
    led.parent.mkdir(parents=True, exist_ok=True)
    with open(led, "a") as f:
        f.write(json.dumps(K.make_record(K.pool_hit(), pc.utc_now_z(), arm=ARM), sort_keys=True,
                           separators=(",", ":")) + "\n")
    grade(root)
    with open(led, "a") as f:
        f.write('{"arm_id": "step6_k20", broken\n')
    blk = grade(root)
    tl = [(g["state"], g.get("regrade_of_state")) for g in grades_for_target(root) if g.get("ledger_line") is None]
    check(tl == [("ERROR_MISSING", None), (DMG, "ERROR_MISSING"), (DMG, DMG)], "SD18", f"target-level grades {tl}")
    dg = blk.get("due_grade") or {}
    check(dg.get("state") == DMG and "LINE_UNREADABLE" in (dg.get("reason") or ""), "SD18",
          f"due grade {dg.get('state')} {dg.get('reason')}")
    check(len(notices(root)) == 1, "SD18", f"{len(notices(root))} notices for one damaged key")
    rc, o, e = release(root, dc)
    rl = [r for r in release_lines(root) if r.get("phase") == "released"]
    nc = (rl[-1] if rl else {}).get("seal_damaged_not_counted") or []
    check(rc == 0 and len(nc) == 1 and nc[0]["state"] == DMG, "SD18", f"release rc {rc} not_counted {nc}")
    return {"target_level": tl}


def test_SD19_receipted_record_names_no_arm():
    """Mutant X12: a receipted line whose record names no arm (nothing else for the key) is
    ERROR_SEAL_DAMAGED (RECEIPTED_RECORD_MALFORMED), not ERROR_MISSING."""
    pc, _sr = _mods()
    w, root, vault, dc = K.practice_root("sd19")
    rec = K.make_record(K.pool_hit(), pc.utc_now_z(), arm=ARM)
    rec.pop("arm_id")
    pc.append_sealed(P(root)["led"], [rec])
    stage(root, vault)
    return damaged_then_released("SD19", root, dc, ["RECEIPTED_RECORD_MALFORMED"])


def test_SD20_stale_grade_waits():
    """Mutant X13: a governing ERROR_STALE (the producer dataset is not found) is not settled: the
    release answers NOT READY (exit 3) and moves nothing."""
    pc, _sr = _mods()
    w, root, vault, dc = K.practice_root("sd20")
    rec = pc.build_pool_record(arm_id=ARM, settings={"selftest": "k3"}, dataset_sha256="e" * 64,
                               history_rows=K.V1, target_date=K.TARGET[0], target_session=K.TARGET[1],
                               pool=K.pool_hit(), k_requested=20, generated_at_utc=pc.utc_now_z())
    pc.append_sealed(P(root)["led"], [rec])
    stage(root, vault)
    st = (grade(root).get("due_grade") or {}).get("state")
    check(st == "ERROR_STALE", "SD20", f"fixture: {st}")
    rc, o, e = release(root, dc)
    check(rc == 3 and not released(root) and "ERROR_STALE" in e, "SD20", f"release on ERROR_STALE: rc {rc} {e[-200:]}")
    return {"due": st, "rc": rc}


def test_SD21_dry_run_writes_no_notice():
    """Mutant X19: Chapter 13 --dry-run (write_grades=False) on a damaged seal writes no notice,
    no grade line."""
    _mods()
    w, root, vault, dc = K.practice_root("sd21")
    K.seal_now(root)
    P(root)["rec"].unlink()
    stage(root, vault)
    q = P(root)
    blk = K.C13().load_sealed_grading(dataset_pointer=str(root / "daily3_candidate.json"),
                                      sealed_ledger=str(q["led"]), pool_grades=str(q["grades"]),
                                      sealed_arm=ARM, outcome_known_log=str(q["known"]),
                                      write_grades=False)[2]
    check((blk.get("due_grade") or {}).get("state") == DMG, "SD21", f"dry-run due {blk.get('due_grade')}")
    check(not q["notices"].exists() and not q["grades"].exists(), "SD21",
          f"dry run wrote: notices {q['notices'].exists()} grades {q['grades'].exists()}")
    return {"due": DMG}


def test_SD22_grader_repairs_lost_notice():
    """Mutant X06: the notice file is lost after the grade line was written (the crash window);
    the NEXT grade run (which adds no grade line) writes the notice again, by the grader."""
    _mods()
    w, root, vault, dc = K.practice_root("sd22")
    K.seal_now(root)
    P(root)["rec"].unlink()
    stage(root, vault)
    grade(root)
    n0 = len(K.read_grades(P(root)["grades"]))
    k1 = notices(root)[0]["notice_key"]
    P(root)["notices"].unlink()
    grade(root)
    ns = notices(root)
    check(len(K.read_grades(P(root)["grades"])) == n0, "SD22", "fixture: the second run added a grade line")
    check(len(ns) == 1 and ns[0]["written_by"] == "grader" and ns[0]["notice_key"] == k1, "SD22",
          f"the grader did not repair the lost notice: {[(n['written_by'], n['notice_key'][:8]) for n in ns]}")
    return {"notice": k1[:12]}


def test_SD23_two_due_targets_two_notices():
    """Mutant X04 (notice_key leaves out the target): one grade_sealed_ledger call with two due
    targets and a lost receipts file: two damaged keys, two notices, distinct keys."""
    pc, _sr = _mods()
    w, root, vault, dc = K.practice_root("sd23")
    K.seal_now(root)
    P(root)["rec"].unlink()
    stage(root, vault)
    q = P(root)
    from miner.dataset_authority import resolve_pointer
    fr = resolve_pointer(str(root / "daily3_candidate.json"))
    rows = pc.load_rows(fr.path)
    dirs = [os.path.dirname(fr.path)]
    other = K.dkey(1, "midday")
    out = pc.grade_sealed_ledger(q["led"], q["grades"], fr, rows, search_dirs=dirs,
                                 due_targets=[K.TARGET, other], arms=[ARM],
                                 publications=pc.Publications(dirs), outcome_known=pc.OutcomeKnown(q["known"]))
    dm = [g for g in out["new"] if g["state"] == DMG and g.get("ledger_line") is None]
    ns = notices(root)
    check(len(dm) == 2 and len(ns) == 2 and len({n["notice_key"] for n in ns}) == 2, "SD23",
          f"two damaged keys: {len(dm)} grades, {len(ns)} notices")
    return {"notices": len(ns)}


def test_SD24_k3_release_needs_primary_arm():
    """ATTACK F5 (A5) and owner answer 5: --release with no --primary-arm is refused (exit 2, the
    reason named) and moves nothing; with --primary-arm the same tree (another arm's unreceipted
    line beside the primary arm's good seal) releases."""
    pc, _sr = _mods()
    w, root, vault, dc = K.practice_root("sd24")
    K.seal_now(root)
    rec = K.make_record(K.pool_hit(), pc.utc_now_z(), arm="other_arm")
    with open(P(root)["led"], "a") as f:
        f.write(json.dumps(rec, sort_keys=True, separators=(",", ":")) + "\n")
    stage(root, vault)
    grade(root)
    before = K.tree_sha(w, False)
    rc, o, e = K.run_sr(K.base_args(root) + ["--release", "--delay-config", str(dc)])
    check(rc == 2 and "--primary-arm" in e and not released(root) and K.tree_sha(w, False) == before, "SD24",
          f"release with no --primary-arm: rc {rc} {e[-200:]}")
    rc, o, e = release(root, dc)
    check(rc == 0 and released(root), "SD24", f"release with --primary-arm: rc {rc} {e[-200:]}")
    return {"rc_no_arm": 2}


def test_SD25_cut_append_no_receipt():
    """ATTACK X10: an append cut short with no receipt (the ledger's only line has no final newline)
    is damage evidence for the due target: ERROR_SEAL_DAMAGED (LINE_UNREADABLE), never
    ERROR_MISSING, with a notice, released as not counted. (G50 in test_grading_link held this
    before the fix round; the newer-decision rule moved that case, so the B133 suite holds it.)"""
    pc, _sr = _mods()
    w, root, vault, dc = K.practice_root("sd25")
    q = P(root)
    q["led"].parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(K.make_record(K.pool_hit(), pc.utc_now_z(), arm=ARM), sort_keys=True,
                      separators=(",", ":"), ensure_ascii=True).encode("ascii")
    q["led"].write_bytes(line[: len(line) // 2])        # the append was cut; no receipt written
    stage(root, vault)
    return damaged_then_released("SD25", root, dc, ["LINE_UNREADABLE"])



# ======================================================================================================
# B133 fix round 2 (s452a; owner 2026-12-19 10:41 PM, LEAD_RULINGS_b133_r2.md items 1-15; ATTACK_s443a).
# T1-T6 are the attack's strict-xfail tests made plain (same steps); K03-K24 its kill tests (K03 and K12
# re-pointed, see their docstrings).
# ======================================================================================================
def _pool_miss(k=20):
    v = K.VAL[K.TARGET]
    return [(v + 100 + j) % 1000 for j in range(k)]


def _replace_line_same_key(root, pool):
    """Line 1 replaced by a valid record for the SAME (arm, key) with another pool and the old
    generated_at_utc; its receipt re-made for the new bytes with the old durable time (s443a)."""
    pc, _ = _mods()
    led, rp = P(root)["led"], P(root)["rec"]
    old_r = json.loads(rp.read_text().splitlines()[0])
    gen = json.loads(led.read_text().splitlines()[0])["generated_at_utc"]
    led.unlink()
    rp.unlink()
    pc.append_sealed(led, [K.make_record(pool, gen)])
    nr = json.loads(rp.read_text().splitlines()[0])
    nr["durable_utc"] = old_r["durable_utc"]
    rp.write_text(json.dumps(nr) + "\n")


@contextlib.contextmanager
def _clock(stamp):
    pc, _ = _mods()
    real = pc.utc_now_z
    pc.utc_now_z = lambda: stamp
    try:
        yield
    finally:
        pc.utc_now_z = real


def _released_nc(root):
    rl = [r for r in release_lines(root) if r.get("phase") == "released"]
    return bool(rl and rl[-1].get("seal_damaged_not_counted"))


def _sm(blk):
    sm = blk.get("summary_current") or {}
    return sm.get("graded"), sm.get("seal_damaged")


def _due(blk):
    return (blk.get("due_grade") or {}).get("state")


def test_SD26_pin_by_line_and_sha():
    """Item 5 (F7, s443a A1): the pin is by line number AND line_sha256.
    (T1) a final counted MISS made under a checked seal; the pinned line is replaced by a valid
        record of the SAME key (a hit pool) with a re-made receipt: the MISS stays the due grade,
        counted once; the new bytes are SUPERSEDED (never counted); one AFTER_FINAL notice;
        released counted.
    (a) the same replacement after the PENDING grade (hit pool pinned, replaced by a miss pool):
        seal damaged governs: due ERROR_SEAL_DAMAGED, not counted, released as not counted."""
    _mods()
    w, root, vault, dc = K.practice_root("sd26t1")
    pc, _ = _mods()
    pc.append_sealed(P(root)["led"], [K.make_record(_pool_miss(), pc.utc_now_z())])
    stage(root, vault)
    blk = grade(root)
    check(_due(blk) == "GRADED_MISS", "SETUP", f"T1 fixture {_due(blk)}")
    _replace_line_same_key(root, K.pool_hit())
    grade(root)
    blk = grade(root)
    check(_due(blk) == "GRADED_MISS" and _sm(blk)[0] == 1, "SD26",
          f"T1: due {_due(blk)} graded {_sm(blk)[0]} (the final MISS must stand, counted once)")
    sup = [g for g in grades_for_target(root) if g["state"] == "SUPERSEDED" and g.get("ledger_line") == 1]
    check(len(sup) == 1 and not sup[0]["first_for_key"], "SD26", f"T1: the new bytes are not superseded: {sup}")
    check([n["code"] for n in notices(root)] == ["SEAL_DAMAGED_AFTER_FINAL_GRADE"], "SD26",
          f"T1: notices {[n['code'] for n in notices(root)]}")
    rc, o, e = release(root, dc)
    check(rc == 0 and released(root) and not _released_nc(root), "SD26", f"T1: release rc {rc} {(o + e)[-200:]}")
    # (a)
    w, root, vault, dc = K.practice_root("sd26a")
    K.seal_now(root)
    grade(root, pointer="daily3_current.json")
    check([g["state"] for g in grades_for_target(root)] == ["PENDING"], "SETUP", "a: no PENDING pin")
    _replace_line_same_key(root, _pool_miss())
    stage(root, vault)
    blk = grade(root)
    check(_due(blk) == DMG and _sm(blk) == (0, 1), "SD26", f"a: due {_due(blk)} summary {_sm(blk)}")
    check("PINNED_LINE_LOST" in codes(grades_for_target(root, DMG)[-1]), "SD26",
          f"a: evidence {codes(grades_for_target(root, DMG)[-1])}")
    rc, o, e = release(root, dc)
    check(rc == 0 and _released_nc(root), "SD26", f"a: release rc {rc} {(o + e)[-200:]}")
    return {"t1": "GRADED_MISS", "a": DMG}


def test_SD27_hold_reads_releasing_line():
    """Item 7 (s443a A2, T2): released as not counted, the 'released' line lost (and, separately,
    torn) in a crash after the pointer moved, receipts restored: the 'releasing' line holds the
    key; the regrade is recorded only; K3 recovers the record (with the torn tail left in place;
    fix round 3, Beta R1 Q9); never counted."""
    _mods()
    res = {}
    for how in ("missing", "torn"):
        w, root, vault, dc = K.practice_root(f"sd27{how}")
        K.seal_now(root)
        rp = P(root)["rec"]
        saved = rp.read_bytes()
        rp.unlink()
        stage(root, vault)
        grade(root)
        rc, o, e = release(root, dc)
        check(rc == 0 and released(root), "SETUP", f"{how}: release rc {rc}")
        f = P(root)["release"]
        lines = f.read_bytes().splitlines(keepends=True)
        check(json.loads(lines[-1])["phase"] == "released", "SETUP", "last line not 'released'")
        f.write_bytes(b"".join(lines[:-1]) + (lines[-1][: len(lines[-1]) // 2] if how == "torn" else b""))
        rp.write_bytes(saved)
        blk = grade(root, pointer="daily3_current.json")
        check(_due(blk) == DMG and _sm(blk) == (0, 1), "SD27",
              f"{how}: before the recovery: due {_due(blk)} summary {_sm(blk)}")
        # Beta R1 Q9: the torn tail is left in place; K3's recovery closes it itself (_append_line)
        rc, o, e = release(root, dc)
        check(rc == 0 and _released_nc(root), "SD27", f"{how}: recovery rc {rc} {(o + e)[-200:]}")
        blk = grade(root, pointer="daily3_current.json")
        check(_due(blk) == DMG and _sm(blk) == (0, 1), "SD27", f"{how}: due {_due(blk)} summary {_sm(blk)}")
        check(not blk.get("release_record_error"), "SD27",
              f"{how}: the closed torn tail is read as an error: {blk.get('release_record_error')}")
        rec = [g for g in grades_for_target(root) if g["state"] == "GRADED_HIT"]
        check(rec and all(g.get("recorded_only") for g in rec), "SD27", f"{how}: regrade {rec}")
        res[how] = _due(blk)
    return res


def test_SD28_clock_back_release_now():
    """Item 8 (s443a A3, T3): the newer-decision rule orders by position in the grade file, so a
    clock set back between grade runs changes nothing: Chapter 13 and K3 read ERROR_SEAL_DAMAGED
    and K3 releases at once, not counted. Also with the damage line's graded_at_utc removed."""
    _mods()
    res = {}
    for how in ("clock_back", "no_stamp"):
        w, root, vault, dc = K.practice_root(f"sd28{how}")
        K.seal_now(root)
        stage(root, vault)
        with _clock("2099-01-01T00:00:10.000000Z"):
            grade(root, known=root / "no_such_known.jsonl")
        P(root)["rec"].unlink()
        with _clock("2099-01-01T00:00:05.000000Z"):
            grade(root)
        if how == "no_stamp":
            q = P(root)["grades"]
            out = []
            for x in q.read_text().splitlines():
                o = json.loads(x)
                if o.get("state") == DMG and o.get("ledger_line") is None:
                    o.pop("graded_at_utc", None)
                out.append(json.dumps(o, sort_keys=True))
            q.write_text("".join(x + "\n" for x in out))
        with _clock("2099-01-01T00:00:30.000000Z"):
            blk = grade(root)
        check(_due(blk) == DMG, "SD28", f"{how}: due {_due(blk)}")
        rc, o, e = release(root, dc)
        check(rc == 0 and _released_nc(root), "SD28", f"{how}: release rc {rc} {(o + e)[-200:]}")
        res[how] = rc
    return res


def test_SD29_unshown_hit_older_stamp():
    """Item 8 and owner answer 2 (s443a A3, T4): a counted line that cannot show the checked seal
    (no seal_durable_utc), damage graded with an OLDER stamp: seal damaged governs (it is later in
    the file); not counted, in Chapter 13 and in a summary of the grade file itself."""
    pc, _ = _mods()
    w, root, vault, dc = K.practice_root("sd29")
    K.seal_now(root)
    stage(root, vault)
    with _clock("2099-01-01T00:00:10.000000Z"):
        grade(root)
    q = P(root)["grades"]
    out = []
    for x in q.read_text().splitlines():
        o = json.loads(x)
        if o.get("state") == "GRADED_HIT":
            o.pop("seal_durable_utc", None)
        out.append(json.dumps(o, sort_keys=True))
    q.write_text("".join(x + "\n" for x in out))
    P(root)["rec"].unlink()
    with _clock("2099-01-01T00:00:05.000000Z"):
        blk = grade(root)
    check(_due(blk) == DMG and _sm(blk) == (0, 1), "SD29", f"due {_due(blk)} summary {_sm(blk)}")
    whole = pc.summarize(K.read_grades(q))
    check(whole["graded"] == 0 and whole["seal_damaged"] == 1, "SD29",
          f"summary of the grade file in file order: graded {whole['graded']} seal_damaged {whole['seal_damaged']}")
    rc, o, e = release(root, dc)
    check(rc == 0 and _released_nc(root), "SD29", f"release rc {rc}")
    return {"due": DMG}


def test_SD30_failed_notice_retried_when_not_due():
    """Item 9 (s443a A4, T5): a notice that could not be written is retried by every later run,
    for every ERROR_SEAL_DAMAGED line in the grade file, also when its key is no longer the due
    target; while it cannot be written the failure is reported by that run."""
    pc, _ = _mods()
    w, root, vault, dc = K.practice_root("sd30")
    K.seal_now(root)
    P(root)["rec"].unlink()
    stage(root, vault)
    n = P(root)["notices"]
    n.mkdir()
    blk = grade(root)
    check(len(blk.get("owner_notice_failures") or []) == 1, "SETUP", "no failure on the first run")
    from miner.dataset_authority import resolve_pointer
    fr = resolve_pointer(str(root / "daily3_candidate.json"))
    rows = pc.load_rows(fr.path)
    q = P(root)
    dirs = [os.path.dirname(fr.path)]

    def other_due():
        return pc.grade_sealed_ledger(q["led"], q["grades"], fr, rows, search_dirs=dirs,
                                      due_targets=[(rows[-2]["date"], rows[-2]["session"])], arms=[ARM],
                                      publications=pc.Publications(dirs), outcome_known=pc.OutcomeKnown(q["known"]))
    out = other_due()                                   # still a directory: the failure is reported
    tgt = {"date": K.TARGET[0], "session": K.TARGET[1]}
    fl = [x for x in out["owner_notice_failures"] if x["target"] == tgt]
    # (the other due key is graded seal damaged too, by the file-level evidence: READY_s423a limit)
    check(len(fl) == 1, "SD30", f"not due, path still bad: failures for the target {fl}")
    n.rmdir()
    out = other_due()
    mine = [x for x in notices(root) if x["target"] == tgt]
    check(len(mine) == 1 and not out["owner_notice_failures"], "SD30",
          f"not due, path good: notices {len(mine)} failures {out['owner_notice_failures']}")
    n_all = len(notices(root))
    out = other_due()
    check(len(notices(root)) == n_all, "SD30", f"a third run added a notice: {len(notices(root))} vs {n_all}")
    return {"notices": 1}


def test_SD31_release_record_bad_value():
    """Item 11 (s443a A7, T6): a 'released' (or 'releasing') line whose seal_damaged_not_counted is
    not a list is handled like an unreadable release record: no TypeError, the error is reported;
    a key with no seal damage is graded as usual. Only a healthy key is run here (Beta R1 Q9): the
    damaged-key side of an unreadable record (no line grade that run, item 3) is SD32's, and a null
    or bad member is SD42's."""
    _mods()
    res = {}
    for phase, val in (("released", 5), ("releasing", "x")):
        w, root, vault, dc = K.practice_root(f"sd31{phase}")
        K.seal_now(root)
        stage(root, vault)
        f = P(root)["release"]
        f.parent.mkdir(parents=True, exist_ok=True)
        with open(f, "a") as fh:
            fh.write(json.dumps({"schema": "tfm.e2e.release_record.v1", "phase": phase,
                                 "seal_damaged_not_counted": val}) + "\n")
        try:
            blk = grade(root)
        except TypeError as e:
            check(False, "SD31", f"{phase}: TypeError {e}")
        check(_due(blk) == "GRADED_HIT" and blk.get("release_record_error"), "SD31",
              f"{phase}: due {_due(blk)} error {blk.get('release_record_error')}")
        res[phase] = _due(blk)
    return res


def test_SD32_unreadable_record_decides_nothing():
    """Item 3 (s443a A5): receipts lost, graded seal damaged; receipts restored BEFORE any release;
    the release record is unreadable for one grade run (a directory; mode 000): that run writes no
    line grade for the key (nothing final), reports release_record_error and the held key; the
    next run that reads the record decides: counted (owner item 3: restored before any release
    is counted, SD16 c), and K3 releases it counted."""
    _mods()
    res = {}
    for how in ("directory", "mode000"):
        w, root, vault, dc = K.practice_root(f"sd32{how}")
        K.seal_now(root)
        rp = P(root)["rec"]
        saved = rp.read_bytes()
        rp.unlink()
        stage(root, vault)
        grade(root)
        f = P(root)["release"]
        f.parent.mkdir(parents=True, exist_ok=True)
        if how == "directory":
            f.mkdir()
        else:
            f.write_text("")
            os.chmod(f, 0)
        rp.write_bytes(saved)
        n0 = len(K.read_grades(P(root)["grades"]))
        try:
            blk = grade(root)
        finally:
            if how == "directory":
                f.rmdir()
            else:
                os.chmod(f, 0o644)
        check(blk.get("release_record_error") and blk.get("release_record_held") == [[ARM, *K.TARGET]], "SD32",
              f"{how}: error {blk.get('release_record_error')} held {blk.get('release_record_held')}")
        lines = [g for g in K.read_grades(P(root)["grades"])[n0:] if g.get("ledger_line") is not None]
        check(not lines, "SD32", f"{how}: line grades written in the unreadable run: {[g['state'] for g in lines]}")
        check(_due(blk) == DMG, "SD32", f"{how}: due in the unreadable run {_due(blk)}")
        blk = grade(root)
        check(_due(blk) == "GRADED_HIT" and _sm(blk) == (1, 0) and not blk.get("release_record_error"), "SD32",
              f"{how}: next readable run: due {_due(blk)} summary {_sm(blk)}")
        rc, o, e = release(root, dc)
        check(rc == 0 and released(root) and not _released_nc(root), "SD32", f"{how}: release rc {rc}")
        res[how] = _due(blk)
    return res


def test_SD33_summary_follows_due_grade_across_versions():
    """Item 6 (X16): receipts lost, V2 (candidate) graded ERROR_SEAL_DAMAGED, receipts restored
    before any release, V3 (same rows, other bytes) graded GRADED_HIT, then V2 read again: Chapter
    13's due grade on V2 is ERROR_SEAL_DAMAGED and summary_current gives the same one answer (graded
    0, seal_damaged 1); on V3 the due grade is GRADED_HIT and the summary counts it (graded 1).
    Mutant X16 (the due grade reads every grading version) fails here."""
    _mods()
    w, root, vault, dc = K.practice_root("sd33")
    K.seal_now(root)
    rp = P(root)["rec"]
    saved = rp.read_bytes()
    rp.unlink()
    stage(root, vault)
    blk = grade(root)
    check(_due(blk) == DMG, "SETUP", f"V2 {_due(blk)}")
    rp.write_bytes(saved)
    v3 = _make_other_version(root)
    blk3 = grade(root, pointer=v3)
    check(_due(blk3) == "GRADED_HIT" and _sm(blk3) == (1, 0), "SD33", f"V3: due {_due(blk3)} summary {_sm(blk3)}")
    blk2 = grade(root)
    check(_due(blk2) == DMG, "SD33", f"V2 re-read: due {_due(blk2)}")
    check(_sm(blk2) == (0, 1), "SD33", f"V2 re-read: summary {_sm(blk2)} (due {_due(blk2)}): two answers for one key")
    by = (blk2.get("summary_by_arm") or {}).get(ARM) or {}
    check((by.get("graded"), by.get("seal_damaged")) == (0, 1), "SD33", f"V2 re-read: summary_by_arm {by}")
    rc, o, e = release(root, dc)          # K3 releases V2 (the candidate) with Chapter 13's answer
    check(rc == 0 and _released_nc(root), "SD33", f"K3 on V2: rc {rc}, not counted {_released_nc(root)}")
    return {"v2": _due(blk2), "v3": _due(blk3)}


def _make_other_version(root):
    """A second grading version of the candidate: the same rows (same due target), other bytes
    (indented JSON), so another sha256 and version id (the s437a/s443a probe's other_version)."""
    ptr = json.loads((root / "daily3_candidate.json").read_text())
    rows = json.loads((root / ptr["filename"]).read_bytes())
    body = json.dumps(rows, indent=1).encode()
    sha = K.sha256_bytes(body)
    vid = ptr["version_id"].rsplit("-", 1)[0] + "-" + sha[:12]
    (root / f"{vid}.json").write_bytes(body)
    ptr.update(version_id=vid, filename=f"{vid}.json", sha256=sha, size_bytes=len(body))
    (root / "daily3_other.json").write_text(json.dumps(ptr, indent=2))
    return "daily3_other.json"


def test_SD34_whitespace_arm_refused():
    """Item 12 (s443a A8; K21): --primary-arm '' and '   ' are refused like no arm (exit 2, tree
    unchanged); an arm name no grade carries stays not ready (exit 3, a stated limit)."""
    _mods()
    w, root, vault, dc = K.practice_root("sd34")
    K.seal_now(root)
    stage(root, vault)
    grade(root)
    before = K.tree_sha(root, False)
    for arm in ("", "   ", "\t"):
        rc, o, e = K.run_sr(K.base_args(root) + ["--release", "--delay-config", str(dc), "--primary-arm", arm])
        check(rc == 2 and K.tree_sha(root, False) == before and not released(root), "SD34",
              f"arm {arm!r}: rc {rc} {(o + e)[-200:]}")
    rc, o, e = K.run_sr(K.base_args(root) + ["--release", "--delay-config", str(dc), "--primary-arm", "nosuch_arm"])
    check(rc == 3 and not released(root), "SD34", f"unknown arm: rc {rc}")
    rc, o, e = release(root, dc)
    check(rc == 0 and released(root), "SD34", f"with the arm: rc {rc}")
    return {"refused": 3}


def test_SD35_damaged_again_after_restore():
    """Item 8 (found while building round 2) with Beta R1 Q5's correction (E2, owner 2026-12-20
    8:19 AM): the receipted line graded with the outcome-known log absent (first-slot
    ERROR_SEAL_UNPROVEN), receipts lost (a target-level ERROR_SEAL_DAMAGED governs), restored (a
    first-slot ERROR_SEAL_UNPROVEN after the damage governs: due ERROR_SEAL_UNPROVEN), lost again: the
    governing side changed, so a FRESH target-level ERROR_SEAL_DAMAGED line is written after the
    restored line (two damage lines, the newer one after it) and governs; a further run writes no
    line and no second notice; K3 releases at once, not counted. Positions are file positions."""
    _mods()
    w, root, vault, dc = K.practice_root("sd35")
    K.seal_now(root)
    rp = P(root)["rec"]
    saved = rp.read_bytes()
    stage(root, vault)
    vid = _cand_vid(root)
    nk = root / "no_such_known.jsonl"
    blk = grade(root, known=nk)
    first = [g for _i, g in _target_lines(root, vid)]
    check(_due(blk) == "ERROR_SEAL_UNPROVEN" and [(g["state"], g.get("first_for_key")) for g in first]
          == [("ERROR_SEAL_UNPROVEN", True)], "SETUP", f"first grade {_due(blk)}")
    rp.unlink()
    blk = grade(root, known=nk)
    check(_due(blk) == DMG, "SETUP", f"first damage {_due(blk)}")
    rp.write_bytes(saved)
    blk = grade(root, known=nk)
    tl = _target_lines(root, vid)
    d1 = [i for i, g in tl if g.get("ledger_line") is None and g["state"] == DMG]
    r1 = [i for i, g in tl if g.get("ledger_line") is not None and g.get("first_for_key") is True
          and g["state"] == "ERROR_SEAL_UNPROVEN"]
    check(_due(blk) == "ERROR_SEAL_UNPROVEN" and len(d1) == 1 and r1 and r1[-1] > d1[0], "SD35",
          f"restored: due {_due(blk)} damage at {d1}, first-slot unproven at {r1}")
    rp.unlink()
    blk = grade(root)
    tl = _target_lines(root, vid)
    d2 = [i for i, g in tl if g.get("ledger_line") is None and g["state"] == DMG]
    check(len(d2) == 2 and d2[-1] > r1[-1], "SD35",
          f"damaged again: target damage lines at {d2} (restored first-slot line at {r1[-1]}): no fresh decision")
    check(_due(blk) == DMG and _sm(blk) == (0, 1), "SD35", f"damaged again: due {_due(blk)} summary {_sm(blk)}")
    n, nn = len(K.read_grades(P(root)["grades"])), len(notices(root))
    blk = grade(root)
    check(len(K.read_grades(P(root)["grades"])) == n and len(notices(root)) == nn == 1 and _due(blk) == DMG,
          "SD35", f"retry: lines {n}->{len(K.read_grades(P(root)['grades']))} notices {nn}->{len(notices(root))}")
    rc, o, e = release(root, dc)
    check(rc == 0 and _released_nc(root), "SD35", f"release rc {rc} {(o + e)[-200:]}")
    return {"restored": "ERROR_SEAL_UNPROVEN", "damage_lines": d2}


def test_SD36_released_key_not_counted_when_not_due():
    """Mutant Y13 (counted_view keeps recorded_only lines), found surviving in round 2: item 6's rule
    covers the due key only, so this holds the other keys. Released as not counted, receipts restored,
    the regrade is recorded only; then the NEXT draw is staged and graded (the released key is no
    longer due): the summary still counts it as seal damaged, not as a hit, and the miss streak
    counts nothing."""
    _mods()
    w, root, vault, dc = K.practice_root("sd36")
    K.seal_now(root)
    rp = P(root)["rec"]
    saved = rp.read_bytes()
    rp.unlink()
    stage(root, vault)
    grade(root)
    rc, o, e = release(root, dc)
    check(rc == 0 and _released_nc(root), "SETUP", f"release rc {rc}")
    rp.write_bytes(saved)
    grade(root, pointer="daily3_current.json")
    stage(root, vault)                                   # the next draw: TARGET is no longer due
    blk = grade(root)
    check((blk.get("due_target") or {}) != {"date": K.TARGET[0], "session": K.TARGET[1]}, "SETUP",
          f"due target {blk.get('due_target')}")
    sm = blk.get("summary_current") or {}
    check(sm.get("graded") == 0 and sm.get("hits") == 0 and sm.get("seal_damaged", 0) >= 1, "SD36",
          f"not due: summary graded {sm.get('graded')} hits {sm.get('hits')} seal_damaged {sm.get('seal_damaged')}")
    check(blk["miss_streak"]["counted"] == 0, "SD36", f"miss streak {blk['miss_streak']}")
    return {"graded": 0}


# ---- B133 fix round 3 (s460a; owner 2026-12-20 8:19 AM; Beta R1 Q2, Q3, Q5, Q7, Q10) ----------------
def _target_lines(root, version_id=None):
    """(position in the grade file, grade) of every grade of TARGET (optionally one grading version)."""
    out = []
    for i, g in enumerate(K.read_grades(P(root)["grades"])):
        t = g.get("target") or {}
        if (t.get("date"), t.get("session")) == K.TARGET and \
                (version_id is None or g.get("grading_version_id") == version_id):
            out.append((i, g))
    return out


def _cand_vid(root, pointer="daily3_candidate.json"):
    return json.loads((root / pointer).read_text())["version_id"]


def _released_line(root, phase="released"):
    rl = [r for r in release_lines(root) if r.get("phase") == phase]
    return rl[-1] if rl else {}


def test_SD37_released_key_not_counted_across_versions():
    """Beta R1 Q2, sequence 1 (SD33 extended by one draw): V2 graded seal damaged, receipts restored,
    V3 (another grading version, same rows) graded GRADED_HIT, V2 re-read, K3 releases V2 as not
    counted. The V3 hit was written BEFORE the release (it is not recorded_only on disk). Then the
    next draw is staged and graded: summary_current, summary_by_arm, summary_arm_draw_pairs and the
    miss streak count no hit for the released key; re-reading V3 reports no counted due grade. The
    V3 line on disk is unchanged (evidence)."""
    _mods()
    w, root, vault, dc = K.practice_root("sd37")
    K.seal_now(root)
    rp = P(root)["rec"]
    saved = rp.read_bytes()
    rp.unlink()
    stage(root, vault)
    blk = grade(root)
    check(_due(blk) == DMG, "SETUP", f"V2 {_due(blk)}")
    rp.write_bytes(saved)
    v3 = _make_other_version(root)
    blk3 = grade(root, pointer=v3)
    check(_due(blk3) == "GRADED_HIT", "SETUP", f"V3 {_due(blk3)}")
    grade(root)
    rc, o, e = release(root, dc)
    check(rc == 0 and _released_nc(root), "SETUP", f"K3 on V2: rc {rc}")
    stage(root, vault)                                   # the next draw: TARGET is no longer due
    blk = grade(root)
    check((blk.get("due_target") or {}) != {"date": K.TARGET[0], "session": K.TARGET[1]}, "SETUP",
          f"due target {blk.get('due_target')}")
    for name in ("summary_current", "summary_arm_draw_pairs"):
        sm = blk.get(name) or {}
        check(sm.get("hits") == 0 and sm.get("graded") == 0, "SD37",
              f"next draw: {name} graded {sm.get('graded')} hits {sm.get('hits')} damaged {sm.get('seal_damaged')}")
    by = (blk.get("summary_by_arm") or {}).get(ARM) or {}
    check(by.get("hits") == 0 and by.get("graded") == 0, "SD37", f"next draw: summary_by_arm {by}")
    ms = blk.get("miss_streak") or {}
    check(ms.get("counted") == 0 and ms.get("hits") == 0, "SD37", f"next draw: miss streak {ms}")
    blk3 = grade(root, pointer=v3)
    check(not blk3.get("counted_due") and _sm(blk3)[0] == 0, "SD37",
          f"V3 re-read after the release: due {_due(blk3)} counted_due {blk3.get('counted_due')} summary {_sm(blk3)}")
    v3vid = _cand_vid(root, v3)
    hits = [g for _i, g in _target_lines(root, v3vid) if g["state"] == "GRADED_HIT"]
    check(len(hits) == 1 and not hits[0].get("recorded_only"), "SD37",
          f"the V3 grade line on disk changed: {[(g['state'], g.get('recorded_only')) for g in hits]}")
    return {"graded": 0, "v3_due": _due(blk3)}


def test_SD38_released_missing_not_counted_later():
    """Beta R1 Q2, sequence 2: ledger and receipts both gone before any grade: ERROR_MISSING, K3
    releases it (not counted) and records the key in the release record's not_counted field with
    its governing state; the same synthetic seal files are put back and the released pointer is
    graded: the line grade is recorded only (evidence), nothing is counted, also on the next draw."""
    _mods()
    w, root, vault, dc = K.practice_root("sd38")
    K.seal_now(root)
    q = P(root)
    led_b, rec_b = q["led"].read_bytes(), q["rec"].read_bytes()
    q["led"].unlink()
    q["rec"].unlink()
    stage(root, vault)
    blk = grade(root)
    check(_due(blk) == "ERROR_MISSING", "SETUP", f"due {_due(blk)}")
    rc, o, e = release(root, dc)
    check(rc == 0 and released(root), "SETUP", f"release rc {rc}")
    q["led"].write_bytes(led_b)
    q["rec"].write_bytes(rec_b)
    blk = grade(root, pointer="daily3_current.json")
    hits = [g for _i, g in _target_lines(root) if g["state"] == "GRADED_HIT"]
    check(hits and all(g.get("recorded_only") for g in hits), "SD38",
          f"regrade after restore: {[(g['state'], g.get('recorded_only')) for g in hits]}")
    check(_sm(blk)[0] == 0 and not blk.get("counted_due"), "SD38",
          f"released pointer re-read: summary {_sm(blk)} counted_due {blk.get('counted_due')} due {_due(blk)}")
    stage(root, vault)
    blk = grade(root)
    sm = blk.get("summary_current") or {}
    check(sm.get("graded") == 0 and sm.get("hits") == 0 and blk["miss_streak"]["counted"] == 0, "SD38",
          f"next draw: summary {sm.get('graded')}/{sm.get('hits')} streak {blk['miss_streak']}")
    nc = (release_lines(root)[1] if len(release_lines(root)) > 1 else {}).get("not_counted") or []
    check([(x.get("arm_id"), x.get("date"), x.get("session"), x.get("state")) for x in nc]
          == [(ARM, *K.TARGET, "ERROR_MISSING")], "SD38", f"release line not_counted {nc}")
    return {"due_before": "ERROR_MISSING", "graded": 0}


def test_SD39_no_grade_on_this_version_is_unsettled():
    """Beta R1 Q3: seal, stage, grade ONLY another grading version of the candidate (GRADED_HIT on
    it), then grade the candidate: its line is final already, so no line is graded on the candidate
    version. Chapter 13 must not report the other version's hit as this version's counted due grade:
    due_unsettled set, counted_due and counted_due_new false (the grade found across versions is
    still shown, main's back-fill re-read, test_grading_link G41); K3 waits (exit 3) as before (the
    B179 mechanism). The summaries are the history across versions (not checked here)."""
    _mods()
    w, root, vault, dc = K.practice_root("sd39")
    K.seal_now(root)
    stage(root, vault)
    v2 = _make_other_version(root)
    blk2 = grade(root, pointer=v2)
    check(_due(blk2) == "GRADED_HIT", "SETUP", f"other version {_due(blk2)}")
    n0 = len(K.read_grades(P(root)["grades"]))
    blk = grade(root)
    check(len(K.read_grades(P(root)["grades"])) == n0, "SETUP", "the candidate run wrote a line")
    check(blk.get("due_unsettled") and not blk.get("counted_due")
          and not blk.get("counted_due_new"), "SD39",
          f"due {_due(blk)} unsettled {blk.get('due_unsettled')} counted_due {blk.get('counted_due')}")
    rc, o, e = release(root, dc)
    check(rc == 3 and not released(root), "SD39", f"K3 rc {rc}")
    return {"due_shown": _due(blk), "counted_due": False, "k3": rc}


def test_SD40_fresh_decision_when_governing_side_changes():
    """Beta R1 Q5 (and E2): a repeat with the same state and reason is written again when the side
    that governs its key changed since it was last written; an unchanged retry adds nothing.
    (a) Beta's sequence: PENDING pinned on V1, V2 staged, ledger removed (seal damaged), ledger
    restored and graded with the outcome-known log absent (a first-slot ERROR_SEAL_UNPROVEN governs),
    ledger removed again: the next grade writes a fresh ERROR_SEAL_DAMAGED after it (due seal damaged,
    graded 0, damaged 1), the run after adds nothing and no second notice; K3 releases, not counted.
    (b) the converse: a first-slot ERROR_SEAL_UNPROVEN, ledger lost (seal damaged), ledger restored
    with the same retry reason: a fresh ERROR_SEAL_UNPROVEN is written after the damage and governs
    (restored before any release: K3 waits, exit 3), the run after adds nothing; with the log found
    the hit governs and K3 releases it counted."""
    _mods()
    nk = lambda root: root / "no_such_known.jsonl"          # noqa: E731
    # (a)
    w, root, vault, dc = K.practice_root("sd40a")
    K.seal_now(root)
    led = P(root)["led"]
    led_b = led.read_bytes()
    grade(root, pointer="daily3_current.json")              # PENDING on V1 (the target is not in it)
    check([g["state"] for _i, g in _target_lines(root)] == ["PENDING"], "SETUP",
          f"V1: {[g['state'] for _i, g in _target_lines(root)]}")
    stage(root, vault)
    vid = _cand_vid(root)
    led.unlink()
    blk = grade(root)
    check(_due(blk) == DMG, "SETUP", f"first loss: {_due(blk)}")
    led.write_bytes(led_b)
    blk = grade(root, known=nk(root))
    check(_due(blk) == "ERROR_SEAL_UNPROVEN", "SETUP", f"restored: {_due(blk)}")
    pos_u = max(i for i, g in _target_lines(root, vid) if g.get("ledger_line") is not None)
    led.unlink()
    blk = grade(root)
    dmg = [i for i, g in _target_lines(root, vid) if g.get("ledger_line") is None and g["state"] == DMG]
    check(len(dmg) == 2 and dmg[-1] > pos_u, "SD40",
          f"(a) lost again: target damage lines at {dmg}, restored line at {pos_u}")
    check(_due(blk) == DMG and _sm(blk) == (0, 1), "SD40", f"(a) lost again: due {_due(blk)} summary {_sm(blk)}")
    n1, nn = len(K.read_grades(P(root)["grades"])), len(notices(root))
    blk = grade(root)
    check(len(K.read_grades(P(root)["grades"])) == n1 and len(notices(root)) == nn == 1 and _due(blk) == DMG,
          "SD40", f"(a) retry: lines {n1}->{len(K.read_grades(P(root)['grades']))} notices {nn}->{len(notices(root))}")
    rc, o, e = release(root, dc)
    check(rc == 0 and _released_nc(root), "SD40", f"(a) K3 rc {rc} {(o + e)[-200:]}")
    # (b)
    w, root, vault, dc = K.practice_root("sd40b")
    K.seal_now(root)
    led = P(root)["led"]
    led_b = led.read_bytes()
    stage(root, vault)
    vid = _cand_vid(root)
    blk = grade(root, known=nk(root))
    check(_due(blk) == "ERROR_SEAL_UNPROVEN", "SETUP", f"(b) first: {_due(blk)}")
    led.unlink()
    blk = grade(root, known=nk(root))
    check(_due(blk) == DMG, "SETUP", f"(b) loss: {_due(blk)}")
    pos_d = max(i for i, g in _target_lines(root, vid) if g.get("ledger_line") is None)
    led.write_bytes(led_b)
    blk = grade(root, known=nk(root))
    un = [i for i, g in _target_lines(root, vid) if g.get("ledger_line") is not None
          and g["state"] == "ERROR_SEAL_UNPROVEN" and g.get("first_for_key") is True]
    check(un and un[-1] > pos_d and _due(blk) == "ERROR_SEAL_UNPROVEN", "SD40",
          f"(b) restored: unproven lines at {un}, damage at {pos_d}, due {_due(blk)}")
    n1 = len(K.read_grades(P(root)["grades"]))
    grade(root, known=nk(root))
    check(len(K.read_grades(P(root)["grades"])) == n1, "SD40", "(b) unchanged retry added a line")
    rc, o, e = release(root, dc)
    check(rc == 3 and not released(root), "SD40", f"(b) K3 on the restored unproven grade: rc {rc}")
    blk = grade(root)
    check(_due(blk) == "GRADED_HIT" and _sm(blk) == (1, 0), "SD40", f"(b) log found: {_due(blk)} {_sm(blk)}")
    rc, o, e = release(root, dc)
    check(rc == 0 and released(root) and not _released_nc(root), "SD40", f"(b) K3 rc {rc}")
    return {"a": DMG, "b": "GRADED_HIT"}


def _release_with_hook(root, dc, hook_after_checks=None):
    """K3 --release in process; hook_after_checks runs right after _release_checks returns (K3 has
    read the grade file and decided, and has not yet written its 'releasing' line)."""
    _pc, sr = _mods()
    real = sr._release_checks

    def hooked(*a, **kw):
        r = real(*a, **kw)
        if hook_after_checks:
            hook_after_checks()
        return r
    sr._release_checks = hooked
    try:
        return release(root, dc)
    finally:
        sr._release_checks = real


def test_SD41_grade_and_release_serialised():
    """Beta R1 Q10: Chapter 13 (in a thread) and K3 overlap on one candidate whose damage grade is on
    disk and whose receipts are back. (hold first) the grade starts right after K3's checks returned,
    before K3's 'releasing' line: it must wait for the grade-file lock and then see the hold, so its
    hit is recorded only on disk and a fresh grade of the released pointer counts nothing. (grade
    first) the grader holds its lock while K3 starts: K3 waits, then sees the hit and releases it
    counted. A deterministic ordering test; it measures no overlap frequency."""
    import threading
    pc, _sr = _mods()
    errs = []
    try:
        _sd41_hold_first(threading)
    except AssertionError as e:
        if "[SETUP]" in str(e):
            raise
        errs.append(str(e))
    try:
        _sd41_grade_first(threading, pc)
    except AssertionError as e:
        if "[SETUP]" in str(e):
            raise
        errs.append(str(e))
    try:
        _sd41_lock_free_at_replace(pc)
    except AssertionError as e:
        if "[SETUP]" in str(e):
            raise
        errs.append(str(e))
    check(not errs, "SD41", " | ".join(e.replace("[SD41] ", "") for e in errs))
    return {"hold_first": "recorded_only", "grade_first": "counted", "lock_at_replace": "free"}


def _sd41_lock_free_at_replace(pc):
    """Fix round 5 (Beta R2 Q4 and Q10, N12): at entry to the pointer replacement the grade-file lock is
    free (K3 dropped it after the durable 'releasing' line): a separate open takes it nonblocking."""
    _pc, sr = _mods()
    w, root, vault, dc, saved = _damaged_then_graded("sd41c")
    P(root)["rec"].write_bytes(saved)
    real = sr._replace_file
    probe = []

    def probing(path, *a, **kw):
        if Path(path).name == "daily3_current.json":
            fd = os.open(str(pc.lock_path(P(root)["grades"])), os.O_RDWR | os.O_CREAT, 0o644)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                probe.append(True)
                fcntl.flock(fd, fcntl.LOCK_UN)
            except BlockingIOError:
                probe.append(False)
            finally:
                os.close(fd)
        return real(path, *a, **kw)
    sr._replace_file = probing
    try:
        rc, o, e = release(root, dc)
    finally:
        sr._replace_file = real
    check(rc == 0 and released(root) and len(probe) == 1, "SETUP", f"(lock at replace) K3 rc {rc} probes {probe}")
    check(probe == [True], "SD41", "(lock at replace) the grade-file lock is still held when the pointer moves")


def _sd41_hold_first(threading):
    w, root, vault, dc, saved = _damaged_then_graded("sd41a")
    P(root)["rec"].write_bytes(saved)
    th = {}

    def start_grade():
        th["t"] = threading.Thread(target=lambda: th.setdefault("blk", grade(root)))
        th["t"].start()
        th["t"].join(timeout=1.5)          # NEW: still blocked on the grade-file lock
    rc, o, e = _release_with_hook(root, dc, start_grade)
    th["t"].join(timeout=60)
    check(rc == 0 and _released_nc(root), "SETUP", f"(hold first) K3 rc {rc} {(o + e)[-200:]}")
    hits = [g for _i, g in _target_lines(root) if g["state"] == "GRADED_HIT"]
    check(hits and all(g.get("recorded_only") for g in hits), "SD41",
          f"(hold first) the overlapping grade's hit on disk: {[(g['state'], g.get('recorded_only')) for g in hits]}")
    blk = grade(root, pointer="daily3_current.json")
    check(_sm(blk)[0] == 0 and not blk.get("counted_due"), "SD41",
          f"(hold first) released pointer: summary {_sm(blk)} counted_due {blk.get('counted_due')}")


def _sd41_grade_first(threading, pc):
    w, root, vault, dc, saved = _damaged_then_graded("sd41b")
    P(root)["rec"].write_bytes(saved)
    real_read = pc._read_seal_files
    started = threading.Event()

    def slow_read(*a, **kw):
        started.set()
        time.sleep(1.5)
        return real_read(*a, **kw)
    pc._read_seal_files = slow_read
    t = threading.Thread(target=lambda: grade(root))
    t.start()
    try:
        started.wait(30)
        rc, o, e = release(root, dc)
    finally:
        t.join(timeout=60)
        pc._read_seal_files = real_read
    check(rc == 0 and released(root), "SETUP", f"(grade first) K3 rc {rc} {(o + e)[-200:]}")
    check(not _released_nc(root), "SD41", "(grade first) K3 released the key as not counted although the "
          "overlapping grade wrote a hit first")
    blk = grade(root, pointer="daily3_current.json")
    check(_due(blk) == "GRADED_HIT" and _sm(blk) == (1, 0), "SD41",
          f"(grade first) released pointer: due {_due(blk)} summary {_sm(blk)}")


def test_SD42_release_record_null_is_not_missing():
    """Beta R1 Q7: released as not counted; the 'released' line then lost, so only the 'releasing'
    line holds the key; receipts restored. (null) every hold field on that line set to null; (bad
    member) a member that is not a dict added beside the good one; (undecodable) the line replaced by
    bytes that are not JSON. A present null, a bad member and an undecodable closed line are errors
    (release_record_error), never 'nothing held': the key is not counted (no line grade, or a recorded
    only one, graded 0). The open tail stays skipped without an error (SD27 torn)."""
    _mods()
    res = {}
    for how in ("null", "bad_member", "undecodable"):
        w, root, vault, dc, saved = _damaged_then_graded(f"sd42{how}")
        rc, o, e = release(root, dc)
        check(rc == 0 and _released_nc(root), "SETUP", f"{how}: release rc {rc}")
        f = P(root)["release"]
        rel = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
        rel = [r for r in rel if r.get("phase") == "releasing"]
        r = rel[-1]
        if how == "null":
            for fld in ("seal_damaged_not_counted", "not_counted"):
                if fld in r:
                    r[fld] = None
            body = json.dumps(r) + "\n"
        elif how == "bad_member":
            for fld in ("seal_damaged_not_counted", "not_counted"):
                if fld in r:
                    r[fld] = [5]
            body = json.dumps(r) + "\n"
        else:
            body = "{not json at all\n"
        f.write_text(body)
        P(root)["rec"].write_bytes(saved)
        blk = grade(root, pointer="daily3_current.json")
        counted = [g for _i, g in _target_lines(root) if g["state"] in ("GRADED_HIT", "GRADED_MISS")
                   and not g.get("recorded_only")]
        check(blk.get("release_record_error") and _sm(blk)[0] == 0 and not counted, "SD42",
              f"{how}: error {blk.get('release_record_error')} summary {_sm(blk)} counted lines {len(counted)}")
        res[how] = blk.get("release_record_error")[:60]
    return res


# ---- B133 fix round 4 (s479a; owner 2026-12-20 1:05 PM, item 1; attack s474a F2, F3, F5) -------------
def _seal_next2(root):
    """A record for NEXT2 sealed now (a hit), history = the released rows (s474a A09's helper)."""
    pc, _sr = _mods()
    ptr = json.loads((root / "daily3_current.json").read_text())
    rows = json.loads((root / ptr["filename"]).read_bytes())
    v = K.VAL[K.NEXT2]
    pool = [v] + [(v + 1 + j) % 1000 for j in range(19)]
    rec = pc.build_pool_record(arm_id=ARM, settings={"selftest": "s479a"}, dataset_sha256=ptr["sha256"],
                               history_rows=rows, target_date=K.NEXT2[0], target_session=K.NEXT2[1],
                               pool=pool, k_requested=20, generated_at_utc=pc.utc_now_z())
    pc.append_sealed(P(root)["led"], [rec])


def _next2_damaged_then_restored(root, vault, after_damage=None):
    """NEXT2 sealed, its receipt (line 2) lost, staged, graded (seal damaged); after_damage(); the
    receipt restored before any release; graded again. Returns that last Chapter 13 block."""
    _seal_next2(root)
    rp = P(root)["rec"]
    saved = rp.read_bytes()
    rp.write_bytes(b"\n".join([saved.split(b"\n")[0], b""]))
    stage(root, vault)
    blk = grade(root)
    check(_due(blk) == DMG, "SETUP", f"NEXT2 {_due(blk)} err {blk.get('release_record_error')}")
    if after_damage:
        after_damage()
    rp.write_bytes(saved)
    return grade(root)


def test_SD43_bad_old_release_line_holds_only_keys_it_could_name():
    """Fix round 4 F2 (owner 2026-12-20 1:05 PM item 1: "one bad old line needs a hand repair before
    restored keys count again"): an undecodable closed release-record line is still an error on every
    run, but it holds only the damaged keys it could name or confirm (a grade line stamped no later
    than the line can have been written). A LATER draw (NEXT2), seal damaged and restored before its
    release, is counted: (a) the bad line is followed by a readable line (its stamp bounds the bad
    line; the file's mtime is then pushed past NEXT2's grades, so only the stamp can free it);
    (b) the bad line is the record's last line (the file's mtime bounds it). The other side (a key
    the bad line could name stays held) is SD42's undecodable case."""
    _mods()
    res = {}
    for how in ("stamp", "mtime"):
        w, root, vault, dc = K.practice_root(f"sd43{how}")
        K.seal_now(root)
        stage(root, vault)
        grade(root)
        rc, o, e = release(root, dc)
        check(rc == 0 and released(root), "SETUP", f"{how}: first release rc {rc}")
        f = P(root)["release"]
        lines = f.read_bytes().split(b"\n")
        if how == "stamp":
            lines[0] = b"{damaged line" + b"x" * 10          # the old 'releasing' line; 'released' readable
            f.write_bytes(b"\n".join(lines))
            bump = lambda: os.utime(f, None)                 # noqa: E731  mtime now later than NEXT2's grade
        else:
            f.write_bytes(b"{damaged line" + b"x" * 10 + b"\n")   # 'released' lost, 'releasing' undecodable
            bump = None
        time.sleep(0.01)
        blk = _next2_damaged_then_restored(root, vault, bump)
        n2 = [(g["state"], g.get("ledger_line")) for g in K.read_grades(P(root)["grades"])
              if ((g.get("target") or {}).get("date"), (g.get("target") or {}).get("session")) == K.NEXT2]
        check(blk.get("release_record_error") and _due(blk) == "GRADED_HIT" and blk.get("counted_due")
              and not blk.get("release_record_held"), "SD43",
              f"{how}: NEXT2 restored before its release: due {_due(blk)} counted_due {blk.get('counted_due')} "
              f"error {str(blk.get('release_record_error'))[:60]} held {blk.get('release_record_held')} lines {n2}")
        rc, o, e = release(root, dc)
        rl = _released_line(root)
        check(rc == 0 and not rl.get("not_counted") and not rl.get("seal_damaged_not_counted"), "SD43",
              f"{how}: K3 rc {rc} released not_counted {rl.get('not_counted')}")
        res[how] = _due(blk)
    return res


def test_SD44_held_key_gets_no_after_final_notice():
    """Fix round 4 F3 (owner: "a wrong notice"): (a) s474a A05's sequence: V2 seal damaged, receipts
    back, V3 graded GRADED_HIT before the release, V2 released as not counted; receipts lost again,
    V2 and V3 graded: no SEAL_DAMAGED_AFTER_FINAL_GRADE notice and no seal_damaged_after_final entry
    (the summaries hold the key as not counted). (b) a key held by an unusable release record that
    could name it (graded before the bad line was written): seal damaged, restored, a final hit
    under a checked seal; then a release record whose only line cannot be decoded; then the pin
    damaged: no such notice that run either (the next run that reads the record decides). The control (a key held by nothing gets the notice) is
    SD15."""
    _mods()
    w, root, vault, dc = K.practice_root("sd44a")
    K.seal_now(root)
    rp = P(root)["rec"]
    saved = rp.read_bytes()
    rp.unlink()
    stage(root, vault)
    check(_due(grade(root)) == DMG, "SETUP", "V2 not damaged")
    rp.write_bytes(saved)
    v3 = _make_other_version(root)
    check(_due(grade(root, pointer=v3)) == "GRADED_HIT", "SETUP", "V3 not a hit")
    rc, o, e = release(root, dc)
    check(rc == 0 and _released_nc(root), "SETUP", f"K3 rc {rc}")
    n0 = len(notices(root))
    rp.unlink()
    b2 = grade(root, pointer="daily3_current.json")
    b3 = grade(root, pointer=v3)
    after = [n.get("code") for n in notices(root)[n0:]]
    sad = (b2.get("seal_damaged_after_final") or []) + (b3.get("seal_damaged_after_final") or [])
    check("SEAL_DAMAGED_AFTER_FINAL_GRADE" not in after and not sad and _sm(b3)[0] == 0, "SD44",
          f"(a) held key: notices after {after}, seal_damaged_after_final {[x.get('state') for x in sad]}, "
          f"V3 summary {_sm(b3)}")
    # (b) held by the record error
    w, root, vault, dc = K.practice_root("sd44b")
    K.seal_now(root)
    rp = P(root)["rec"]
    saved = rp.read_bytes()
    rp.unlink()
    stage(root, vault)
    check(_due(grade(root)) == DMG, "SETUP", "(b) not damaged")
    rp.write_bytes(saved)
    blk = grade(root)
    check(_due(blk) == "GRADED_HIT", "SETUP", f"(b) restored: {_due(blk)}")
    time.sleep(0.01)
    P(root)["release"].write_bytes(b"{damaged line\n")
    n0 = len(notices(root))
    rp.unlink()
    blk = grade(root)
    after = [n.get("code") for n in notices(root)[n0:]]
    check(blk.get("release_record_error") and "SEAL_DAMAGED_AFTER_FINAL_GRADE" not in after
          and not blk.get("seal_damaged_after_final"), "SD44",
          f"(b) record error {str(blk.get('release_record_error'))[:60]}: notices after {after}, "
          f"seal_damaged_after_final {blk.get('seal_damaged_after_final')}")
    return {"b_notices_after": after, "b_error": str(blk.get("release_record_error"))[:40]}


def _c13_diagnostics(root, pointer):
    """Chapter 13 in process (generate_diagnostics, sealed) in an empty folder of its own."""
    _mods()
    m = K.C13()
    d = root / f"c13run_{len(list(root.glob('c13run_*')))}"
    d.mkdir()
    q = P(root)
    cwd = os.getcwd()
    os.chdir(d)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            return m.generate_diagnostics(pool_source="sealed", dataset_pointer=str(root / pointer),
                                          sealed_ledger=str(q["led"]), pool_grades=str(q["grades"]),
                                          sealed_arm=ARM, outcome_known_log=str(q["known"]))
    finally:
        os.chdir(cwd)


def test_SD45_unsettled_due_reports_no_other_versions_hit():
    """Fix round 4 F5 (owner: "the same class as Beta's LIVE Q3"): SD39's case (only another grading
    version graded the line, GRADED_HIT; the candidate version has no grade): Chapter 13's legacy
    prediction_validation reports no hit: no prediction list (exact_hits 0, pool_size 0),
    membership_hit not true, grade_state not GRADED_HIT, due_unsettled carried. Control: on the
    other version itself (settled) the same block reports the hit."""
    _mods()
    w, root, vault, dc = K.practice_root("sd45")
    K.seal_now(root)
    stage(root, vault)
    v2 = _make_other_version(root)
    ctl = _c13_diagnostics(root, v2)["prediction_validation"]
    check(ctl.get("exact_hits") == 1 and ctl.get("grade_state") == "GRADED_HIT" and not ctl.get("due_unsettled"),
          "SETUP", f"control on the settled version: {ctl.get('exact_hits')} {ctl.get('grade_state')}")
    preds, _a, blk = K.C13().load_sealed_grading(
        dataset_pointer=str(root / "daily3_candidate.json"), sealed_ledger=str(P(root)["led"]),
        pool_grades=str(P(root)["grades"]), sealed_arm=ARM, outcome_known_log=str(P(root)["known"]))
    check(blk.get("due_unsettled"), "SETUP", "not unsettled")
    pv = _c13_diagnostics(root, "daily3_candidate.json")["prediction_validation"]
    got = {"n_preds": len(preds), "exact_hits": pv.get("exact_hits"), "pool_size": pv.get("pool_size"),
           "membership_hit": pv.get("membership_hit"), "grade_state": pv.get("grade_state"),
           "due_unsettled": bool(pv.get("due_unsettled"))}
    # fix round 5 (Beta R2 Q10): exact values for this fixture: pool size 0, state UNSETTLED, null membership
    check(not preds and pv.get("exact_hits") == 0 and not pv.get("hit_values") and pv.get("pool_size") == 0
          and pv.get("membership_hit") is None and pv.get("grade_state") == "UNSETTLED"
          and pv.get("due_unsettled"), "SD45", f"unsettled due, legacy block: {got}")
    return got


# ---- B133 fix round 5 (s487a; owner 2026-12-20 3:16 PM block, item 3; Beta R2 Q1, Q6, Q10) -------------
def _no_count(blk):
    """(ok, got): a Chapter 13 block gives no counted answer: both due flags false, and
    summary_current, summary_by_arm (the arm), summary_arm_draw_pairs and the miss streak count no
    graded draw and no hit."""
    # row B193 (Beta R3 Q7): a missing field is not read as zero. Each summary, the streak and both due
    # flags must be present (an int count, a bool flag); only the arm's own entry in summary_by_arm may be
    # absent, which is what summarize_by_arm gives for an arm with no counted grade
    def num(d, k):
        v = d.get(k) if isinstance(d, dict) else None
        return v if isinstance(v, int) and not isinstance(v, bool) else "MISSING"

    sc = blk.get("summary_current")
    sp = blk.get("summary_arm_draw_pairs")
    sba = blk.get("summary_by_arm")
    sb = sba.get(ARM, {"graded": 0, "hits": 0}) if isinstance(sba, dict) else None
    ms = blk.get("miss_streak")
    flags = {f: (blk.get(f) if isinstance(blk.get(f), bool) else "MISSING")
             for f in ("counted_due", "counted_due_new")}
    got = {**flags,
           "current": (num(sc, "graded"), num(sc, "hits")),
           "pairs": (num(sp, "graded"), num(sp, "hits")),
           "by_arm": (num(sb, "graded"), num(sb, "hits")),
           "streak": (num(ms, "counted"), num(ms, "hits"))}
    ok = (got["counted_due"] is False and got["counted_due_new"] is False
          and got["current"] == got["pairs"] == got["by_arm"] == got["streak"] == (0, 0))
    return ok, got


@contextlib.contextmanager
def _record_unreadable(root, how):
    """The synthetic release record unreadable for the block: 'mode000' (a permission error), or
    'undecodable' (one undecodable closed line in place of both phases). Restored after.

    Row B193 fix round 3 (owner 2026-12-22 10:05 AM block, B5; L04): waits 20 ms before it damages or
    locks the file. The file system stamped a write up to 1.2 ms before the clock read just before it
    (lead, 2026-12-22: 300 of 300 writes stamped early, at most 1.207 ms), so a record damaged right
    after a grade could look older than that grade, and the key a bad line could name would be judged
    graded after the bad line (_could_be_named) and stay counted. L04 failed 8 of 40 runs with no wait,
    0 of 40 with 2 ms. Limit: the edge was measured on synthetic files only; that a real release never
    comes that close to a grade is from reading, not measured."""
    f = P(root)["release"]
    saved = f.read_bytes()
    time.sleep(0.020)
    if how == "mode000":
        os.chmod(f, 0)
    else:
        f.write_bytes(b"{damaged line" + b"x" * 10 + b"\n")
    try:
        yield
    finally:
        if how == "mode000":
            os.chmod(f, 0o644)
        else:
            f.write_bytes(saved)


def test_SD46_unreadable_record_after_release_counts_nothing():
    """Beta R2 Q1, sequence 1 (owner 3:16 PM block: "a file that cannot be read for a moment must
    never let a not-counted draw count"): SD37 through release (V2 seal damaged, V3 hit written before
    the release, V2 released not counted), the next draw staged; then the release record cannot be
    read (mode 000; one undecodable closed line in place of both phases): re-reading V3 and grading
    the next candidate give no counted answer (both due flags false, three summaries and the streak
    zero), the key is reported unsettled, and the grade file keeps the V3 hit line unchanged. With
    the record readable again the confirmed decision governs: still nothing counted, no error."""
    _mods()
    res = {}
    for how in ("mode000", "undecodable"):
        w, root, vault, dc = K.practice_root(f"sd46{how}")
        K.seal_now(root)
        rp = P(root)["rec"]
        saved = rp.read_bytes()
        rp.unlink()
        stage(root, vault)
        check(_due(grade(root)) == DMG, "SETUP", f"{how}: V2 not damaged")
        rp.write_bytes(saved)
        v3 = _make_other_version(root)
        check(_due(grade(root, pointer=v3)) == "GRADED_HIT", "SETUP", f"{how}: V3 not a hit")
        grade(root)
        rc, o, e = release(root, dc)
        check(rc == 0 and _released_nc(root), "SETUP", f"{how}: K3 on V2 rc {rc}")
        stage(root, vault)
        gb = P(root)["grades"].read_bytes()
        with _record_unreadable(root, how):
            b3 = grade(root, pointer=v3)
            bn = grade(root)
        for name, b in (("V3 re-read", b3), ("next candidate", bn)):
            ok, got = _no_count(b)
            check(b.get("release_record_error") and ok, "SD46",
                  f"{how}, record unreadable, {name}: {got} error {str(b.get('release_record_error'))[:50]}")
        check([ARM, *K.TARGET] in (b3.get("release_record_unsettled") or []) and b3.get("due_unsettled"), "SD46",
              f"{how}: V3 re-read: unsettled {b3.get('release_record_unsettled')} due_unsettled {b3.get('due_unsettled')}")
        hits = [g for _i, g in _target_lines(root, _cand_vid(root, v3)) if g["state"] == "GRADED_HIT"]
        check(P(root)["grades"].read_bytes().startswith(gb) and len(hits) == 1 and not hits[0].get("recorded_only"),
              "SD46", f"{how}: the original grades changed")
        b3 = grade(root, pointer=v3)
        bn = grade(root)
        for name, b in (("V3 re-read", b3), ("next candidate", bn)):
            ok, got = _no_count(b)
            check(not b.get("release_record_error") and ok, "SD46", f"{how}, readable again, {name}: {got}")
        res[how] = "no count"
    return res


def test_SD47_unreadable_record_missing_release_counts_nothing():
    """Beta R2 Q1, sequence 2 (s474a A:99-113): ledger and receipts gone before any grade,
    ERROR_MISSING released (not counted); the synthetic seal pair put back; the release record cannot
    be read (mode 000; one undecodable closed line in place of both phases); the released pointer is
    graded: no counted answer (both due flags false, due_unsettled, summaries and streak zero), no
    counted line grade written, the release record bytes unchanged. Readable again: the hold governs
    (nothing counted, no error)."""
    _mods()
    res = {}
    for how in ("mode000", "undecodable"):
        w, root, vault, dc = K.practice_root(f"sd47{how}")
        K.seal_now(root)
        q = P(root)
        led_b, rec_b = q["led"].read_bytes(), q["rec"].read_bytes()
        q["led"].unlink()
        q["rec"].unlink()
        stage(root, vault)
        check(_due(grade(root)) == "ERROR_MISSING", "SETUP", f"{how}: not ERROR_MISSING")
        rc, o, e = release(root, dc)
        check(rc == 0 and released(root), "SETUP", f"{how}: release rc {rc}")
        relb = q["release"].read_bytes()
        q["led"].write_bytes(led_b)
        q["rec"].write_bytes(rec_b)
        n0 = len(K.read_grades(q["grades"]))
        with _record_unreadable(root, how):
            b = grade(root, pointer="daily3_current.json")
        ok, got = _no_count(b)
        check(b.get("release_record_error") and ok and b.get("due_unsettled")
              and [ARM, *K.TARGET] in (b.get("release_record_unsettled") or []), "SD47",
              f"{how}, record unreadable: {got} due {_due(b)} due_unsettled {bool(b.get('due_unsettled'))} "
              f"unsettled {b.get('release_record_unsettled')}")
        new = K.read_grades(q["grades"])[n0:]
        check(not [g for g in new if g["state"] in ("GRADED_HIT", "GRADED_MISS") and not g.get("recorded_only")],
              "SD47", f"{how}: a counted line grade was written while unreadable: {[g['state'] for g in new]}")
        check(q["release"].read_bytes() == relb, "SETUP", f"{how}: the release record changed")
        b = grade(root, pointer="daily3_current.json")
        ok, got = _no_count(b)
        check(not b.get("release_record_error") and ok, "SD47", f"{how}, readable again: {got} due {_due(b)}")
        res[how] = "no count"
    return res


def _after_final_disagrees(root):
    """Every SEAL_DAMAGED_AFTER_FINAL_GRADE notice on disk whose claim disagrees with the governing
    decision of the version it names: that version's governing grade (governing_grade over the grade
    file for the key and arm) is not a counted grade of the notice's state, or a release line of that
    version names the key as not counted."""
    pc, _ = _mods()
    gs = K.read_grades(P(root)["grades"])
    held = set()
    for r in release_lines(root):
        for f in ("seal_damaged_not_counted", "not_counted"):
            for x in (r.get(f) or []):
                held.add((r.get("version_id"), x.get("arm_id"), x.get("date"), x.get("session")))
    bad = []
    for n in notices(root):
        if n.get("code") != "SEAL_DAMAGED_AFTER_FINAL_GRADE":
            continue
        t = n.get("target") or {}
        gv = pc.governing_grade(pc.key_grade_lines(gs, t.get("date"), t.get("session"), n.get("arm_id"),
                                                   n.get("grading_version_id"), n.get("grading_dataset_sha256")))
        st = gv.get("state") if gv else None
        if st != n.get("state") or st not in ("GRADED_HIT", "GRADED_MISS") or \
                (n.get("grading_version_id"), n.get("arm_id"), t.get("date"), t.get("session")) in held:
            bad.append({"version": n.get("grading_version_id"), "notice_state": n.get("state"), "governing": st})
    return bad


def test_SD48_after_final_notice_matches_its_versions_decision():
    """Beta R2 Q6 (owner 3:16 PM block: "a notice's claim and identity must match the governing decision
    for the version it names. Test both orders of the second receipt loss"): V2 graded seal damaged,
    receipts back, V3 (SD37's other version) graded GRADED_HIT, V2 re-read; then the receipts are lost
    a second time (before) before the release, V2 graded, K3 releases V2 (or after) K3 releases V2,
    then the loss, V2 and V3 graded. In both orders every SEAL_DAMAGED_AFTER_FINAL_GRADE notice agrees
    with the governing decision of the version it names (none says a hit stands for V2, which is
    seal damaged and released as not counted). The control (a standing grade on its own version gets
    its notice) is SD15."""
    _mods()
    res, errs = {}, []
    for order in ("before", "after"):
        w, root, vault, dc = K.practice_root(f"sd48{order}")
        K.seal_now(root)
        rp = P(root)["rec"]
        saved = rp.read_bytes()
        rp.unlink()
        stage(root, vault)
        check(_due(grade(root)) == DMG, "SETUP", f"{order}: V2 not damaged")
        rp.write_bytes(saved)
        v3 = _make_other_version(root)
        check(_due(grade(root, pointer=v3)) == "GRADED_HIT", "SETUP", f"{order}: V3 not a hit")
        grade(root)
        sad = []
        if order == "before":
            rp.unlink()
            b2 = grade(root)
            sad += b2.get("seal_damaged_after_final") or []
            check(_due(b2) == DMG, "SETUP", f"before: V2 due {_due(b2)}")
            rc, o, e = release(root, dc)
            check(rc == 0 and _released_nc(root), "SETUP", f"before: K3 rc {rc} {(o + e)[-200:]}")
        else:
            rc, o, e = release(root, dc)
            check(rc == 0 and _released_nc(root), "SETUP", f"after: K3 rc {rc} {(o + e)[-200:]}")
            rp.unlink()
            sad += grade(root, pointer="daily3_current.json").get("seal_damaged_after_final") or []
            b3 = grade(root, pointer=v3)
            sad += b3.get("seal_damaged_after_final") or []
            # the held key's damage on V3 (its hit is held, so it does not stand) is graded and told as
            # damage: V3's governing grade is ERROR_SEAL_DAMAGED with a SEAL_DAMAGED notice of V3's identity
            v3vid = _cand_vid(root, v3)
            n3 = [n for n in notices(root) if n.get("code") == "SEAL_DAMAGED" and n.get("grading_version_id") == v3vid]
            if _due(b3) != DMG or len(n3) != 1:
                errs.append(f"after: V3 due {_due(b3)}, SEAL_DAMAGED notices of V3 {len(n3)} (want {DMG}, 1)")
        bad = _after_final_disagrees(root)
        if bad or sad:
            errs.append(f"{order}: notices that disagree {bad}; seal_damaged_after_final "
                        f"{[x.get('state') for x in sad]}")
        res[order] = [n.get("code") for n in notices(root)]
    check(not errs, "SD48", " | ".join(errs) + f" (codes by order {res})")
    return res


def test_SD49_missing_release_held_by_first_phase_alone():
    """Beta R2 Q10: an ERROR_MISSING release whose 'released' line is lost (only the 'releasing' line,
    the first phase, remains and it is readable): the seal pair put back, the released pointer graded:
    the line grade is recorded only, nothing counted, no error; nor on the next draw."""
    _mods()
    w, root, vault, dc = K.practice_root("sd49")
    K.seal_now(root)
    q = P(root)
    led_b, rec_b = q["led"].read_bytes(), q["rec"].read_bytes()
    q["led"].unlink()
    q["rec"].unlink()
    stage(root, vault)
    check(_due(grade(root)) == "ERROR_MISSING", "SETUP", "not ERROR_MISSING")
    rc, o, e = release(root, dc)
    check(rc == 0 and released(root), "SETUP", f"release rc {rc}")
    keep = [x for x in q["release"].read_bytes().split(b"\n") if x and json.loads(x).get("phase") == "releasing"]
    check(len(keep) == 1, "SETUP", f"releasing lines {len(keep)}")
    q["release"].write_bytes(keep[0] + b"\n")
    q["led"].write_bytes(led_b)
    q["rec"].write_bytes(rec_b)
    b = grade(root, pointer="daily3_current.json")
    ok, got = _no_count(b)
    hits = [g for _i, g in _target_lines(root) if g["state"] == "GRADED_HIT"]
    check(ok and not b.get("release_record_error") and hits and all(g.get("recorded_only") for g in hits), "SD49",
          f"released pointer, first phase only: {got} error {b.get('release_record_error')} "
          f"hits {[(g['state'], g.get('recorded_only')) for g in hits]}")
    stage(root, vault)
    ok, got = _no_count(grade(root))
    check(ok, "SD49", f"next draw: {got}")
    return {"due": _due(b), "counted": 0}


def test_SD50_after_final_notice_never_signed_with_none():
    """B133 fix round 5c (owner 2026-12-20 6:48 PM block, item 1; attack s495a F3): A07 (V3 graded a hit,
    final), then V3's grade line rewritten BY HAND with grading_version_id null (no live path writes one:
    Chapter 13 always passes a resolved pointer with a version id), then the receipts lost and the candidate
    (V2) graded. No SEAL_DAMAGED_AFTER_FINAL_GRADE notice, and no seal_damaged_after_final entry, is signed
    with a None version id. Without the guard both are (round 5b). With it there is no notice for this key:
    a stated limit (READY_s498a)."""
    _mods()
    w, root, vault, dc = K.practice_root("sd50")
    K.seal_now(root)
    stage(root, vault)
    v3 = _make_other_version(root)
    check(_due(grade(root, pointer=v3)) == "GRADED_HIT", "SETUP", "V3 not a hit")
    q = P(root)
    out = []
    for ln in q["grades"].read_text().splitlines():
        g = json.loads(ln)
        if g.get("state") == "GRADED_HIT":
            g["grading_version_id"] = None
        out.append(json.dumps(g, sort_keys=True))
    check(sum('"grading_version_id": null' in x for x in out) == 1, "SETUP", "no single hit line to rewrite")
    q["grades"].write_text("\n".join(out) + "\n")
    q["rec"].unlink()
    blk = grade(root)
    tgt = {"date": K.TARGET[0], "session": K.TARGET[1]}
    none_n = [n for n in notices(root) if n.get("arm_id") == ARM and (n.get("target") or {}) == tgt
              and n.get("grading_version_id") is None]
    none_s = [x for x in blk.get("seal_damaged_after_final") or [] if x.get("grading_version_id") is None]
    got = {"none_notices": [(n.get("code"), n.get("state")) for n in none_n],
           "none_entries": [x.get("state") for x in none_s], "due": _due(blk)}
    check(not none_n and not none_s, "SD50", f"signed with None: {got}")
    # row B193 (Beta R3 Q7): the stated limit exactly: no notice of any kind and no entry for this key
    # (a change here is seen, not passed over)
    key_n = [(n.get("code"), n.get("grading_version_id")) for n in notices(root)
             if n.get("arm_id") == ARM and (n.get("target") or {}) == tgt]
    check(not key_n and not (blk.get("seal_damaged_after_final") or []) and not (blk.get("seal_loss_seen") or []),
          "SD50", f"the F3 limit is silence for this key; got notices {key_n}, entries "
          f"{blk.get('seal_damaged_after_final')}, {blk.get('seal_loss_seen')}")
    return got


# ---- the attack's kill tests (s443a), plain -----------------------------------------------------------
def _damaged_then_graded(name):
    _mods()
    w, root, vault, dc = K.practice_root(name)
    K.seal_now(root)
    rp = P(root)["rec"]
    saved = rp.read_bytes()
    rp.unlink()
    stage(root, vault)
    grade(root)
    return w, root, vault, dc, saved


def test_K08_recorded_only_line_never_stands():
    """Y08: released as not counted, receipts restored (a recorded_only hit holds the pin), receipts
    lost again: no 'grade stands and is counted' notice for a draw released as not counted."""
    w, root, vault, dc, saved = _damaged_then_graded("k08")
    rc, o, e = release(root, dc)
    check(rc == 0, "SETUP", f"release rc {rc}")
    rp = P(root)["rec"]
    rp.write_bytes(saved)
    grade(root, pointer="daily3_current.json")
    rp.unlink()
    blk = grade(root, pointer="daily3_current.json")
    check([n["code"] for n in notices(root)] == ["SEAL_DAMAGED"], "K08", f"notices {[n['code'] for n in notices(root)]}")
    check(not blk.get("seal_damaged_after_final") and _sm(blk)[0] == 0, "K08",
          f"after_final {blk.get('seal_damaged_after_final')} graded {_sm(blk)[0]}")
    return {"notices": 1}


def test_K12_release_ignores_recorded_only_lines():
    """Y12 (governing_grade lets a recorded_only line decide). s443a's steps (release record unreadable
    while the receipts are restored before release): since item 3 that run writes no line grade, so
    they no longer make a recorded_only line before a release; the key is still released as not
    counted. Re-pointed part (the same mutant): a release that crashed after its 'releasing' line and
    BEFORE the pointer moved, receipts restored, graded (the regrade is recorded_only, item 7): the
    retried release records the key as not counted, as Chapter 13 reports it."""
    # s443a's steps, literal
    w, root, vault, dc, saved = _damaged_then_graded("k12")
    f = P(root)["release"]
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text("")
    os.chmod(f, 0)
    try:
        P(root)["rec"].write_bytes(saved)
        blk = grade(root)
    finally:
        os.chmod(f, 0o644)
    check(_due(blk) == DMG, "K12", f"literal: due {_due(blk)}")
    rc, o, e = release(root, dc)
    check(rc == 0 and _released_nc(root), "K12", f"literal: release rc {rc} {(o + e)[-200:]}")
    # re-pointed: the release crashed after its 'releasing' line, before the pointer moved
    w, root, vault, dc, saved = _damaged_then_graded("k12b")
    f = P(root)["release"]
    f.parent.mkdir(parents=True, exist_ok=True)
    cand = json.loads((root / "daily3_candidate.json").read_text())
    with open(f, "a") as fh:
        fh.write(json.dumps({"schema": "tfm.e2e.release_record.v1", "phase": "releasing",
                             "sha256": cand["sha256"], "version_id": cand.get("version_id"),
                             "seal_damaged_not_counted": [{"arm_id": ARM, "date": K.TARGET[0],
                                                           "session": K.TARGET[1], "state": DMG}]}) + "\n")
    P(root)["rec"].write_bytes(saved)
    blk = grade(root)
    rec = [g for g in grades_for_target(root) if g["state"] == "GRADED_HIT"]
    check(rec and all(g.get("recorded_only") for g in rec) and _due(blk) == DMG, "K12",
          f"held regrade {[(g['state'], g.get('recorded_only')) for g in rec]} due {_due(blk)}")
    rc, o, e = release(root, dc)
    check(rc == 0 and _released_nc(root), "K12", f"re-pointed: release rc {rc} {(o + e)[-200:]}")
    return {"due": DMG}


def test_K21_release_refuses_empty_primary_arm():
    """Y21: --primary-arm '' is refused like no arm (exit 2, tree unchanged)."""
    _mods()
    w, root, vault, dc = K.practice_root("k21")
    K.seal_now(root)
    stage(root, vault)
    grade(root)
    before = K.tree_sha(root, False)
    rc, o, e = K.run_sr(K.base_args(root) + ["--release", "--delay-config", str(dc), "--primary-arm", ""])
    check(rc == 2 and K.tree_sha(root, False) == before, "K21", f"rc {rc} {(o + e)[-200:]}")
    return {"rc": rc}


def _hit_then(name, damage):
    _mods()
    w, root, vault, dc = K.practice_root(name)
    K.seal_now(root)
    stage(root, vault)
    grade(root)
    led = P(root)["led"]
    damage(led)
    q = P(root)
    try:
        return K.C13().load_sealed_grading(dataset_pointer=str(root / "daily3_candidate.json"),
                                           sealed_ledger=str(q["led"]), pool_grades=str(q["grades"]),
                                           sealed_arm=ARM, outcome_known_log=str(q["known"]))
    finally:
        os.chmod(led, 0o644)


def test_K23_standing_hit_reads_no_pool_from_changed_bytes():
    """Y23: a hit stands after its line was rewritten with another pool; Chapter 13 gives no
    prediction list (it never reads the pool from bytes that were not graded)."""
    def other_pool(led):
        o = json.loads(led.read_text())
        o["pool"] = [(x + 1) % 1000 for x in o["pool"]]
        led.write_text(json.dumps(o) + "\n")
    preds, _a, blk = _hit_then("k23", other_pool)
    check(_due(blk) == "GRADED_HIT" and preds == [], "K23", f"due {_due(blk)} preds {preds[:3]}")
    return {"preds": 0}


def test_K24_standing_hit_ledger_unreadable_no_crash():
    """Y24: a hit stands after the ledger became unreadable (mode 000); Chapter 13 does not raise."""
    try:
        preds, _a, blk = _hit_then("k24", lambda led: os.chmod(led, 0))
    except OSError as e:
        check(False, "K24", f"Chapter 13 raised {type(e).__name__}")
    check(_due(blk) == "GRADED_HIT" and preds == [], "K24", f"due {_due(blk)} preds {preds[:3]}")
    return {"preds": 0}


def test_K03_file_position_not_stamp_decides():
    """Y03, Y16 re-pointed (item 8 replaces the stamp tie rule; ATTACK_s443a K03 asserted 'a tie goes
    to seal damaged', which items 3 and 8 together reverse; kept by the owner 2026-12-20 8:19 AM, E1).
    Damage graded (checked: due ERROR_SEAL_DAMAGED, its target-level line on disk with the stamp
    given), receipts restored before any release, regraded with the SAME stamp, and (second case) with
    an OLDER stamp (checked: the GRADED_HIT line on disk carries that stamp and sits AFTER the damage
    line in the file): the regrade is later in the file, so it governs: due GRADED_HIT, counted,
    released counted; Chapter 13 and K3 give the one answer. Kills the round-1 stamp rule in
    governing_grade (MB50). MB51 (the stamp rule in counted_view) passes here: SD29 kills it (Beta R1
    Q4/Q9)."""
    _mods()
    res = {}
    for how, t_dmg, t_re in (("same", "10", "10"), ("older", "20", "10")):
        w, root, vault, dc = K.practice_root(f"k03{how}")
        K.seal_now(root)
        rp = P(root)["rec"]
        saved = rp.read_bytes()
        rp.unlink()
        stage(root, vault)
        s_dmg, s_re = f"2099-01-01T00:00:{t_dmg}.000000Z", f"2099-01-01T00:00:{t_re}.000000Z"
        with _clock(s_dmg):
            blk = grade(root)
        check(_due(blk) == DMG, "K03", f"{how}: the first grade is not seal damaged: {_due(blk)}")
        rp.write_bytes(saved)
        with _clock(s_re):
            blk = grade(root)
        tl = _target_lines(root)
        dl = [(i, g.get("graded_at_utc")) for i, g in tl if g.get("ledger_line") is None and g["state"] == DMG]
        hl = [(i, g.get("graded_at_utc")) for i, g in tl if g["state"] == "GRADED_HIT"]
        check(len(dl) == 1 and dl[0][1] == s_dmg and len(hl) == 1 and hl[0][1] == s_re and hl[0][0] > dl[0][0],
              "K03", f"{how}: persisted (position, stamp): damage {dl}, hit {hl}")
        check(_due(blk) == "GRADED_HIT" and _sm(blk) == (1, 0), "K03", f"{how}: due {_due(blk)} summary {_sm(blk)}")
        rc, o, e = release(root, dc)
        check(rc == 0 and released(root) and not _released_nc(root), "K03", f"{how}: release rc {rc}")
        res[how] = _due(blk)
    return res


GATES = [test_SD1_damaged_line, test_SD2_receipts_lost, test_SD3_tampered_record, test_SD4_unreceipted_line,
         test_SD5_retryable_then_final, test_SD6_hit_count, test_SD7_nothing_shows_a_seal,
         test_SD8_receipted_malformed, test_SD9_one_notice_release_writes_missing, test_SD10_torn_then_reseal,
         test_SD11_receipts_unreadable, test_SD12_files_gone_grade_shows_seal,
         test_SD13_pin_holds_for_old_grade_file, test_SD14_f1_matrix_both_orders,
         test_SD15_final_grade_before_damage, test_SD16_released_not_counted_stays,
         test_SD17_notice_cannot_be_written, test_SD18_missing_then_damaged_same_version,
         test_SD19_receipted_record_names_no_arm, test_SD20_stale_grade_waits,
         test_SD21_dry_run_writes_no_notice, test_SD22_grader_repairs_lost_notice,
         test_SD23_two_due_targets_two_notices, test_SD24_k3_release_needs_primary_arm,
         test_SD25_cut_append_no_receipt, test_SD26_pin_by_line_and_sha, test_SD27_hold_reads_releasing_line,
         test_SD28_clock_back_release_now, test_SD29_unshown_hit_older_stamp,
         test_SD30_failed_notice_retried_when_not_due, test_SD31_release_record_bad_value,
         test_SD32_unreadable_record_decides_nothing, test_SD33_summary_follows_due_grade_across_versions,
         test_SD34_whitespace_arm_refused, test_SD35_damaged_again_after_restore,
         test_SD36_released_key_not_counted_when_not_due,
         test_SD37_released_key_not_counted_across_versions, test_SD38_released_missing_not_counted_later,
         test_SD39_no_grade_on_this_version_is_unsettled, test_SD40_fresh_decision_when_governing_side_changes,
         test_SD41_grade_and_release_serialised, test_SD42_release_record_null_is_not_missing,
         test_SD43_bad_old_release_line_holds_only_keys_it_could_name,
         test_SD44_held_key_gets_no_after_final_notice, test_SD45_unsettled_due_reports_no_other_versions_hit,
         test_SD46_unreadable_record_after_release_counts_nothing,
         test_SD47_unreadable_record_missing_release_counts_nothing,
         test_SD48_after_final_notice_matches_its_versions_decision,
         test_SD49_missing_release_held_by_first_phase_alone,
         test_SD50_after_final_notice_never_signed_with_none,
         test_K03_file_position_not_stamp_decides, test_K08_recorded_only_line_never_stands,
         test_K12_release_ignores_recorded_only_lines, test_K21_release_refuses_empty_primary_arm,
         test_K23_standing_hit_reads_no_pool_from_changed_bytes, test_K24_standing_hit_ledger_unreadable_no_crash]


def gate_id(fn):
    return fn.__name__.split("_")[1]


def run_gates(only=None):
    res = []
    for fn in GATES:
        gid = gate_id(fn)
        if only and gid != only:
            continue
        t0 = time.time()
        try:
            status, msg = "PASS", json.dumps(fn(), default=str)[:300]
        except AssertionError as e:
            status, msg = "BEHAVIOUR", str(e)[:500]
        except Exception as e:  # noqa: BLE001
            status, msg = "CRASH", f"{type(e).__name__}: {e} | {traceback.format_exc()[-400:]}"
        res.append((gid, status))
        print(f"{gid:5s} {status:9s} {time.time() - t0:5.1f}s  {msg}", flush=True)
    return res


def run_one_mutant(mid):
    gate = MUTANTS[mid][3]
    env = dict(os.environ, B133_MUTANT=mid, B133_SELFTEST_DIR=str(WORK / f"mut_{mid}"))
    # fix round 5: a mutant credited to an attack test (A..) runs tests/test_attack_s474a.py for it
    # round 5b: a mutant credited to X.. runs tests/test_attack_s490a.py
    # round 5c: a mutant credited to Y.. runs tests/test_attack_s495a.py
    cmd = ([sys.executable, "-u", str(Path(__file__).with_name("test_attack_s474a.py")), gate, "--report-hits"]
           if gate.startswith("A") else
           [sys.executable, "-u", str(Path(__file__).with_name("test_attack_s490a.py")), gate, "--report-hits"]
           if gate.startswith("X") else
           [sys.executable, "-u", str(Path(__file__).with_name("test_attack_s495a.py")), gate, "--report-hits"]
           if gate.startswith("Y") else [sys.executable, "-u", __file__, "--only", gate, "--report-hits"])
    r = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=900)
    hits = re.search(r"MUT_HITS=(\d+)", r.stdout)
    hits = int(hits.group(1)) if hits else 0
    line = next((x for x in r.stdout.splitlines() if x.startswith(gate + " ")), "")
    parts = line.split()
    return (hits > 0 and len(parts) > 1 and parts[1] in ("BEHAVIOUR", "FAIL") and f"[{gate}]" in line,
            hits, line[:240])


def main():
    args = sys.argv[1:]
    if "--mutants" in args:
        sel = [a for a in args[args.index("--mutants") + 1:] if a.startswith("MB")] or sorted(MUTANTS)
        killed = 0
        for mid in sel:
            k, hits, line = run_one_mutant(mid)
            killed += k
            print(f"{mid} {'KILLED' if k else 'SURVIVED'} hits={hits} gate={MUTANTS[mid][3]} "
                  f"({MUTANTS[mid][4]}) :: {line}", flush=True)
        print(f"MUTANTS {killed}/{len(sel)} KILLED", flush=True)
        return 0 if killed == len(sel) else 1
    only = args[args.index("--only") + 1] if "--only" in args else None
    print(f"# B133 self-test  repo={REPO}  work={WORK}  mutant={MUTANT}", flush=True)
    res = run_gates(only)
    if "--report-hits" in args:
        print(f"MUT_HITS={HITS['n']}", flush=True)
    ok = sum(1 for r in res if r[1] == "PASS")
    print(f"GATES {ok}/{len(res)} PASS", flush=True)
    return 0 if ok == len(res) else 1


if __name__ == "__main__":
    sys.exit(main())
