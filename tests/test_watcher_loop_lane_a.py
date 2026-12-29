#!/usr/bin/env python3
"""
Item 6 lane A+B gates: the loop module (agents/watcher_loop.py) and its WATCHER hunks
(agents/watcher_agent.py: --loop*, --approve-loop/--reject-loop test hook, run_step _loop keyword,
WatcherConfig.progress_file). CPU only, synthetic draws only, no network, no GPU.

Plan: docs/drafts/item6_v1/PLAN_ITEM6_v4_20261130.md; owner rulings 2026-11-30 (no manual approval;
Q12 yes); Beta X-ITEM6-PLAN R3 (four LIVE points are required gates here).

Run:  python3 -u tests/test_watcher_loop_lane_a.py                  all gates
      python3 -u tests/test_watcher_loop_lane_a.py --only G03        one gate (prefix)
      python3 -u tests/test_watcher_loop_lane_a.py --mutants         every mutant against its gate
      python3 -u tests/test_watcher_loop_lane_a.py --mutants MA03    some mutants

Harness. Step 6 is a fake that seals through the real pool_contract.append_sealed and journals its
child through the real StepHook; Chapter 13 is a stub process (this file, --c13-stub) that grades
with the real chapter_13_diagnostics.load_sealed_grading and writes lane G's result file shape
(tfm.c13.once_result.v1, draft read from the lane G worktree on 2026-11-30). Kill tests run the
loop in a child process (this file, --loop-child) and SIGKILL it. Lane D's normal-entry harness
covers the real Step 6 and the real WATCHER entry; this suite covers the loop's own logic.

Each assertion carries "[<gate id>]". Mutants are weakenings of the code under test applied from
memory (never written as .py). KILLED = the credited gate fails on its own tag and the mutated
text was found (hit counter > 0). Outputs under WL_SELFTEST_DIR (default <repo>/data/
watcher_loop_lane_a_selftest/<stamp>/); no .py is written there. Nothing here measures hit rate.
"""
import hashlib
import json
import os
import random
import shlex
import shutil
import signal
import subprocess
import sys
import time
import traceback
import types
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

REPO = Path(__file__).resolve().parents[1]
CODE = Path(os.environ.get("WL_CODE_ROOT", REPO)).resolve()
sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.path.insert(0, str(CODE))
PY = sys.executable
THIS = str(Path(__file__).resolve())
BASELINE_REV = os.environ.get("WL_BASELINE_REV", "2eb65de")
WORK = Path(os.environ.get("WL_SELFTEST_DIR", REPO / "data" / "watcher_loop_lane_a_selftest"
                           / time.strftime("run_%Y%m%dT%H%M%S")))
MUTANT = os.environ.get("WL_MUTANT") or None
MUT_HITS = {"n": 0}

# ===================================================================== MUTANTS =============
# id: (file, [(old, new), ...], credited gate, description)
MUTANTS = {
    "MA01": ("agents/watcher_loop.py",
             [("        self.claim = WorkspaceClaim(self.ws).acquire(role)\n"
               "        try:\n            check_runs_dir(self.ws, runs_dir_arg)\n",
               "        self.ws.claim_path = os.path.join(runs_dir_arg or self.ws.runs_dir, CLAIM_NAME)\n"
               "        os.makedirs(os.path.dirname(self.ws.claim_path), exist_ok=True)\n"
               "        self.claim = WorkspaceClaim(self.ws).acquire(role)\n        try:\n")],
             "G01", "claim under --loop-runs-dir (plan v4 3.7a as written), no canonical check"),
    "MA02": ("agents/watcher_loop.py",
             [("        fd = os.open(self.ws.claim_path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o644)\n",
               "        fd = os.open(self.ws.claim_path, os.O_RDWR | os.O_CREAT, 0o644); os.set_inheritable(fd, True)\n"),
              ("                                     close_fds=True)", "                                     close_fds=False)")],
             "G02", "claim fd inherited by the Chapter 13 child"),
    "MA03": ("agents/watcher_loop.py",
             [("        j = ChildJournal(os.path.join(cdir, \"children.jsonl\"))\n        key = j.intent(\"c13\", \"grade\", argv)",
               "        j = ChildJournal(os.path.join(cdir, \"unjournaled.jsonl\"))\n        key = j.intent(\"c13\", \"grade\", argv)")],
             "G03", "the Chapter 13 child is not journaled with the step children"),
    "MA04": ("agents/watcher_loop.py",
             [("            if (t.get(\"date\"), t.get(\"session\")) == (gd[\"date\"], gd[\"session\"]) and \\\n"
               "                    g.get(\"arm_id\") == ctx[\"primary_arm\"]:\n                hits.append(g)",
               "            if False:\n                hits.append(g)")],
             "G04", "a durable grade with no seal line (expected kind none) is not matched"),
    "MA05": ("agents/watcher_loop.py",
             [("        ap, _ = read_json(os.path.join(cdir, \"approval.json\"))\n        if ap is not None:\n"
               "            return self._reconcile_approval(cdir, ctx, ap, dec)\n",
               "        ap, _ = read_json(os.path.join(cdir, \"approval.json\"))\n")],
             "G05", "approval records do not take precedence over generic rows"),
    "MA06": ("agents/watcher_loop.py",
             [("        if not any(e.get(\"step\") == 5 for e in done):", "        if True:")],
             "G05", "INTERRUPTED after a finished Step 5: cooldown not recorded"),
    "MA07": ("agents/watcher_loop.py",
             [("        sealed_state = COMPLETE_ABSTAINED_RECOVERED if cls == SEALED_ABSTAINED else COMPLETE_RECOVERED",
               "        sealed_state = COMPLETE_RECOVERED")],
             "G06", "an abstained seal recovered on the rejected/interrupted route loses its abstain state"),
    "MA08": ("agents/watcher_loop.py",
             [("    return {a: {\"kind\": \"abstain\" if v[0][\"abstain\"] else \"record\",",
               "    return {a: {\"kind\": \"record\",")],
             "G06", "abstain refs recorded as kind record"),
    "MA09": ("agents/watcher_loop.py",
             [("            if st in HANDING_STATES or st == ABANDONED_BEFORE_GRADE:",
               "            if st in HANDING_STATES or st in (ABANDONED_BEFORE_GRADE, STOPPED):")],
             "G07", "a STOPPED cycle is passed over"),
    "MA10": ("agents/watcher_loop.py",
             [("            req = fixture_request(fx[\"pinned_path\"] if fx else None, ctx[\"graded_draw\"])",
               "            req = fixture_request(fx[\"source\"] if fx else None, ctx[\"graded_draw\"])")],
             "G08", "the decision reads the fixture source, not the copy pinned before grading"),
    "MA11": ("agents/watcher_loop.py",
             [("        ok = (isinstance(dg, dict) and dg.get(\"state\") == \"ERROR_MISSING\"",
               "        ok = (dg is None and dg.get(\"state\") == \"ERROR_MISSING\"")],
             "G09", "plan v4 3.3(a) as written: genesis accepts only a null due grade"),
    "MA12": ("agents/watcher_loop.py",
             [("        ok = (isinstance(dg, dict) and dg.get(\"state\") == \"ERROR_MISSING\"\n"
               "              and dg.get(\"arm_id\") == ctx[\"primary_arm\"] and dg.get(\"ledger_line\") is None\n"
               "              and dg.get(\"newly_written\") is True)",
               "        ok = isinstance(dg, dict)")],
             "G09", "genesis accepts any due-grade state"),
    "MA13": ("agents/watcher_loop.py",
             [("                 \"ledger_line\": (dg.get(\"ledger_line\"), exp[\"ledger_line\"]),\n", "")],
             "G10", "the selected grade's ledger line is not compared"),
    "MA14": ("agents/watcher_loop.py",
             [("        if gr is not None:\n            rec[\"due_grade\"] = gr.get(\"due_grade\")\n", "")],
             "G10", "cycle.json drops the actual due-grade state and reason (L24)"),
    "MA15": ("agents/watcher_agent.py",
             [("                    cmd.extend(str(int(v)) for v in value)", "                    cmd.append(str(value))")],
             "G11", "loop list encoded with str() (one token)"),
    "MA16": ("agents/watcher_loop.py",
             [("            if err == PC.OPEN_TAIL or (after is not None and lineno > after):\n"
               "                unexplained.append({\"ledger_line\": lineno, \"error\": err})\n", "")],
             "G12", "only parsed records counted: an open tail or torn row is not classified"),
    "MA17": ("agents/watcher_loop.py",
             [("    whole = (not unexplained and all(len(v) == 1 and v[0][\"receipt\"] for v in per_arm.values()))",
               "    whole = (not unexplained and all(len(v) == 1 for v in per_arm.values()))")],
             "G12", "a ledger line without a receipt counted as sealed"),
    "MA18": ("agents/watcher_loop.py",
             [("                if not st[\"ends_newline\"]:\n", "                if False:\n")],
             "G13", "an open tail before the seal is not classified (seal over it)"),
    "MA19": ("agents/watcher_loop.py",
             [("    if crossed:\n        raise LoopRefusal(\"STREAM_CROSSED\", \"; \".join(crossed))",
               "    if False:\n        raise LoopRefusal(\"STREAM_CROSSED\", \"; \".join(crossed))")],
             "G14", "entry arguments of another stream accepted"),
    "MA20": ("agents/watcher_loop.py",
             [("    if [p for p in used if p != ws.known_log]:", "    if False:")],
             "G14", "a ledger with records and no stream binding accepted"),
    "MA21": ("agents/watcher_loop.py",
             [("    if ctx[\"c13_interface\"][\"audit_only\"]:\n        a += [C13_FLAG_REQUESTS",
               "    if False:\n        a += [C13_FLAG_REQUESTS")],
             "G15", "the loop does not turn on Chapter 13 audit-only requests"),
    "MA22": ("agents/watcher_loop.py",
             [("        if not ctx[\"c13_interface\"][\"audit_only\"]:\n            return \"actionable_request_created\", {\"outcome\": outcome}\n", "")],
             "G15", "fallback: an actionable request written during the cycle is not a stop"),
    "MA23": ("agents/watcher_loop.py",
             [("    if outcome not in C13_ALLOWED_OUTCOMES:", "    if False:")],
             "G16", "an unknown or proposal-branch outcome treated as [6]"),
    "MA24": ("agents/watcher_loop.py",
             [("        assert_no_live_children(self.ws, cdir)\n        ctx, err = read_json(os.path.join(cdir, \"context.json\"))",
               "        ctx, err = read_json(os.path.join(cdir, \"context.json\"))"),
              # [ITEM6 sync] the start-time copy of the same check (run(), before the --help probe)
              ("                assert_no_live_children(self.ws, _c0)\n", "                pass\n")],
             "G17", "reconcile and run() start without the child liveness check (approval pid only)"),
    "MA25": ("agents/watcher_loop.py",
             [("        if pend.get(\"request_id\") != request_id:", "        if False:")],
             "G18", "the approval request id is not checked"),
    "MA26": ("agents/watcher_loop.py",
             [("    bad = [k for k in seal_k if k < 1 or k > pool_size]", "    bad = []")],
             "G19", "seal_k range not checked before the calls"),
    "MA27": ("agents/watcher_loop.py",
             [("                                          self.pool_size)\n            load_checkpoint(self.ws)\n",
               "                                          self.pool_size)\n")],
             "G20", "no checkpoint preflight (refused only after a cycle dir is written)"),
    "MA28": ("agents/watcher_agent.py",
             [("                if _loop is not None and key in _loop.list_keys and isinstance(value, list):",
               "                if key in (\"seal_k\",) and isinstance(value, list):")],
             "G21", "list encoding applied outside the loop (default argv changes)"),
    "MA29": ("agents/watcher_agent.py",
             [("    progress_file: str = \"/tmp/cluster_progress.json\"", "    progress_file: str = \"/tmp/cluster_progress_loop.json\"")],
             "G21", "default progress path changed"),
    "MA30": ("agents/watcher_agent.py",
             [("        if _lh is not None:\n            _lh.started(_lk, process.pid)\n", "")],
             "G22", "the child's pid and start time are not journaled after Popen"),
    # [ITEM6 diag level] owner ruling 2026-11-30 evening item 1: the loop passes diagnostics_level full
    "MA40": ("agents/watcher_loop.py",
             [(",\n             \"diagnostics_level\": LOOP_DIAGNOSTICS_LEVEL}", "}")],
             "G40", "the loop does not pass diagnostics_level (pass-through removed)"),
    "MA41": ("agents/watcher_loop.py",
             [("LOOP_DIAGNOSTICS_LEVEL = \"full\"", "LOOP_DIAGNOSTICS_LEVEL = \"legacy\"")],
             "G40", "the loop passes legacy instead of full"),
    # [ITEM6 fix B1/N4/N5] attack s26c (docs/drafts/item6_v1/READY_ITEM6_FIX_B1_N4_N5_20261130.md)
    "MA42": ("agents/watcher_loop.py",
             [("            validate_steps(r.get(\"steps\") or [])\n            return r",
               "            return r")],
             "G41", "B1: the pinned fixture's step list is not checked when the decision reads it"),
    "MA43": ("agents/watcher_loop.py",
             [("        bad.update(self._decision_binding(cdir, ctx, dec, check_policy=check_policy))\n", "")],
             "G42", "B1/R1: approve() (via _pending_unbound) runs the decision's list without checking it"),
    "MA44": ("agents/watcher_loop.py",
             [("    require_execution_set(marker)\n    return Workspace(root, marker)",
               "    return Workspace(root, marker)")],
             "G43", "N4: load_workspace accepts a marker without execution_set_nodes"),
    "MA45": ("agents/watcher_loop.py",
             [("            require_execution_set(self.ws.marker)      # attack s26c N4: not only in load_workspace\n", "")],
             "G43", "N4: run()/approve() start without checking the marker's execution set"),
    "MA46": ("agents/watcher_loop.py",
             [("            require_step5_diagnostics_declared(self.ws)    # attack s26c N5, before any child\n", "")],
             "G44", "N5: the loop starts when reinforcement.json does not declare diagnostics_level"),
    "MA47": ("agents/watcher_loop.py",
             [("                require_step5_diagnostics_declared(self.ws)    # attack s26c N5\n",
               "                pass\n")],
             "G44", "N5: approve() runs when reinforcement.json does not declare diagnostics_level"),
    # [ITEM6 fix R1/N-a/N-c] attack s26e (docs/drafts/item6_v1/READY_ITEM6_FIX_R1_NA_NC_20261130.md)
    "MA50": ("agents/watcher_loop.py",
             [("        if self._decision_refused(cdir, ctx, dec):         # attack s26e R1 (resume 'run', reject)\n            return 1\n", "")],
             "G45", "R1: _advance runs a saved decision without the binding check"),
    "MA51": ("agents/watcher_loop.py",
             [("        if self._decision_refused(cdir, ctx, dec):         # attack s26e R1 (resume 'pending')\n            return None\n", "")],
             "G45", "R1: write_pending writes a pending.json for an unchecked decision"),
    "MA52": ("agents/watcher_loop.py",
             [("        bad[\"decision_sha256_recomputed\"] = \"decision.json does not hash to its digest\"\n    if ctx.get", "        pass\n    if ctx.get")],
             "G45", "R1: decision.json is not re-hashed"),
    "MA53": ("agents/watcher_loop.py",
             [("        bad[\"context_sha256_recomputed\"] = \"context.json does not hash to its digest\"\n    if dec.get", "        pass\n    if dec.get")],
             "G45", "R1/N-b: context.json is not re-hashed"),
    "MA54": ("agents/watcher_loop.py",
             [("        bad[\"decision_context_sha256\"] = ", "        _x = ")],
             "G45", "R1: the decision need not name this context"),
    "MA55": ("agents/watcher_loop.py",
             [("        bad[\"decision_cycle_id\"] = ", "        _x = ")],
             "G45", "R1: the decision need not name this cycle"),
    "MA56": ("agents/watcher_loop.py",
             [("        validate_steps(steps if isinstance(steps, list) else [], allow_full=allow_full)\n", "")],
             "G45", "R1: the saved list is not validated"),
    "MA57": ("agents/watcher_loop.py",
             [("        if dec.get(\"needs_approval\") is not True and steps != [6]:", "        if False:")],
             "G45", "R1: a decision without approval may carry more than [6]"),
    "MA58": ("agents/watcher_loop.py",
             [("        bad[\"params_execution_set_nodes\"] = ", "        _x = ")],
             "G45", "N-b: a re-hashed context without the execution set is accepted"),
    "MA59": ("agents/watcher_loop.py",
             [("        bad[\"params_diagnostics_level\"] = ", "        _x = ")],
             "G45", "N-c (ii): a re-hashed context with another diagnostics level is accepted"),
    "MA60": ("agents/watcher_loop.py",
             [("            require_step1_execution_set_declared(self.ws)   # attack s26e N-a, before any child\n", "")],
             "G46", "N-a: start does not check the Step 1 manifest declares execution_set_nodes"),
    "MA61": ("agents/watcher_loop.py",
             [("                require_step5_diagnostics_declared(self.ws)\n                why = step5_argv_problem(argv)",
               "                why = step5_argv_problem(argv)")],
             "G47", "N-c (i): the step hook does not re-check the Step 5 declaration"),
    "MA62": ("agents/watcher_loop.py",
             [("                why = step5_argv_problem(argv)\n", "                why = None\n")],
             "G47", "N-c (i): the step hook does not check Step 5's argv"),
    # [ITEM27 B2] attack s776a: decision.json lost after Step 6 sealed
    "MA63": ("agents/watcher_loop.py",
             [("        sealed = self._seal_without_decision(cdir, ctx)\n", "        sealed = None\n")],
             "G50", "B2: a lost decision is made again without looking for a seal"),
    "MA64": ("agents/watcher_loop.py",
             [("                    raise ValueError(berr or \"is empty\")\n", "                    return None\n")],
             "G50", "B2: an unreadable pre_seal.json is taken as 'nothing sealed'"),
    "MA65": ("agents/watcher_loop.py", [("                if grown:\n", "                if False:\n")],
             "G50", "B2: a first day's ledger that is gone is taken as 'nothing sealed'"),
    # [ITEM27 last piece] read s792a: B1, G1, G3 and its faults R01, R03, R06, R07, R08
    "MA66": ("agents/watcher_loop.py",
             [("                    raise ValueError(berr or \"is empty\")\n",
               "                    raise ValueError(berr or \"is empty\")\n            else:\n                return None\n")],
             "G50", "B1: without pre_seal.json the ledger is not asked"),
    "MA67": ("agents/watcher_loop.py",
             [("        dec = self._read_or_refuse(cdir, \"decision.json\")\n",
               "        dec, _ = read_json(os.path.join(cdir, \"decision.json\"))\n")],
             "G50", "G1: a decision.json that may not be read is taken as lost"),
    "MA68": ("agents/watcher_loop.py",
             [("getattr(e, \"filename\", None) or bad, e)", "\"the named file\", e)")],
             "G50", "G3: the refusal does not name the file"),
    "MA69": ("agents/watcher_loop.py",
             [("        sealed = self._seal_without_decision(cdir, ctx)\n",
               "        sealed = (os.path.isfile(os.path.join(cdir, \"c13_result.json\"))\n"
               "                  and self._seal_without_decision(cdir, ctx))\n")],
             "G50", "R01: the check runs only while c13_result.json is there"),
    "MA70": ("agents/watcher_loop.py",
             [("        except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:\n"
               "            raise self._record_refused(",
               "        except (ValueError, KeyError, TypeError, AttributeError) as e:\n"
               "            raise self._record_refused(")],
             "G50", "R03: a ledger that may not be read is a crash, not a refusal"),
    "MA71": ("agents/watcher_loop.py",
             [("                if grown:\n", "                if grown > 0:\n")],
             "G50", "R06: a shorter receipts file is not noticed"),
    "MA72": ("agents/watcher_loop.py",
             [("        self._terminal(cdir, ctx, STOPPED, reason, seal=sc,\n"
               "                       audit_request_ref=self._audit_ref(cdir))\n",
               "        self._terminal(cdir, ctx, STOPPED, reason, seal=sc)\n")],
             "G50", "R07: cycle.json of the stop loses the audit link"),
    "MA73": ("agents/watcher_loop.py",
             [("Do not delete either file.", "Delete pre_seal.json and start again.")],
             "G50", "R08: the refusal tells a person to delete pre_seal.json"),
    # [ITEM27 s805a] read s802a: its faults F3, F4, F5
    "MA74": ("agents/watcher_loop.py",
             [("            if os.path.lexists(bad):\n", "            if os.path.isfile(bad):\n")],
             "G50", "F3: a pre_seal.json that is a folder or a dead link is taken as missing"),
    "MA75": ("agents/watcher_loop.py",
             [("        dec = self._read_or_refuse(cdir, \"decision.json\")\n",
               "        dec = (self._read_or_refuse(cdir, \"decision.json\")\n"
               "               if not Path(cdir, \"pending.json\").exists() else\n"
               "               read_json(os.path.join(cdir, \"decision.json\"))[0])\n")],
             "G50", "F4: a decision.json that may not be read is not noticed on a waiting day"),
    "MA76": ("agents/watcher_loop.py",
             [("        dec = self._read_or_refuse(cdir, \"decision.json\")\n",
               "        dec = (self._read_or_refuse(cdir, \"decision.json\")\n"
               "               if not Path(cdir, \"approval.json\").exists() else\n"
               "               read_json(os.path.join(cdir, \"decision.json\"))[0])\n")],
             "G51", "F5: one error reading decision.json is not noticed on an answered day"),
    # [ITEM27 s812a] the answer to Beta X-M1-ITEM27 R1, one fault for each point
    "MA77": ("agents/watcher_loop.py",
             [("        dec = self._read_or_refuse(cdir, \"decision.json\")\n",
               "        self._read_or_refuse(cdir, \"decision.json\")\n"
               "        dec, _ = read_json(os.path.join(cdir, \"decision.json\"))\n")],
             "G51", "finding 2: decision.json is read twice, and the second error counts as lost"),
    "MA78": ("agents/watcher_loop.py",
             [("        bnd = self._read_or_refuse(cdir, \"pre_seal.json\")\n        if st == A_RUNNING:\n",
               "        bnd, _ = read_json(os.path.join(cdir, \"pre_seal.json\"))\n        if st == A_RUNNING:\n")],
             "G51", "finding 2, answered day: an error reading pre_seal.json counts as missing"),
    "MA79": ("agents/watcher_loop.py",
             [("        except OSError as e:                    # before the terminal record (finding 4)\n"
               "            raise self._record_refused(cdir, p, e)\n",
               "        except OSError:\n            return None\n")],
             "G52", "finding 4: a stop is written without the audit that may not be read"),
    "MA80": ("agents/watcher_loop.py",
             [("Do not reject while the loop is stopped by a stop switch, or when",
               "Do not reject when")],
             "G53", "finding 3: the words do not say that a stopped loop is no time to reject"),
    "MA81": ("agents/watcher_loop.py",
             [("        elif lineno > after if after is not None else same_target: ",
               "        elif after is not None and lineno > after: ")],
             "G54", "Q1: both records gone, a seal of another version is not looked for"),
    # [ITEM27 s819a] limits 35 to 37, at least one fault for each
    "MA82": ("agents/watcher_loop.py",
             [("        if strict and isinstance(e, OSError)", "        if False and isinstance(e, OSError)")],
             "G55", "limit 35: an error reading c13_result.json counts as an unreadable result"),
    "MA83": ("agents/watcher_loop.py",
             [("            if e.code == \"CYCLE_RECORD_UNREADABLE\":\n                raise\n"
               "            self._terminal(cdir, ctx, STOPPED, e.code, detail=e.detail)\n            return 1\n",
               "            self._terminal(cdir, ctx, STOPPED, e.code, detail=e.detail)\n            return 1\n")],
             "G55", "limit 35: the refusal is caught and written as a stop"),
    "MA84": ("agents/watcher_loop.py",
             [("                if e.code == \"CYCLE_RECORD_UNREADABLE\":\n                    raise\n", "")],
             "G55", "limit 35: the same on a waiting day"),
    "MA85": ("agents/watcher_loop.py",
             [("            if e.code == \"CYCLE_RECORD_UNREADABLE\":\n                raise\n"
               "            self._approval_refusal(", "            self._approval_refusal(")],
             "G55", "limit 35: the commands write a refusal line and cut the text"),
    "MA86": ("agents/watcher_loop.py",
             [("        res = self._read_or_refuse(cdir, \"c13_result.json\")\n",
               "        res, _ = read_json(os.path.join(cdir, \"c13_result.json\"))\n")],
             "G55", "limit 35: without a decision yet, the error counts as no result"),
    "MA87": ("agents/watcher_loop.py",
             [("            res, res_sha = self._c13_or_refuse(cdir)\n",
               "            res, res_sha = read_owned_json(rp)\n")],
             "G55", "limit 35: the error at the decision itself is written as a stop"),
    "MA88": ("agents/watcher_loop.py",
             [("        bnd = self._read_or_refuse(cdir, \"pre_seal.json\")\n        sc = seal_class(",
               "        bnd, _ = read_json(os.path.join(cdir, \"pre_seal.json\"))\n        sc = seal_class(")],
             "G56", "limit 36: an error reading pre_seal.json counts as missing"),
    "MA89": ("agents/watcher_loop.py",
             [("        elif lineno > after if after is not None else same_target: ",
               "        elif after is not None and lineno > after: ")],
             "G56", "limit 36: without pre_seal.json a seal of another version is not looked for"),
    "MA90": ("agents/watcher_loop.py",
             [("        dec = self._read_or_refuse(cdir, \"decision.json\")\n"
               "        if self._decision_refused(cdir, ctx, dec):         # attack s26e R1 (resume 'run', reject)\n",
               "        dec, _ = read_json(os.path.join(cdir, \"decision.json\"))\n"
               "        if self._decision_refused(cdir, ctx, dec):         # attack s26e R1 (resume 'run', reject)\n")],
             "G57", "limit 37: the second read just before Step 6 counts an error as no decision"),
    "MA91": ("agents/watcher_loop.py",
             [("        dec = self._read_or_refuse(cdir, \"decision.json\")\n"
               "        if self._decision_refused(cdir, ctx, dec):         # attack s26e R1 (resume 'pending')\n",
               "        dec, _ = read_json(os.path.join(cdir, \"decision.json\"))\n"
               "        if self._decision_refused(cdir, ctx, dec):         # attack s26e R1 (resume 'pending')\n")],
             "G57", "limit 37: the same before pending.json"),
}


class Missing(Exception):
    pass


class SimKill(BaseException):
    """A simulated process death inside a fake step (not caught by the loop's handlers)."""


def check(cond, tag, msg=""):
    if not cond:
        raise AssertionError(f"[{tag}] {msg}")


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def _load_from_source(rel, modname):
    path = CODE / rel
    if not path.is_file():
        raise Missing(f"{path} does not exist")
    src = path.read_text(encoding="utf-8")
    m = MUTANTS.get(MUTANT)
    if m and m[0] == rel:
        for old, new in m[1]:
            if old in src:
                MUT_HITS["n"] += 1
                src = src.replace(old, new, 1)
    mod = types.ModuleType(modname)
    mod.__file__ = str(path)
    sys.modules[modname] = mod
    exec(compile(src, str(path) + ("@mutant" if m and m[0] == rel else ""), "exec"), mod.__dict__)
    return mod


_MODS = {}


def WL():
    if "wl" not in _MODS:
        __import__("agents")
        _MODS["wl"] = _load_from_source("agents/watcher_loop.py", "agents.watcher_loop")
        sys.modules["agents"].watcher_loop = _MODS["wl"]
    return _MODS["wl"]


def WA():
    if "wa" not in _MODS:
        try:
            WL()
        except Missing:
            pass                 # base code: WATCHER without the loop module (red-on-old runs)
        _MODS["wa"] = _load_from_source("agents/watcher_agent.py", "agents.watcher_agent")
    return _MODS["wa"]


def PC():
    import pool_contract
    return pool_contract


# ===================================================================== fixture =============
START = ("2001-03-01", "midday")


def make_rows(n, seed=7):
    rng = random.Random(seed)
    k, out = START, []
    for _ in range(n):
        out.append({"date": k[0], "session": k[1], "draw": rng.randrange(1000)})
        k = PC().next_draw_key(k)
    return out


def _stamp(t=None):
    t = t if t is not None else time.time()
    return time.strftime("%Y%m%dT%H%M%S", time.gmtime(t)) + f"{int((t % 1) * 1e6):06d}"


def publish(pubdir, rows, predecessor=None, lineage="wl-lane-a", t=None):
    pubdir.mkdir(parents=True, exist_ok=True)
    body = json.dumps(rows).encode()
    sha = sha256_bytes(body)
    t = t if t is not None else time.time()
    vid = f"daily3-{_stamp(t)}Z-{sha[:12]}"
    (pubdir / f"{vid}.json").write_bytes(body)
    ptr = {"manifest_schema_version": 1, "version_id": vid, "filename": f"{vid}.json",
           "sha256": sha, "size_bytes": len(body), "record_count": len(rows),
           "published_utc": utc_iso(t),
           "dataset_lineage_id": lineage, "predecessor_sha256": predecessor,
           "first_draw": {"date": rows[0]["date"], "session": rows[0]["session"]},
           "last_draw": {"date": rows[-1]["date"], "session": rows[-1]["session"]}}
    tmp = pubdir / ".ptr.tmp"
    tmp.write_text(json.dumps(ptr, indent=2))
    os.replace(tmp, pubdir / "daily3_current.json")
    return sha, vid


def utc_iso(t):
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(t)) + f".{int((t % 1) * 1e6):06d}Z"


def make_checkpoint(ws_root, rows_n=30, tag="a"):
    d = ws_root / "ckpt" / tag
    (d / "models").mkdir(parents=True, exist_ok=True)
    scored = [{"seed": 1000 + i, "features": {"f": i}} for i in range(rows_n)]
    sp = d / "survivors_with_scores.json"
    sp.write_text(json.dumps(scored))
    ssha = sha256_bytes(sp.read_bytes())
    side = {"data_context": {"training_input": {"schema": "tfm.step5.training_input.v1",
                                                 "file": sp.name, "file_sha256": ssha,
                                                 "rows": rows_n}}}
    sd = d / "models" / "best_model.meta.json"
    sd.write_text(json.dumps(side))
    mp = d / "models" / "best_model.cbm"
    mp.write_bytes(b"synthetic-model-" + tag.encode())
    ck = {"schema": WL().SCHEMA_CHECKPOINT, "origin": "imported", "cycle_id": None,
          "scored": {"path": str(sp), "sha256": ssha, "rows": rows_n},
          "sidecar": {"path": str(sd), "sha256": sha256_bytes(sd.read_bytes())},
          "model": {"path": str(mp), "sha256": sha256_bytes(mp.read_bytes())}}
    (ws_root / "loop_runs").mkdir(exist_ok=True)
    (ws_root / "loop_runs" / "training_checkpoint.json").write_text(json.dumps(ck, indent=2))
    return ck


def make_ws(name, n_rows=40, checkpoint=True, stream_id=None):
    root = (WORK / name).resolve()
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    pub, led = root / "pub", root / "ledger"
    led.mkdir()
    rows = make_rows(n_rows + 6)
    sha, vid = publish(pub, rows[:n_rows], t=time.time() - 3600)
    marker = {"schema": WL().SCHEMA_WORKSPACE, "mode": "replay", "workspace": str(root),
              "stream": {"stream_id": stream_id or f"stream-{name}",
                         "watch_pointer": str(pub / "daily3_current.json"),
                         "ledger_dir": str(led)},
              # [ITEM6 fix N4] the explicit local-only set make_loop_workspace.py writes (default)
              "execution_set_nodes": "localhost"}
    (root / "loop_workspace.json").write_text(json.dumps(marker, indent=2))
    (root / "agent_manifests").mkdir()
    shutil.copy(CODE / "agent_manifests" / "prediction.json", root / "agent_manifests")
    # [ITEM6 fix N5] Step 5's manifest with diagnostics_level declared (the owner fragment's value),
    # as make_loop_workspace.py --manifest-fragments makes it
    rman = json.loads((CODE / "agent_manifests" / "reinforcement.json").read_text())
    rman.setdefault("default_params", {}).setdefault("diagnostics_level", "full")
    (root / "agent_manifests" / "reinforcement.json").write_text(json.dumps(rman, indent=2))
    # [ITEM6 fix N-a] Step 1's manifest declaring execution_set_nodes (null), as
    # scripts/make_loop_workspace.py create does (_merge_default_params, STEP1_MANIFEST)
    wman = json.loads((CODE / "agent_manifests" / "window_optimizer.json").read_text())
    wman.setdefault("default_params", {}).setdefault("execution_set_nodes", None)
    (root / "agent_manifests" / "window_optimizer.json").write_text(json.dumps(wman, indent=2))
    if checkpoint:
        make_checkpoint(root)
    return {"root": root, "pub": pub, "led": led, "rows": rows, "n": n_rows, "sha": sha,
            "vid": vid}


def publish_next(f, known_first=True, gap=False):
    """Publish the successor version holding one more draw. known_first: write the outcome-known
    line for the new target before the publication (K1, K5 in order)."""
    prev_sha = sha256_bytes((f["pub"] / json.load(open(f["pub"] / "daily3_current.json"))
                             ["filename"]).read_bytes())
    f["n"] += 2 if gap else 1
    rows = f["rows"][:f["n"]]
    k = (rows[-1]["date"], rows[-1]["session"])
    now = time.time()
    if known_first:
        PC().append_outcome_known(str(f["led"] / "outcome_known.jsonl"), [k], utc_iso(now),
                                  source="wl-selftest", run_id="wl")
        time.sleep(0.01)
        f["sha"], f["vid"] = publish(f["pub"], rows, predecessor=prev_sha, t=now + 1.0)
    else:
        f["sha"], f["vid"] = publish(f["pub"], rows, predecessor=prev_sha, t=now)
        time.sleep(0.01)
        PC().append_outcome_known(str(f["led"] / "outcome_known.jsonl"), [k], utc_iso(now + 5.0),
                                  source="wl-selftest", run_id="wl")
    return f


class Cfg:
    def __init__(self, root):
        self.force_steps = set()
        self.halt_file = str(root / "HALT")
        self.progress_file = "/nonexistent/unset"


class FakeWatcher:
    """run_step(step, params, _loop=hook). Step 6 seals through pool_contract.append_sealed and
    journals a real child through the hook. Modes per step in self.modes."""

    def __init__(self, root, modes=None):
        self.config = Cfg(root)
        self.root = root
        self.modes = dict(modes or {})
        self.calls = []

    def run_step(self, step, params, _loop=None):
        self.calls.append((step, dict(params)))
        mode = self.modes.get(step, "ok")
        argv = ["python3", f"step{step}.py"]
        for k, v in params.items():
            if isinstance(v, list) and _loop is not None and k in _loop.list_keys:
                argv += [f"--{k.replace('_', '-')}"] + [str(int(x)) for x in v]
            else:
                argv += [f"--{k.replace('_', '-')}", str(v)]
        sleep_s = "0"
        if isinstance(mode, str) and mode.startswith("sleep:"):
            sleep_s, mode = mode.split(":")[1], "ok"
        key = _loop.intent(step, argv) if _loop is not None else None
        if mode == "intent_only":
            raise SimKill("killed between intent and pid")
        p = subprocess.Popen(["sleep", sleep_s], start_new_session=True)
        if _loop is not None:
            _loop.started(key, p.pid)
        rc = p.wait()
        if step == 5:
            self._step5()
        rc = 0
        if step == 6:
            rc = self._step6(params, mode)
        if _loop is not None:
            _loop.ended(key, rc)
        return {"success": rc == 0, "return_code": rc} if rc else {"success": True}

    def _step5(self):
        sp = self.root / "survivors_with_scores.json"
        sp.write_text(json.dumps([{"seed": 5000 + i, "features": {"g": i}} for i in range(25)]))
        md = self.root / "models" / "reinforcement"
        md.mkdir(parents=True, exist_ok=True)
        (md / "best_model.meta.json").write_text(json.dumps({"data_context": {"training_input": {
            "schema": "tfm.step5.training_input.v1", "file": sp.name,
            "file_sha256": sha256_bytes(sp.read_bytes()), "rows": 25}}}))
        (md / "best_model.cbm").write_bytes(b"retrained")

    def _records(self, params, abstain=False, sha_override=None):
        P = PC()
        hist = params["lottery_history"]
        rows = P.load_rows(hist)
        dsha = sha_override or P.sha256_file(hist)
        vid = Path(hist).name[:-5]
        side = Path(params["models_dir"]) / "best_model.meta.json"
        w2 = {"training_input_binding": {"scored_file_sha256": P.sha256_file(params["survivors_scored"])},
              "sidecar_sha256": P.sha256_file(side)}
        recs = []
        for k in params["seal_k"]:
            pool = [(i * 37 + 7) % 1000 for i in range(k)]
            recs.append(P.build_pool_record(
                arm_id=f"step6_k{k}", settings={"selftest": "wl"}, dataset_sha256=dsha,
                history_rows=rows, target_date=params["target_date"],
                target_session=params["target_session"], pool=[] if abstain else pool,
                abstain=abstain, abstain_reason="signal_gate" if abstain else None,
                k_requested=k, dataset_version_id=vid, extra={"w2_input": w2}))
        return recs

    def _step6(self, params, mode):
        P = PC()
        led = params["seal_pool_ledger"]
        if mode == "fail":
            return 1
        if mode in ("ok", "ok_then_kill"):
            P.append_sealed(led, self._records(params))
            if mode == "ok_then_kill":
                raise SimKill("after seal, before cycle.json")
            return 0
        if mode in ("abstain", "abstain_then_kill"):
            P.append_sealed(led, self._records(params, abstain=True))
            if mode == "abstain_then_kill":
                raise SimKill("after abstained seal")
            return 3
        if mode == "foreign":
            P.append_sealed(led, self._records(params, sha_override="f" * 64))
            return 0
        lines = [json.dumps(r, sort_keys=True, separators=(",", ":")).encode() for r in
                 self._records(params)]
        with open(led, "ab") as f:
            if mode == "cut_inside_first_row":
                f.write(lines[0][:len(lines[0]) // 2])
            elif mode == "cut_before_newline":
                f.write(lines[0])
            elif mode in ("ledger_no_receipts", "some_receipts"):
                f.write(b"".join(x + b"\n" for x in lines))
            f.flush()
            os.fsync(f.fileno())
        if mode == "some_receipts":
            n0 = 0
            P.append_records(P.receipts_path(led), [{
                "schema": P.SCHEMA_SEAL_RECEIPT, "ledger_line": n0 + 1,
                "line_sha256": sha256_bytes(lines[0]), "record_sha256": None,
                "durable_utc": P.utc_now_z()}])
        raise SimKill(mode)


C13_STUB = [PY, "-u", THIS, "--c13-stub"]


class Env:
    """Set stub environment variables for one block."""

    def __init__(self, **kw):
        self.kw = {k: (json.dumps(v) if not isinstance(v, str) else v) for k, v in kw.items()}

    def __enter__(self):
        self.old = {k: os.environ.get(k) for k in self.kw}
        os.environ.update(self.kw)

    def __exit__(self, *a):
        for k, v in self.old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def runner(f, watcher=None, **kw):
    W = WL()
    ws = W.load_workspace(str(f["root"]))
    kw.setdefault("primary_k", 20)
    kw.setdefault("c13_cmd", C13_STUB)
    kw.setdefault("out", lambda *_a: None)
    return W.LoopRunner(watcher or FakeWatcher(f["root"]), ws, **kw)


def run_loop(f, watcher=None, args=(), **kw):
    """In-process --loop; returns (rc or refusal code, watcher). SimKill is returned as 'KILLED'."""
    cwd = os.getcwd()
    os.chdir(f["root"])
    w = watcher or FakeWatcher(f["root"])
    try:
        return runner(f, w, **kw).run(*args), w
    except WL().LoopRefusal as e:
        return e.code, w
    except SimKill:
        return "KILLED", w
    except Exception as e:  # noqa: BLE001 — an unexpected crash is a result the gate judges
        return f"EXC:{type(e).__name__}:{str(e)[:120]}", w
    finally:
        os.chdir(cwd)


def cycles(f):
    d = f["root"] / "loop_runs"
    return sorted(p for p in d.iterdir() if p.is_dir() and p.name.startswith("cyc_")) if d.is_dir() else []


def jread(p):
    return json.loads(Path(p).read_text())


def last_cycle(f):
    cs = cycles(f)
    return cs[-1] if cs else None


def cycle_state(f):
    c = last_cycle(f)
    return jread(c / "cycle.json") if c and (c / "cycle.json").is_file() else None


def tree_hash(root, exclude=()):
    h = hashlib.sha256()
    for p in sorted(Path(root).rglob("*")):
        if p.is_file() and not any(x in str(p) for x in exclude):
            h.update(str(p.relative_to(root)).encode() + b"\0" + p.read_bytes())
    return h.hexdigest()


def c13_intents(cdir):
    return [o for o in WL().read_jsonl(cdir / "children.jsonl")
            if o.get("event") == "intent" and o.get("kind") == "c13"]


def child_loop(f, spec, env_extra=None):
    """Start --loop-child in a separate process (own session); returns the Popen."""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    env.update(env_extra or {})
    spec = dict(spec, root=str(f["root"]))
    return subprocess.Popen([PY, "-u", THIS, "--loop-child", json.dumps(spec)], env=env,
                            cwd=str(f["root"]), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            start_new_session=True)


def wait_for(cond, timeout=60.0, step=0.05):
    t = time.time()
    while time.time() - t < timeout:
        if cond():
            return True
        time.sleep(step)
    return False


def kill_group(pid):
    try:
        os.killpg(pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def journal_pids(cdir, kind=None, step=None):
    out = []
    for e in WL().child_states(cdir / "children.jsonl").values():
        if (kind is None or e.get("kind") == kind) and (step is None or e.get("step") == step) \
                and e.get("pid"):
            out.append(e["pid"])
    return out


def stub_pids(root):
    """Grade-stub processes whose cwd is the workspace, found in /proc (not from the journal)."""
    out = []
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        try:
            cmd = (d / "cmdline").read_bytes()
            cwd = os.readlink(str(d / "cwd"))
        except OSError:
            continue
        if b"--c13-stub" in cmd and os.path.realpath(cwd) == str(root):
            out.append(int(d.name))
    return out


def fixture_file(f, steps, request_id="req-1", graded=None):
    g = graded or {"date": f["rows"][f["n"] - 1]["date"], "session": f["rows"][f["n"] - 1]["session"]}
    p = f["root"] / "fixture.json"
    p.write_text(json.dumps({"schema": WL().SCHEMA_FIXTURE, "requests": [
        {"request_id": request_id, "graded_draw": g, "steps": steps}]}))
    return str(p)


def approve(f, cycle_id, request_id, watcher=None):
    cwd = os.getcwd()
    os.chdir(f["root"])
    try:
        r = runner(f, watcher or FakeWatcher(f["root"]))
        return r.approve(cycle_id, request_id)
    except WL().LoopRefusal as e:
        return e.code
    except SimKill:
        return "KILLED"
    finally:
        os.chdir(cwd)


def reject(f, cycle_id, request_id):
    cwd = os.getcwd()
    os.chdir(f["root"])
    try:
        return runner(f).reject(cycle_id, request_id, "selftest")
    except WL().LoopRefusal as e:
        return e.code
    finally:
        os.chdir(cwd)


# ===================================================================== gates =============
def g01_claim_fixed_path():
    """R3 Q1 / L44: differing --loop-runs-dir in one workspace cannot take two claims."""
    f = make_ws("g01")
    other = f["root"] / "other_runs"
    holder = child_loop(f, {"mode": "hold_claim", "runs_dir": None, "seconds": 30})
    try:
        check(wait_for(lambda: (f["root"] / "HOLDING").exists() or holder.poll() is not None, 30),
              "G01", "holder did not start")
        if holder.poll() is not None:
            check(False, "G01", f"holder exited: {holder.stdout.read()[-400:]}")
        before = tree_hash(f["root"], exclude=(".loop_workspace.claim", "HOLDING"))
        rc, w = run_loop(f, args=(None, None, str(other)))
        check(rc == "WORKSPACE_BUSY", "G01", f"second start with another runs dir: {rc}")
        check(tree_hash(f["root"], exclude=(".loop_workspace.claim", "HOLDING")) == before, "G01",
              "the refused start wrote something")
    finally:
        kill_group(holder.pid)
        holder.wait()
    rc, _ = run_loop(f, args=(None, None, str(other)))
    check(rc == "RUNS_DIR_NOT_CANONICAL", "G01", f"a non-canonical runs dir: {rc}")
    return "claim fixed; runs dir checked"


def g02_claim_not_inherited():
    """L44: a child the holder started does not hold the claim after the holder exits."""
    f = make_ws("g02")
    p = child_loop(f, {"mode": "loop"}, {"STUB_SLEEP_BEFORE": "30"})
    try:
        check(wait_for(lambda: last_cycle(f) is not None and bool(journal_pids(last_cycle(f), "c13")), 60),
              "G02", "grade child did not start")
        os.kill(p.pid, signal.SIGKILL)
        p.wait()
        c13 = journal_pids(last_cycle(f), "c13")[0]
        check(WL().pid_alive(c13, None), "G02", "grade child should still live")
        W = WL()
        ws = W.load_workspace(str(f["root"]))
        try:
            cl = W.WorkspaceClaim(ws).acquire("probe")
            cl.release()
            got = "ACQUIRED"
        except W.LoopRefusal as e:
            got = e.code
        check(got == "ACQUIRED", "G02", f"claim still held after the holder died (by its child): {got}")
    finally:
        for pid in journal_pids(last_cycle(f), "c13") if last_cycle(f) else []:
            kill_group(pid)
        kill_group(p.pid)
    return "child does not hold the claim"


def g03_c13_child_journaled():
    """R3 Q1 / L43 extended: kill the parent during grading; a restart while the grade child
    lives starts no second grader and changes no record."""
    f = make_ws("g03")
    p = child_loop(f, {"mode": "loop"}, {"STUB_SLEEP_BEFORE": "40"})
    c13 = None
    try:
        check(wait_for(lambda: bool(stub_pids(f["root"])), 60), "G03", "grade child did not start")
        time.sleep(0.3)
        os.kill(p.pid, signal.SIGKILL)
        p.wait()
        cdir = last_cycle(f)
        c13 = stub_pids(f["root"])[0]
        before = tree_hash(f["root"], exclude=(".loop_workspace.claim", "refusals.jsonl"))
        rc, w = run_loop(f)
        check(rc == "CHILD_STILL_RUNNING", "G03", f"restart while the grade child lives: {rc}")
        check(len(c13_intents(cdir)) == 1, "G03", f"a second grader was started: {len(c13_intents(cdir))}")
        check(tree_hash(f["root"], exclude=(".loop_workspace.claim", "refusals.jsonl")) == before,
              "G03", "the refused restart changed a record")
        kill_group(c13)
        check(wait_for(lambda: not WL().pid_alive(c13, None), 10), "G03", "child did not die")
        rc2, w2 = run_loop(f)
        check(rc2 == 0 and cycle_state(f)["state"] == "COMPLETE", "G03",
              f"after the child died (no grade durable) the cycle re-grades and completes: {rc2} "
              f"{cycle_state(f)}")
    finally:
        if c13:
            kill_group(c13)
        kill_group(p.pid)
    return "grade child journaled"


def g04_grade_call_recovery_none():
    """R3 Q1: a durable grade with expected_seal none (genesis) is found by pinned version, due
    target and primary arm: STOPPED grade_without_decision, Chapter 13 not re-run."""
    f = make_ws("g04")
    p = child_loop(f, {"mode": "loop"}, {"STUB_SLEEP_AFTER_GRADE": "40"})
    c13 = None
    try:
        gp = f["led"] / "pool_grades.jsonl"
        check(wait_for(lambda: gp.is_file() and gp.stat().st_size > 0, 60), "G04", "no grade written")
        cdir = last_cycle(f)
        c13 = journal_pids(cdir, "c13")[0]
        os.kill(p.pid, signal.SIGKILL)
        kill_group(c13)
        p.wait()
        check(wait_for(lambda: not WL().pid_alive(c13, None), 10), "G04", "child did not die")
        check(not (cdir / "c13_result.json").exists(), "G04", "fixture: the result must be absent")
        rc, w = run_loop(f)
        cy = cycle_state(f)
        check(cy and cy["state"] == "STOPPED" and cy["reason"] == "grade_without_decision", "G04",
              f"expected STOPPED grade_without_decision, got {rc} {cy and (cy['state'], cy['reason'])}")
        check(len(c13_intents(cdir)) == 1, "G04", "Chapter 13 was re-run")
        check(cy["due_grade"][0]["state"] == "ERROR_MISSING", "G04", f"durable grade kept: {cy['due_grade']}")
    finally:
        if c13:
            kill_group(c13)
        kill_group(p.pid)
    return "grade_without_decision on kind none"


def _waiting(f, steps, request_id="req-1"):
    fx = fixture_file(f, steps, request_id)
    rc, w = run_loop(f, fixture=fx)
    cdir = last_cycle(f)
    check(rc == 0 and (cdir / "pending.json").is_file(), "FIX", f"fixture cycle not waiting: {rc}")
    return cdir, fx


def g05_approval_precedence():
    """R3 Q1: an approval RUNNING with a dead process and a durable seal is reconciled through the
    approval route (INTERRUPTED, cooldown written when Step 5 had finished), not a generic row."""
    f = make_ws("g05")
    cdir, fx = _waiting(f, [5, 6])
    p = child_loop(f, {"mode": "approve", "cycle": cdir.name, "request_id": "req-1",
                       "modes": {"6": "ok_then_kill"}})
    out = p.communicate(timeout=120)[0].decode(errors="replace")
    ap = jread(cdir / "approval.json")
    check(ap["state"] == "RUNNING", "G05", f"fixture: approval should be left RUNNING: {ap['state']} {out[-300:]}")
    check(not (f["root"] / ".chapter13_cooldown_state.json").exists(), "G05", "fixture: no cooldown yet")
    rc, w = run_loop(f, fixture=fx)
    check((cdir / "cycle.json").is_file(), "G05", f"no terminal cycle record after the restart: {rc}")
    ap = jread(cdir / "approval.json")
    cy = jread(cdir / "cycle.json")
    check(ap["state"] == "INTERRUPTED", "G05", f"approval record: {ap['state']}")
    check(cy["state"] == "COMPLETE_RECOVERED" and cy.get("approval") == "INTERRUPTED", "G05",
          f"cycle: {cy['state']} approval={cy.get('approval')}")
    check(ap.get("cooldown") == "recorded_by_recovery", "G05", f"cooldown disposition {ap.get('cooldown')}")
    cd = jread(f["root"] / ".chapter13_cooldown_state.json")
    check(cd["runs_since_retrain"] == 0 and cd["last_retrain_at"], "G05", f"cooldown {cd}")
    check(not any(c[0] == 6 for c in w.calls), "G05", "Step 6 re-run on recovery")
    return "INTERRUPTED + cooldown + COMPLETE_RECOVERED"


def g06_abstain_refs():
    """R3 Q1 / L31(f): COMPLETE_ABSTAINED_RECOVERED and abstain refs kept on the plain, rejected
    and interrupted routes; the next cycle accepts the ABSTAINED grade."""
    f = make_ws("g06")
    rc, w = run_loop(f, FakeWatcher(f["root"], {6: "abstain_then_kill"}))
    check(rc == "KILLED", "G06", f"fixture: {rc}")
    rc, w = run_loop(f)
    cy = cycle_state(f)
    check(cy["state"] == "COMPLETE_ABSTAINED_RECOVERED", "G06", f"plain route: {cy['state']}")
    check(cy["hand_on"]["kind"] == "abstain" and cy["seal_refs"]["step6_k20"]["kind"] == "abstain",
          "G06", f"refs {cy['hand_on']}")
    check(not w.calls, "G06", "Step 6 re-run")
    publish_next(f)
    rc, w = run_loop(f)
    cy2 = cycle_state(f)
    check(rc == 0 and cy2["state"] == "COMPLETE" and cy2["due_grade"]["state"] == "ABSTAINED", "G06",
          f"next cycle on an abstain seal: {rc} {cy2['state']} {cy2.get('due_grade')} {cy2.get('detail')}")
    # rejected route
    g = make_ws("g06r")
    cdir, fx = _waiting(g, [5, 6])
    check(reject(g, cdir.name, "req-1") == 0, "G06", "reject")
    rc, w = run_loop(g, FakeWatcher(g["root"], {6: "abstain_then_kill"}), fixture=fx)
    check(rc == "KILLED", "G06", f"rejected [6] fixture: {rc}")
    rc, w = run_loop(g, fixture=fx)
    cy = jread(cdir / "cycle.json")
    check(cy["state"] == "COMPLETE_ABSTAINED_RECOVERED" and cy["approval"] == "REJECTED", "G06",
          f"rejected route: {cy['state']} {cy.get('approval')}")
    check(cy["hand_on"]["kind"] == "abstain", "G06", "rejected route abstain ref")
    return "abstain kept on plain and rejected routes"


def g07_stopped_disposition():
    """R3 Q1: a durable STOPPED stops every later start; nothing is written."""
    f = make_ws("g07")
    with Env(STUB_OUTCOME="error"):
        rc, _ = run_loop(f)
    check(rc == 1 and cycle_state(f)["state"] == "STOPPED", "G07", f"fixture: {rc}")
    n = len(cycles(f))
    before = tree_hash(f["root"], exclude=(".loop_workspace.claim",))
    rc, w = run_loop(f)
    check(rc == "LATEST_CYCLE_STOPPED", "G07", f"start after STOPPED: {rc}")
    check(len(cycles(f)) == n and tree_hash(f["root"], exclude=(".loop_workspace.claim",)) == before,
          "G07", "a start after STOPPED wrote something")
    return "STOPPED blocks"


class KillBeforeDecide:
    pass


def g08_fixture_pinned():
    """R3 Q1 / L45(a): the cut after c13_result.json reproduces the same decision from the fixture
    copy pinned before grading, even when the source fixture changed."""
    f = make_ws("g08")
    fx = fixture_file(f, [6], "req-pin")
    W = WL()
    orig = W.LoopRunner.check_and_decide

    def boom(self, cdir, ctx):
        raise SimKill("after c13_result, before decision")
    W.LoopRunner.check_and_decide = boom
    try:
        rc, _ = run_loop(f, fixture=fx)
    finally:
        W.LoopRunner.check_and_decide = orig
    cdir = last_cycle(f)
    check(rc == "KILLED" and (cdir / "c13_result.json").is_file() and not (cdir / "decision.json").exists(),
          "G08", f"fixture cut: {rc}")
    Path(fx).write_text(json.dumps({"schema": W.SCHEMA_FIXTURE, "requests": []}))
    rc, w = run_loop(f, fixture=fx)
    dec = jread(cdir / "decision.json")
    check(dec["needs_approval"] is True and dec["request_id"] == "req-pin" and dec["steps"] == [6],
          "G08", f"decision after the cut: {dec['needs_approval']} {dec['request_id']} {dec['steps']}")
    check(len(c13_intents(cdir)) == 1, "G08", "Chapter 13 re-run")
    return "decision from the pinned fixture"


def g09_genesis_exact_missing():
    """R3 Q2 / L42: a genuinely fresh ledger, the real grader: exactly ERROR_MISSING for the
    pinned identity, due target and primary arm is accepted; other states stay terminal."""
    f = make_ws("g09")
    check(not (f["led"] / "sealed_pools.jsonl").exists(), "G09", "fixture: ledger must be fresh")
    rc, w = run_loop(f)
    cy = cycle_state(f)
    check(rc == 0 and cy["state"] == "COMPLETE", "G09", f"genesis: {rc} {cy and (cy['state'], cy['reason'], cy.get('detail'))}")
    check(cy["due_grade"]["state"] == "ERROR_MISSING" and cy["due_grade"]["arm_id"] == "step6_k20", "G09",
          f"due grade kept: {cy['due_grade']}")
    check(cy["hand_on"]["kind"] == "record", "G09", "hand-on")
    for name, ov in (("g09b", {"state": "ERROR_MALFORMED", "reason": "synthetic other error"}),
                     ("g09c", {"newly_written": False}), ("g09d", {"arm_id": "step6_k10"})):
        g = make_ws(name)
        with Env(STUB_DUE_OVERRIDE=ov):
            rc, w = run_loop(g)
        cy = cycle_state(g)
        check(rc == 1 and cy["state"] == "STOPPED" and cy["reason"] == "grade_not_counted", "G09",
              f"{ov}: {rc} {cy and (cy['state'], cy['reason'])}")
        check(cy["due_grade"] and all(cy["due_grade"].get(k) == v for k, v in ov.items()), "G09",
              f"actual state kept verbatim: {cy['due_grade']}")
        check(not w.calls, "G09", "Step 6 ran")
    return "genesis exact"


def _two_cycles(name, known_first=True, cycle2_env=None, tag="G10"):
    f = make_ws(name)
    rc, w = run_loop(f)
    check(rc == 0 and cycle_state(f)["state"] == "COMPLETE", tag, f"cycle 1: {rc}")
    publish_next(f, known_first=known_first)
    with Env(**(cycle2_env or {})):
        rc, w = run_loop(f)
    return f, rc, w


def g10_selected_grade():
    """R3 Q2 / L33 / L24: the selected grade (Chapter 13's own result) binds to the expected seal."""
    f, rc, w = _two_cycles("g10")
    cy = cycle_state(f)
    check(rc == 0 and cy["state"] == "COMPLETE"
          and (cy.get("due_grade") or {}).get("state") in ("GRADED_HIT", "GRADED_MISS"),
          "G10", f"counted cycle 2: {rc} {cy['state']} {cy.get('reason')} {cy.get('due_grade')} {cy.get('detail')}")
    for name, env, reason in (("g10i", {"STUB_DUE_OVERRIDE": {"ledger_line": 999}}, "identity_mismatch"),
                              ("g10ii", {"STUB_IDENT_OVERRIDE": {"grading_version_id": "daily3-x"}}, "identity_mismatch"),
                              ("g10iii", {"STUB_CYCLE_ID": "cyc_other"}, "c13_result_binding")):
        g, rc, w = _two_cycles(name, cycle2_env=env)
        cy = cycle_state(g)
        check(rc == 1 and cy["reason"] == reason, "G10", f"{name}: {rc} {cy['state']} {cy['reason']}")
        check(not w.calls, "G10", f"{name}: Step 6 ran")
    g, rc, w = _two_cycles("g10k5", known_first=False)
    cy = cycle_state(g)
    dg = cy.get("due_grade") or {}
    check(rc == 1 and cy["reason"] == "grade_not_counted" and dg.get("state") == "ERROR_SEAL_UNPROVEN"
          and "intake order not shown" in (dg.get("reason") or ""), "G10",
          f"K5 order: {cy['reason']} {cy.get('due_grade')}")
    return "selected grade bound; K5 reason kept"


def g11_list_encoding_parser():
    """R3 Q2 / L17: with the seal_k manifest key installed, the loop's run_step emits
    --seal-k 20 50 and the real Step 6 parser accepts it; control: the old one-token encoding is
    refused by the parser (labelled control, not proof)."""
    WAm = WA()
    W = WL()
    tmp = (WORK / "g11").resolve()
    shutil.rmtree(tmp, ignore_errors=True)
    (tmp / "m").mkdir(parents=True)
    man = json.loads((CODE / "agent_manifests" / "prediction.json").read_text())
    for k in ("seal_pool_ledger", "target_date", "target_session", "seal_k", "survivor_source",
              "survivors_scored"):
        man["default_params"][k] = None
    (tmp / "m" / "prediction.json").write_text(json.dumps(man))
    cfgp = tmp / "cfg.json"
    cfgp.write_text(json.dumps({"prediction": {"pool_size": 50}}))
    for nm in ("hist.json", "scored.json"):
        (tmp / nm).write_text(json.dumps([{"date": "2001-01-01", "session": "midday", "draw": 1}]))
    params = {"config": str(cfgp), "lottery_history": str(tmp / "hist.json"),
              "seal_pool_ledger": str(tmp / "led.jsonl"), "target_date": "2001-01-01",
              "target_session": "evening", "seal_k": [20, 50], "survivor_source": "scored",
              "survivors_scored": str(tmp / "scored.json")}

    def cmd_for(loop):
        w = WAm.WatcherAgent.__new__(WAm.WatcherAgent)
        w.config = WAm.WatcherConfig(manifests_dir=str(tmp / "m"), use_llm=False, force_steps={6})
        got = {}
        w._ensure_execution_set = lambda p=None: None
        w._run_preflight_check = lambda s: (True, "")
        w._run_post_step_cleanup = lambda s: None
        w._find_results = lambda s: None

        def stream(cmd, step, t):
            got["cmd"] = list(cmd)
            return subprocess.CompletedProcess(cmd, 0, "", "")
        w._run_step_streaming = stream
        keys = WAm._P05_DATASET_PARAM_KEYS
        WAm._P05_DATASET_PARAM_KEYS = ()
        try:
            w.run_step(6, dict(params), _loop=loop)
        finally:
            WAm._P05_DATASET_PARAM_KEYS = keys
        return got["cmd"]

    hook = W.StepHook(W.ChildJournal(str(tmp / "children.jsonl")))
    c_loop = cmd_for(hook)
    check(W.argv_seal_k(c_loop) == ["20", "50"], "G11", f"loop argv seal_k: {W.argv_seal_k(c_loop)}")

    def parse(cmd):
        p = subprocess.run([PY, str(CODE / "prediction_generator.py")] + cmd[2:] + ["--dry-run"],
                           cwd=str(tmp), capture_output=True, text=True, timeout=300,
                           env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
        return p.returncode, (p.stderr or "")[-300:]
    rc, err = parse(c_loop)
    check(rc == 0, "G11", f"real Step 6 parser on the loop argv: rc {rc} {err}")
    c_old = cmd_for(None)
    check(W.argv_seal_k(c_old) == ["[20, 50]"], "G11", f"control argv: {W.argv_seal_k(c_old)}")
    rc0, err0 = parse(c_old)
    check(rc0 == 2 and "--seal-k" in err0, "G11", f"control: parser should refuse the one-token list: {rc0} {err0}")
    return "loop --seal-k 20 50 parsed; control refused"


def g12_receipt_cuts():
    """R3 Finding 2 / L31 (d)(e)(g)(h): cuts inside the first row, before its newline, after the
    ledger fsync and after some receipts: STOPPED partial_seal, lines listed, no retry."""
    out = []
    for mode in ("cut_inside_first_row", "cut_before_newline", "ledger_no_receipts", "some_receipts"):
        f = make_ws(f"g12_{mode}")
        seal_k = [10, 20] if mode == "some_receipts" else None
        rc, w = run_loop(f, FakeWatcher(f["root"], {6: mode}), seal_k=seal_k)
        check(rc == "KILLED", "G12", f"{mode}: fixture {rc}")
        rc, w = run_loop(f, seal_k=seal_k)
        cy = cycle_state(f)
        check(rc == 1 and cy["state"] == "STOPPED" and cy["reason"] == "partial_seal", "G12",
              f"{mode}: {rc} {cy and (cy['state'], cy['reason'])}")
        check(not w.calls, "G12", f"{mode}: Step 6 retried")
        check(cy["seal"]["class"] == "PARTIAL_SEAL", "G12", f"{mode}: class {cy['seal']['class']}")
        out.append(mode)
    return out


def g13_open_tail_before_seal():
    """R3 Finding 2: an open tail in the stream's ledger before the seal is classified (stop), not
    sealed over."""
    f = make_ws("g13")
    rc, w = run_loop(f)
    check(rc == 0, "G13", "cycle 1")
    with open(f["led"] / "sealed_pools.jsonl", "ab") as fh:
        fh.write(b'{"schema":"tfm.e2e.pool.v1","arm_')
    publish_next(f)
    rc, w = run_loop(f)
    cy = cycle_state(f)
    check(rc == 1 and cy["state"] == "STOPPED" and cy.get("failed", {}).get("rc") == "open_tail_before_seal",
          "G13", f"{rc} {cy and (cy['state'], cy['reason'], cy.get('failed'))}")
    check(not any(c[0] == 6 for c in w.calls), "G13", "Step 6 ran over an open tail")
    return "open tail stops before Step 6"


def g14_stream_binding():
    """R3 Finding 1 / K125 Q3: partial and fully crossed sets refused before any file changes."""
    A = make_ws("g14a")
    B = make_ws("g14b")
    rc, _ = run_loop(B)
    check(rc == 0, "G14", "stream B cycle")
    hb = tree_hash(B["root"], exclude=(".loop_workspace.claim",))
    cases = [("ledger", (None, str(B["led"]))), ("pointer", (str(B["pub"] / "daily3_current.json"), None)),
             ("both", (str(B["pub"] / "daily3_current.json"), str(B["led"])))]
    for name, args in cases:
        ha = tree_hash(A["root"], exclude=(".loop_workspace.claim",))
        rc, w = run_loop(A, args=args + (None,))
        check(rc == "STREAM_CROSSED", "G14", f"{name}: {rc}")
        check(tree_hash(A["root"], exclude=(".loop_workspace.claim",)) == ha and not cycles(A), "G14",
              f"{name}: A changed")
    shutil.copy(B["led"] / "loop_stream_binding.json", A["led"] / "loop_stream_binding.json")
    rc, w = run_loop(A)
    check(rc == "STREAM_CROSSED", "G14", f"binding of B in A's ledger dir: {rc}")
    (A["led"] / "loop_stream_binding.json").unlink()
    shutil.copy(B["led"] / "sealed_pools.jsonl", A["led"] / "sealed_pools.jsonl")
    rc, w = run_loop(A)
    check(rc == "STREAM_UNBOUND_LEDGER", "G14", f"foreign ledger: {rc}")
    check(not cycles(A), "G14", "A wrote a cycle")
    check(tree_hash(B["root"], exclude=(".loop_workspace.claim",)) == hb, "G14", "B changed")
    return "crossed sets refused"


def g15_audit_only():
    """Q3 loop side: audit-only flags on the grade call; a record-only request is not acted on;
    without the flags an actionable request stops the cycle; a pending request refuses the start."""
    f, rc, w = _two_cycles("g15", cycle2_env={"STUB_OUTCOME": "pending_approval", "STUB_AUDIT": "1"},
                           tag="G15")
    cdir = last_cycle(f)
    gc = jread(cdir / "grade_call.json")["argv"]
    check("--approval-requests" in gc and gc[gc.index("--approval-requests") + 1] == "audit_only"
          and "--audit-request-path" in gc, "G15", f"grade argv lacks audit-only flags: {gc[-8:]}")
    cy = cycle_state(f)
    check(rc == 0 and cy["state"] == "COMPLETE" and (cy.get("audit_request_ref") or {}).get("status") == "audit_only",
          "G15", f"record-only request: {rc} {cy['state']} {cy.get('reason')} {cy.get('detail')}")
    check(not (f["root"] / "pending_approval.json").exists(), "G15", "pending_approval.json exists")
    g, rc, w = _two_cycles("g15b", cycle2_env={"STUB_NO_AUDIT_FLAGS": "1", "STUB_OUTCOME": "pending_approval",
                                               "STUB_WRITE_PENDING": "1"}, tag="G15")
    cy = cycle_state(g)
    check(rc == 1 and cy["reason"] == "actionable_request_created", "G15",
          f"fallback: {rc} {cy and (cy['state'], cy['reason'])}")
    check(not w.calls, "G15", "Step 6 ran after an actionable request")
    h = make_ws("g15c")
    (h["root"] / "pending_approval.json").write_text(json.dumps({"status": "pending", "steps_to_run": [3]}))
    rc, w = run_loop(h)
    check(rc == "ACTIONABLE_REQUEST_PENDING" and not cycles(h), "G15", f"pending at start: {rc}")
    return "audit-only on; fallback stops; pending refuses"


def g16_result_checks():
    """L35: rc, missing, malformed, error, unknown and proposal outcomes stop before Step 6."""
    for name, env, reason in (("rc", {"STUB_RC": "1"}, "c13_rc"),
                              ("none", {"STUB_NO_RESULT": "1"}, "c13_result_malformed"),
                              ("garbage", {"STUB_RESULT_GARBAGE": "1"}, "c13_result_malformed"),
                              ("error", {"STUB_OUTCOME": "error"}, "c13_error"),
                              ("unknown", {"STUB_OUTCOME": "something_new"}, "c13_outcome_not_allowed"),
                              ("proposal", {"STUB_OUTCOME": "proposal_accepted"}, "c13_outcome_not_allowed")):
        f = make_ws(f"g16_{name}")
        with Env(**env):
            rc, w = run_loop(f)
        cy = cycle_state(f)
        check(rc == 1 and cy["reason"] == reason, "G16", f"{name}: {rc} {cy and cy['reason']}")
        check(not w.calls, "G16", f"{name}: Step 6 ran")
        gc = jread(last_cycle(f) / "grade_call.json")["argv"]
        check("--no-llm" in gc, "G16", "grade call without --no-llm")
    return "result checks"


def g17_step_child_outlives_parent():
    """L43: the approval process is killed while its step child lives: --loop and --approve-loop
    refuse CHILD_STILL_RUNNING and change nothing; after the child exits: INTERRUPTED; an intent
    with no pid: CHILD_UNKNOWN."""
    f = make_ws("g17")
    cdir, fx = _waiting(f, [6])
    p = child_loop(f, {"mode": "approve", "cycle": cdir.name, "request_id": "req-1",
                       "modes": {"6": "sleep:40"}})
    kid = None
    try:
        check(wait_for(lambda: bool(journal_pids(cdir, "step", 6)), 60), "G17", "step child did not start")
        kid = journal_pids(cdir, "step", 6)[0]
        os.kill(p.pid, signal.SIGKILL)
        p.wait()
        before = tree_hash(f["root"], exclude=(".loop_workspace.claim", "refusals.jsonl"))
        rc, w = run_loop(f, fixture=fx)
        check(rc == "CHILD_STILL_RUNNING", "G17", f"--loop while the child lives: {rc}")
        rc2 = approve(f, cdir.name, "req-1")
        check(rc2 == "CHILD_STILL_RUNNING", "G17", f"--approve-loop while the child lives: {rc2}")
        check(tree_hash(f["root"], exclude=(".loop_workspace.claim", "refusals.jsonl")) == before, "G17",
              "a record changed")
        kill_group(kid)
        check(wait_for(lambda: not WL().pid_alive(kid, None), 10), "G17", "child did not die")
        rc, w = run_loop(f, fixture=fx)
        check(jread(cdir / "approval.json")["state"] == "INTERRUPTED", "G17", "INTERRUPTED not written")
        cy = jread(cdir / "cycle.json")
        check(cy["state"] == "STOPPED" and cy["reason"] == "interrupted", "G17", f"{cy['state']} {cy['reason']}")
    finally:
        if kid:
            kill_group(kid)
        kill_group(p.pid)
    g = make_ws("g17u")
    gdir, gfx = _waiting(g, [6])
    rc = approve(g, gdir.name, "req-1", FakeWatcher(g["root"], {6: "intent_only"}))
    check(rc == "KILLED", "G17", f"fixture: {rc}")
    rc, w = run_loop(g, fixture=gfx)
    check(rc == "CHILD_UNKNOWN", "G17", f"intent without pid: {rc}")
    return "child liveness"


def g18_approval_binding():
    """L30 / L37 / L46: a request that does not bind is refused with nothing run; a moved pointer
    gives APPROVAL_STALE, and the next cycle accepts the expected absence and seals D+2."""
    f = make_ws("g18")
    cdir, fx = _waiting(f, [6])
    W = WL()
    rc = approve(f, cdir.name, "req-WRONG")
    check(rc == "BINDING_MISMATCH" and not (cdir / "approval.json").exists(), "G18", f"wrong request id: {rc}")
    check((cdir / "approval_refusals.jsonl").is_file(), "G18", "no refusal line")
    pend = jread(cdir / "pending.json")
    bad = dict(pend, steps=[5, 6])
    bad["request_sha256"] = W.sha256_obj({k: v for k, v in bad.items() if k != "request_sha256"})
    (cdir / "pending.json").write_text(json.dumps(bad))
    rc = approve(f, cdir.name, "req-1")
    check(rc == "BINDING_MISMATCH", "G18", f"steps differ from decision: {rc}")
    (cdir / "pending.json").write_text(json.dumps(pend))
    check(not (f["root"] / "pending_approval.json").exists(), "G18", "bare --approve would find a request")
    publish_next(f)
    rc = approve(f, cdir.name, "req-1")
    cy = jread(cdir / "cycle.json")
    check(rc == 0 and cy["state"] == "APPROVAL_STALE" and cy["hand_on"]["kind"] == "none", "G18",
          f"stale: {rc} {cy['state']} {cy.get('hand_on')}")
    rc, w = run_loop(f, fixture=fx)
    cy2 = cycle_state(f)
    check(rc == 0 and cy2["state"] == "COMPLETE" and cy2["due_grade"]["state"] == "ERROR_MISSING", "G18",
          f"next cycle after stale: {rc} {cy2['state']} {cy2.get('reason')} {cy2.get('due_grade')}")
    return "binding + stale"


def g19_seal_k_validation():
    """L32: refused before any cycle file or Chapter 13 call."""
    for name, kw in (("notin", {"primary_k": 10, "seal_k": [20]}), ("repeat", {"seal_k": [20, 20]}),
                     ("low", {"seal_k": [0, 20]}), ("high", {"seal_k": [20, 21]}),
                     ("nonint", {"seal_k": [20, "5"]})):
        f = make_ws(f"g19_{name}")
        rc, w = run_loop(f, **kw)
        check(rc == "SEAL_K_INVALID", "G19", f"{name}: {rc}")
        check(not cycles(f), "G19", f"{name}: a cycle dir was written")
    return "seal_k refused before calls"


def g20_checkpoint_preflight():
    """L42 (part): no checkpoint, or a sidecar naming another scored file: refused, nothing graded."""
    f = make_ws("g20", checkpoint=False)
    rc, w = run_loop(f)
    check(rc == "NO_TRAINING_CHECKPOINT" and not cycles(f), "G20", f"no checkpoint: {rc} {cycles(f)}")
    g = make_ws("g20b")
    ck = jread(g["root"] / "loop_runs" / "training_checkpoint.json")
    side = json.loads(Path(ck["sidecar"]["path"]).read_text())
    side["data_context"]["training_input"]["file_sha256"] = "0" * 64
    Path(ck["sidecar"]["path"]).write_text(json.dumps(side))
    ck["sidecar"]["sha256"] = sha256_bytes(Path(ck["sidecar"]["path"]).read_bytes())
    (g["root"] / "loop_runs" / "training_checkpoint.json").write_text(json.dumps(ck))
    rc, w = run_loop(g)
    check(rc == "CHECKPOINT_MISMATCH" and not cycles(g), "G20", f"sidecar mismatch: {rc}")
    return "checkpoint preflight"


def g21_default_parity():
    """L01 for lane A's WATCHER hunks: with no loop, argv is byte-identical to BASE 2eb65de (lists
    included), and the default progress path is /tmp/cluster_progress.json, as before."""
    WAm = WA()
    old_src = subprocess.run(["git", "show", f"{BASELINE_REV}:agents/watcher_agent.py"], cwd=str(REPO),
                             capture_output=True, text=True, check=True).stdout
    old = types.ModuleType("wa_base")
    old.__file__ = "wa_base"
    exec(compile(old_src, f"{BASELINE_REV}:agents/watcher_agent.py", "exec"), old.__dict__)
    tmp = (WORK / "g21").resolve()
    shutil.rmtree(tmp, ignore_errors=True)
    (tmp / "m").mkdir(parents=True)
    for nm in ("prediction.json", "reinforcement.json"):
        shutil.copy(CODE / "agent_manifests" / nm, tmp / "m" / nm)
    man = json.loads((tmp / "m" / "prediction.json").read_text())
    man["default_params"]["seal_k"] = None          # the lane E key, installed for this case
    (tmp / "m" / "prediction.json").write_text(json.dumps(man))

    def cmd_for(mod, step, params, loop=None):
        w = mod.WatcherAgent.__new__(mod.WatcherAgent)
        w.config = mod.WatcherConfig(manifests_dir=str(tmp / "m"), use_llm=False,
                                     force_steps={step})
        got = {}
        w._ensure_execution_set = lambda p=None: None
        w._run_preflight_check = lambda s: (True, "")
        w._run_post_step_cleanup = lambda s: None
        w._find_results = lambda s: None
        w._run_step_streaming = lambda cmd, s, t: (got.__setitem__("cmd", list(cmd)),
                                                   subprocess.CompletedProcess(cmd, 0, "", ""))[1]
        keys = mod._P05_DATASET_PARAM_KEYS
        mod._P05_DATASET_PARAM_KEYS = ()
        try:
            kw = {"_loop": loop} if loop is not None else {}
            w.run_step(step, dict(params), **kw)
        finally:
            mod._P05_DATASET_PARAM_KEYS = keys
        return got.get("cmd")
    cases = [(6, {"k": 20, "seal_k": [20, 50], "pool_size": [20, 50], "models_dir": "m"}),
             (6, {"lottery_history": "x.json", "k": 7}),
             (5, {"trials": 3, "exclude_features": ["a", "b"], "compare_models": False})]
    def mask(c):          # Step 5's binding run id is new on every dispatch (W3), by design
        c = list(c or [])
        for fl in ("--binding-run-id", "--binding-run-started-at"):
            if fl in c:
                c[c.index(fl) + 1] = "<per-dispatch>"
        return c
    for step, params in cases:
        a, b = mask(cmd_for(old, step, params)), mask(cmd_for(WAm, step, params))
        check(a == b, "G21", f"step {step} argv differs from base: {a} vs {b}")
    check(WAm.WatcherConfig().progress_file == "/tmp/cluster_progress.json", "G21",
          f"default progress path {WAm.WatcherConfig().progress_file}")

    class OsShim:
        def __init__(self, real):
            self._r = real
            self.renamed = []

        def __getattr__(self, n):
            return getattr(self._r, n)

        def rename(self, a, b):
            self.renamed.append(b)

        def getpid(self):
            return self._r.getpid()
    for mod in (old, WAm):
        w = mod.WatcherAgent.__new__(mod.WatcherAgent)
        w.config = mod.WatcherConfig()
        shim = OsShim(os)
        real_os, real_open = mod.os, mod.__dict__.get("open")
        mod.os = shim
        mod.open = lambda *a, **k: open(os.devnull, "w")
        try:
            w._write_progress_atomic(6, "x", {"current": 0, "total": 0}, 0.0)
        finally:
            mod.os = real_os
            if real_open is None:
                del mod.open
            else:
                mod.open = real_open
        check(shim.renamed == ["/tmp/cluster_progress.json"], "G21",
              f"{mod.__name__} default progress destination {shim.renamed}")
    return "argv and progress path byte-identical by default"


def g22_journal_at_popen():
    """L43 hook: _run_step_streaming journals intent before Popen and pid/start after, and writes
    progress to WatcherConfig.progress_file."""
    WAm = WA()
    W = WL()
    tmp = (WORK / "g22").resolve()
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    w = WAm.WatcherAgent.__new__(WAm.WatcherAgent)
    w.config = WAm.WatcherConfig(progress_file=str(tmp / "progress.json"))
    w._loop_ctx = W.StepHook(W.ChildJournal(str(tmp / "children.jsonl")))
    r = w._run_step_streaming(["sleep", "0.3"], 6, 60)
    check(r.returncode == 0, "G22", "child rc")
    ev = [o["event"] for o in W.read_jsonl(tmp / "children.jsonl")]
    check(ev == ["intent", "started", "ended"], "G22", f"journal events {ev}")
    st = [o for o in W.read_jsonl(tmp / "children.jsonl") if o["event"] == "started"][0]
    check(isinstance(st["pid"], int) and st["start"], "G22", f"pid/start {st}")
    check((tmp / "progress.json").is_file(), "G22", "progress not at the configured path")
    return "journal at Popen"


def _step5_argparse_choices():
    """(choices, default) of --diagnostics-level in the real Step 5 script, read by ast (no import)."""
    import ast
    tree = ast.parse((CODE / "meta_prediction_optimizer_anti_overfit.py").read_text())
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "add_argument" and n.args and \
                isinstance(n.args[0], ast.Constant) and n.args[0].value == "--diagnostics-level":
            kw = {k.arg: ast.literal_eval(k.value) for k in n.keywords if k.arg in ("choices", "default")}
            return kw.get("choices"), kw.get("default")
    return None, None


def g40_step5_diagnostics_level_full():
    """Owner ruling 2026-11-30 evening item 1: the loop's Step 5 command carries
    --diagnostics-level full (with --enable-diagnostics), built by the REAL LoopRunner._params and
    the REAL WatcherAgent.run_step. (a) manifest declares the key as null: the loop puts full on
    argv, the same run with no loop value has no flag (so the value comes from the loop, not the
    manifest); (b) the owner fragment applied (value full): loop and no-loop argv both carry full;
    (c) Step 6 drops the key (not declared). The value is one of the Step 5 parser's choices."""
    WAm = WA()
    W = WL()
    tmp = (WORK / "g40").resolve()
    shutil.rmtree(tmp, ignore_errors=True)
    (tmp / "m_null").mkdir(parents=True)
    (tmp / "m_frag").mkdir(parents=True)
    md = tmp / "models" / "reinforcement"
    md.mkdir(parents=True)
    ctx = {"training_checkpoint": {"scored": {"path": str(tmp / "scored.json")},
                                   "sidecar": {"path": str(md / "best_model.meta.json")}},
           "dataset": {"path": str(tmp / "hist.json")}, "stream": {"sealed_ledger": str(tmp / "led.jsonl")},
           "target_draw": {"date": "2001-01-02", "session": "midday"}, "seal_k": [20],
           "histories": {"mode": "pinned", "train": {"path": str(tmp / "train.json")},
                         "holdout": {"path": str(tmp / "hold.json")}}}
    fake = types.SimpleNamespace(ws=types.SimpleNamespace(marker={}))
    params = W.LoopRunner._params(fake, ctx)
    base = json.loads((CODE / "agent_manifests" / "reinforcement.json").read_text())
    man = json.loads(json.dumps(base))
    man["default_params"]["diagnostics_level"] = None
    (tmp / "m_null" / "reinforcement.json").write_text(json.dumps(man))
    frag = json.loads((CODE / "docs" / "drafts" / "item6_v1" / "manifest_fragments"
                       / "reinforcement.default_params.json").read_text())
    man = json.loads(json.dumps(base))
    man["default_params"].update(frag["add_keys_null"])
    man["default_params"].update(frag.get("add_keys_value", {}))
    (tmp / "m_frag" / "reinforcement.json").write_text(json.dumps(man))
    shutil.copy(CODE / "agent_manifests" / "prediction.json", tmp / "m_null" / "prediction.json")

    def cmd_for(mdir, step, p, loop):
        w = WAm.WatcherAgent.__new__(WAm.WatcherAgent)
        w.config = WAm.WatcherConfig(manifests_dir=str(mdir), use_llm=False, force_steps={step})
        got = {}
        w._ensure_execution_set = lambda p=None: None
        w._run_preflight_check = lambda s, params=None: (True, "")
        w._run_post_step_cleanup = lambda s: None
        w._find_results = lambda s: None
        w._run_step_streaming = lambda cmd, s, t: (got.__setitem__("cmd", list(cmd)),
                                                   subprocess.CompletedProcess(cmd, 0, "", ""))[1]
        keys = WAm._P05_DATASET_PARAM_KEYS
        WAm._P05_DATASET_PARAM_KEYS = ()
        try:
            kw = {"_loop": loop} if loop is not None else {}
            w.run_step(step, dict(p), **kw)
        finally:
            WAm._P05_DATASET_PARAM_KEYS = keys
        return got.get("cmd") or []

    def level(c):
        return c[c.index("--diagnostics-level") + 1] if "--diagnostics-level" in c else None
    hook = W.StepHook(W.ChildJournal(str(tmp / "children.jsonl")))
    choices, default = _step5_argparse_choices()
    check(choices == ["legacy", "full"] and default == "legacy", "G40",
          f"Step 5 parser --diagnostics-level choices {choices} default {default}")
    # (a) declared null: only the loop's value puts the flag on argv
    c_loop = cmd_for(tmp / "m_null", 5, params, hook)
    check(level(c_loop) == "full", "G40", f"(a) loop Step 5 argv level {level(c_loop)}: {c_loop[:3]}...")
    check(level(c_loop) in choices, "G40", "(a) value not a parser choice")
    check("--enable-diagnostics" in c_loop, "G40", "(a) --enable-diagnostics missing: full would not act")
    c_plain = cmd_for(tmp / "m_null", 5, {k: v for k, v in params.items() if k != "diagnostics_level"}, None)
    check(level(c_plain) is None, "G40", f"(a) control: no-loop argv carries a level {level(c_plain)}")
    # (b) the owner fragment applied
    c_floop = cmd_for(tmp / "m_frag", 5, params, hook)
    c_fplain = cmd_for(tmp / "m_frag", 5, {}, None)
    check(level(c_floop) == "full" and level(c_fplain) == "full", "G40",
          f"(b) fragment applied: loop {level(c_floop)} no-loop {level(c_fplain)}")
    # (c) Step 6 does not declare it: dropped
    c6 = cmd_for(tmp / "m_null", 6, params, hook)
    check(c6 and "--diagnostics-level" not in c6, "G40", f"(c) Step 6 argv carries the level or is empty: {c6[:4]}")
    return "loop Step 5 argv --diagnostics-level full; control none; fragment full; Step 6 dropped"


# ===================================================================== [ITEM6 fix] B1 / N4 / N5 ====
# Attack s26c (/home/michael/tfm_worktrees/_read/ATTACK_ITEM6_V2_20261130.md B1, N4, N5); lead
# decisions 2026-11-30 night. Synthetic draws only.
class _RewriteAfterFirstSeal(FakeWatcher):
    """After cycle 1's Step 6 has sealed: rewrite the SOURCE fixture's step lists and publish the next
    version, so the same run() pins it again at the second pin (attack s26c P3, in-run)."""

    def __init__(self, root, f, fx, steps):
        super().__init__(root)
        self.f, self.fx, self.steps, self.done = f, fx, steps, False

    def run_step(self, step, params, _loop=None):
        r = super().run_step(step, params, _loop=_loop)
        if step == 6 and not self.done:
            self.done = True
            d = json.loads(Path(self.fx).read_text())
            for q in d["requests"]:
                q["steps"] = list(self.steps)
            Path(self.fx).write_text(json.dumps(d))
            publish_next(self.f)
        return r


def _b1_setup(name):
    f = make_ws(name)
    nxt = f["rows"][f["n"]]                 # cycle 2 grades this draw (cycle 1's target)
    fx = fixture_file(f, [3, 5, 6], "req-b1", graded={"date": nxt["date"], "session": nxt["session"]})
    W = WL()
    check(W.load_fixture(fx)["requests"][0]["steps"] == [3, 5, 6], "FIX", "start fixture must be valid")
    return f, fx, W


def g41_fixture_steps_every_cycle():
    """B1: the source fixture is rewritten to [1, 6] between the start check and the second pin.
    (a) one run(), two cycles: cycle 2 STOPPED STEPS_NOT_ALLOWED_V1, no decision, no pending.json, no
    step run in cycle 2. (b) the same, with the run killed after cycle 2's grade and restarted WITHOUT
    the fixture flag (resume at decide, nothing checked at start): the same refusal."""
    out = {}
    for part in ("a", "b"):
        f, fx, W = _b1_setup(f"g41{part}")
        w = _RewriteAfterFirstSeal(f["root"], f, fx, [1, 6])
        orig = W.LoopRunner.check_and_decide
        if part == "b":
            def boom(self, cdir, ctx, _o=orig):
                if len(cycles(f)) == 2:
                    raise SimKill("cycle 2: after c13_result, before decision")
                return _o(self, cdir, ctx)
            W.LoopRunner.check_and_decide = boom
        try:
            rc, w = run_loop(f, w, fixture=fx, max_cycles=2)
        finally:
            W.LoopRunner.check_and_decide = orig
        cs = cycles(f)
        check(len(cs) == 2 and jread(cs[0] / "cycle.json")["state"] == "COMPLETE", "FIX",
              f"({part}) cycle 1 must complete: {rc} {len(cs)}")
        c2 = cs[1]
        check(jread(c2 / "fixture_pinned.json")["requests"][0]["steps"] == [1, 6], "FIX",
              f"({part}) the second pin must hold the rewritten list")
        try:
            W.load_fixture(fx)
            check(False, "FIX", f"({part}) control: load_fixture must refuse [1, 6]")
        except W.LoopRefusal as e:
            check(e.code == "STEPS_NOT_ALLOWED_V1", "FIX", f"({part}) control code {e.code}")
        if part == "b":
            check(rc == "KILLED" and (c2 / "c13_result.json").is_file()
                  and not (c2 / "decision.json").exists(), "FIX", f"(b) cut: {rc}")
            w = FakeWatcher(f["root"])
            rc, w = run_loop(f, w)                  # no --loop-replay-approval-fixture
        cy = jread(c2 / "cycle.json") if (c2 / "cycle.json").is_file() else {}
        check(rc == 1 and cy.get("state") == "STOPPED" and cy.get("reason") == "STEPS_NOT_ALLOWED_V1",
              "G41", f"({part}) cycle 2: rc {rc} {cy.get('state')} {cy.get('reason')}")
        check(not (c2 / "pending.json").exists() and not (c2 / "decision.json").exists(), "G41",
              f"({part}) cycle 2 wrote a decision or pending.json")
        steps2 = [s for s, _p in w.calls] if part == "b" else [s for s, _p in w.calls][1:]
        check(steps2 == [], "G41", f"({part}) a step ran in cycle 2: {steps2}")
        out[part] = cy["reason"]
    return out


def g42_approve_checks_steps():
    """B1: approve() checks the list it is about to run. (a) pending.json alone hand-edited to
    [1, 6]: BINDING_MISMATCH (existing layer). (b) pending.json AND decision.json edited to [1, 6]
    and re-hashed, so the binding check passes: STEPS_NOT_ALLOWED_V1, no approval.json, no step,
    a refusal line."""
    f = make_ws("g42")
    cdir, fx = _waiting(f, [5, 6])
    W = WL()
    pend0, dec0 = jread(cdir / "pending.json"), jread(cdir / "decision.json")
    bad = dict(pend0, steps=[1, 6])
    bad["request_sha256"] = W.sha256_obj({k: v for k, v in bad.items() if k != "request_sha256"})
    (cdir / "pending.json").write_text(json.dumps(bad))
    w = FakeWatcher(f["root"])
    rc = approve(f, cdir.name, "req-1", watcher=w)
    check(rc == "BINDING_MISMATCH" and not w.calls, "G42", f"(a) pending only: {rc} {w.calls}")
    dec = {k: v for k, v in dec0.items() if k != "decision_sha256"}
    dec["steps"] = [1, 6]
    dec["decision_sha256"] = W.sha256_obj(dec)
    pend = dict(pend0, steps=[1, 6], decision_sha256=dec["decision_sha256"])
    pend.pop("request_sha256")
    pend["request_sha256"] = W.sha256_obj(pend)
    (cdir / "decision.json").write_text(json.dumps(dec))
    (cdir / "pending.json").write_text(json.dumps(pend))
    ctx = jread(cdir / "context.json")
    # [ITEM6 fix R1] the step rule now lives in the binding check (decision_unbound): the edited pair
    # binds on every digest and differs only there
    check(set(W.decision_unbound(ctx, dec, jread(f["root"] / "loop_workspace.json"))) == {"step_rule"},
          "FIX", "(b) the edited pair must bind except for the step rule")
    w = FakeWatcher(f["root"])
    rc = approve(f, cdir.name, "req-1", watcher=w)
    check(rc == "STEPS_NOT_ALLOWED_V1", "G42", f"(b) bound [1, 6]: {rc} steps run {[s for s, _ in w.calls]}")
    check(not w.calls and not (cdir / "approval.json").exists(), "G42", "(b) a step ran or approval.json written")
    lines = W.read_jsonl(cdir / "approval_refusals.jsonl")
    check(lines and lines[-1]["code"] == "STEPS_NOT_ALLOWED_V1", "G42", "(b) no refusal line")
    return "approve refuses a bound [1, 6]"


def _no_child_probe(W):
    seen = []
    orig = W.c13_interface
    W.c13_interface = lambda *a, **k: (seen.append(1), orig(*a, **k))[1]
    return seen, orig


def g43_execution_set_required():
    """N4 / Beta R3 Q4: (a) load_workspace refuses a marker without execution_set_nodes (missing,
    None, "", " , ", []), naming the key; (b) a LoopRunner given such a workspace directly
    (load_workspace bypassed) refuses in run() and approve() before the first child: no Chapter 13
    probe, no step, no new cycle dir, no approval.json."""
    W = WL()
    f = make_ws("g43")
    mp = f["root"] / "loop_workspace.json"
    good = jread(mp)
    for v in ("MISSING", None, "", " , ", []):
        m = {k: x for k, x in good.items() if k != "execution_set_nodes"}
        if v != "MISSING":
            m["execution_set_nodes"] = v
        mp.write_text(json.dumps(m))
        try:
            W.load_workspace(str(f["root"]))
            check(False, "G43", f"(a) load_workspace accepted execution_set_nodes={v!r}")
        except W.LoopRefusal as e:
            check(e.code == "WORKSPACE_EXECUTION_SET_UNDECLARED" and "execution_set_nodes" in e.detail,
                  "G43", f"(a) {v!r}: {e.code} {e.detail[:120]}")
    mp.write_text(json.dumps(good))
    bare = {k: x for k, x in good.items() if k != "execution_set_nodes"}
    cdir = None
    seen, orig = _no_child_probe(W)
    cwd = os.getcwd()
    try:
        for what in ("run", "approve"):
            if what == "approve":
                W.c13_interface = orig
                os.chdir(cwd)
                cdir, fx = _waiting(f, [6])      # a waiting cycle made with the key present
                seen, orig = _no_child_probe(W)
            os.chdir(f["root"])
            n0 = len(cycles(f))
            w = FakeWatcher(f["root"])
            r = W.LoopRunner(w, W.Workspace(str(f["root"]), bare), primary_k=20, c13_cmd=C13_STUB,
                             out=lambda *_a: None)
            try:
                rc = r.run() if what == "run" else r.approve(cdir.name, "req-1")
            except W.LoopRefusal as e:
                rc = e.code
            except SimKill:
                rc = "KILLED"
            check(rc == "WORKSPACE_EXECUTION_SET_UNDECLARED", "G43", f"(b) {what}: {rc}")
            check(not seen and not w.calls and len(cycles(f)) == n0 and
                  not (cdir and (cdir / "approval.json").exists()), "G43",
                  f"(b) {what}: child probe {len(seen)} steps {w.calls} cycles {len(cycles(f))}")
    finally:
        W.c13_interface = orig
        os.chdir(cwd)
    rc = approve(f, cdir.name, "req-1")
    check(rc == 0, "FIX", f"control: the intact marker approves: {rc}")
    return "marker without execution_set_nodes refused at load and at start"


def g44_step5_diagnostics_declared():
    """N5: the loop relies on reinforcement.json declaring diagnostics_level (WATCHER drops an
    undeclared key). run() refuses STEP5_DIAGNOSTICS_UNDECLARED before any child when the key is
    absent or the manifest is missing; approve() refuses the same with no approval.json; with the
    key back, approve proceeds (control)."""
    W = WL()
    f = make_ws("g44")
    rp = f["root"] / "agent_manifests" / "reinforcement.json"
    good = rp.read_text()
    man = json.loads(good)
    man["default_params"].pop("diagnostics_level")
    seen, orig = _no_child_probe(W)
    try:
        for what, body in (("key absent", json.dumps(man)), ("manifest missing", None)):
            if body is None:
                rp.unlink()
            else:
                rp.write_text(body)
            rc, w = run_loop(f)
            check(rc == "STEP5_DIAGNOSTICS_UNDECLARED", "G44", f"run, {what}: {rc}")
            check(not seen and not w.calls and not cycles(f), "G44",
                  f"run, {what}: child probe {len(seen)} steps {w.calls} cycles {len(cycles(f))}")
    finally:
        W.c13_interface = orig
    rp.write_text(good)
    cdir, fx = _waiting(f, [6])
    rp.write_text(json.dumps(man))
    w = FakeWatcher(f["root"])
    rc = approve(f, cdir.name, "req-1", watcher=w)
    check(rc == "STEP5_DIAGNOSTICS_UNDECLARED" and not w.calls and not (cdir / "approval.json").exists(),
          "G44", f"approve, key absent: {rc} {w.calls}")
    rp.write_text(good)
    rc = approve(f, cdir.name, "req-1")
    check(rc == 0, "FIX", f"control: approve with the key: {rc}")
    return "loop start and approve refuse without the Step 5 declaration"


# ===================================================================== [ITEM6 fix] R1 / N-a / N-c ====
# Attack s26e (/home/michael/tfm_worktrees/_read/ATTACK_ITEM6_V3_20261130.md R1, N-a, N-b, N-c);
# lead decisions 2026-11-30 night (v4). Synthetic draws only.
def _cut_before_steps(name):
    """Attack s26e P1: a routine cycle cut after decision.json, before any step."""
    W = WL()
    f = make_ws(name)
    orig = W.LoopRunner.run_steps

    def boom(self, *a, **k):
        raise SimKill("after decision.json, before any step")
    W.LoopRunner.run_steps = boom
    try:
        rc, _w = run_loop(f)
    finally:
        W.LoopRunner.run_steps = orig
    c = last_cycle(f)
    check(rc == "KILLED" and (c / "decision.json").is_file() and not (c / "cycle.json").exists(),
          "FIX", f"{name}: cut {rc}")
    return f, c


def _rehash_dec(W, d):
    d = {k: v for k, v in d.items() if k != "decision_sha256"}
    d["decision_sha256"] = W.sha256_obj(d)
    return d


def _forge(W, c, dec_edit=None, ctx_edit=None, rehash_dec=True, rehash_ctx=True, relink=True):
    """Edit decision.json / context.json of cycle c. relink: the decision names the new context digest."""
    dec, ctx = jread(c / "decision.json"), jread(c / "context.json")
    if ctx_edit:
        ctx_edit(ctx)
        if rehash_ctx:
            ctx["context_sha256"] = W._ctx_digest(ctx)
        (c / "context.json").write_text(json.dumps(ctx))
        if relink:
            dec["context_sha256"] = ctx["context_sha256"]
    if dec_edit:
        dec_edit(dec)
    if rehash_dec:
        dec = _rehash_dec(W, dec)
    (c / "decision.json").write_text(json.dumps(dec))


def _pop_esn(ctx):
    ctx["params"].pop("execution_set_nodes")


def _set(dct_key, val):
    def ed(o):
        o[dct_key] = val
    return ed


def g45_decision_bound_on_every_route():
    """R1 / N-b / N-c (ii): every route that turns a saved decision into steps or a pending.json
    re-checks it (decision_unbound). Each forged case: restart rc 1, cycle STOPPED with the code,
    no step run, no pending.json, and (isolated cases) exactly the one check named in the detail.
    P1(a) [1, 6] routine, digest not fixed; P1(b) [0, 1, 6] needs approval, re-hashed (pending
    route); P1(c) control [6] COMPLETE; plus one isolated case per check, a context.json edit that
    drops execution_set_nodes (N-b, re-hashed and not), a re-hashed context with level legacy
    (N-c ii), and the reject route (run6_after_reject) with a re-hashed context without the set."""
    W = WL()
    legacy = lambda ctx: ctx["params"].__setitem__("diagnostics_level", "legacy")  # noqa: E731
    label = lambda ctx: ctx.__setitem__("labels", ["FORGED"])                       # noqa: E731
    cases = [
        # name, forge kwargs, expected reason, expected detail keys (None = not isolated)
        ("p1a", dict(dec_edit=lambda d: d.update(steps=[1, 6], needs_approval=False), rehash_dec=False),
         "BINDING_MISMATCH", None),
        ("p1b", dict(dec_edit=lambda d: d.update(steps=[0, 1, 6], needs_approval=True)),
         "STEPS_NOT_ALLOWED_V1", {"step_rule"}),
        ("dig", dict(dec_edit=_set("origin", "forged"), rehash_dec=False),
         "BINDING_MISMATCH", {"decision_sha256_recomputed"}),
        ("routine", dict(dec_edit=lambda d: d.update(steps=[3, 5, 6], needs_approval=False)),
         "STEPS_NOT_ALLOWED_V1", {"step_rule"}),
        ("ctxdig", dict(ctx_edit=label, rehash_ctx=False, relink=False),
         "BINDING_MISMATCH", {"context_sha256_recomputed"}),
        ("ctxlink", dict(ctx_edit=label, relink=False),
         "BINDING_MISMATCH", {"decision_context_sha256"}),
        ("cycid", dict(dec_edit=_set("cycle_id", "cyc_99999_forged")),
         "BINDING_MISMATCH", {"decision_cycle_id"}),
        ("esn", dict(ctx_edit=_pop_esn), "BINDING_MISMATCH", {"params_execution_set_nodes"}),
        ("esn_nohash", dict(ctx_edit=_pop_esn, rehash_ctx=False, relink=False),
         "BINDING_MISMATCH", {"context_sha256_recomputed", "params_execution_set_nodes"}),
        ("legacy", dict(ctx_edit=legacy), "BINDING_MISMATCH", {"params_diagnostics_level"}),
    ]
    out = {}
    for name, kw, reason, keys in cases:
        f, c = _cut_before_steps(f"g45_{name}")
        _forge(W, c, **kw)
        w = FakeWatcher(f["root"])
        rc, w = run_loop(f, w)
        cy = jread(c / "cycle.json") if (c / "cycle.json").is_file() else {}
        check(rc == 1 and cy.get("state") == "STOPPED" and cy.get("reason") == reason, "G45",
              f"({name}) rc {rc} {cy.get('state')} {cy.get('reason')} {canon_keys(cy.get('detail'))}")
        check(not w.calls, "G45", f"({name}) a step ran: {[s for s, _ in w.calls]}")
        check(not (c / "pending.json").exists(), "G45", f"({name}) pending.json written")
        if keys is not None:
            check(set(cy.get("detail") or {}) == keys, "G45",
                  f"({name}) detail keys {sorted(cy.get('detail') or {})} != {sorted(keys)}")
        out[name] = reason
    # control (attack P1 c): untouched decision runs [6] and completes
    f, c = _cut_before_steps("g45_control")
    rc, w = run_loop(f)
    check(rc == 0 and [s for s, _ in w.calls] == [6] and jread(c / "cycle.json")["state"] == "COMPLETE",
          "FIX", f"control: {rc} {[s for s, _ in w.calls]}")
    # reject route: a rejected request resumes run6_after_reject; the context is forged after reject
    f = make_ws("g45_reject")
    cdir, fx = _waiting(f, [5, 6])
    check(reject(f, cdir.name, "req-1") == 0, "FIX", "reject")
    _forge(W, cdir, ctx_edit=_pop_esn)
    w = FakeWatcher(f["root"])
    rc, w = run_loop(f, w)
    cy = jread(cdir / "cycle.json") if (cdir / "cycle.json").is_file() else {}
    check(rc == 1 and cy.get("reason") == "BINDING_MISMATCH" and not w.calls, "G45",
          f"(reject route) rc {rc} {cy.get('reason')} steps {[s for s, _ in w.calls]}")
    out["reject_route"] = cy.get("reason")
    return out


def canon_keys(d):
    return sorted(d) if isinstance(d, dict) else d


def g46_step1_manifest_declares_set():
    """N-a: WATCHER keeps the execution set only when the Step 1 manifest declares it. run() refuses
    STEP1_EXECUTION_SET_UNDECLARED before any child (key absent; manifest missing); approve() the
    same with no approval.json and no step; with the key back, approve proceeds (control)."""
    W = WL()
    f = make_ws("g46")
    mp = f["root"] / "agent_manifests" / "window_optimizer.json"
    good = mp.read_text()
    man = json.loads(good)
    man["default_params"].pop("execution_set_nodes")
    seen, orig = _no_child_probe(W)
    try:
        for what, body in (("key absent", json.dumps(man)), ("manifest missing", None)):
            if body is None:
                mp.unlink()
            else:
                mp.write_text(body)
            rc, w = run_loop(f)
            check(rc == "STEP1_EXECUTION_SET_UNDECLARED", "G46", f"run, {what}: {rc}")
            check(not seen and not w.calls and not cycles(f), "G46",
                  f"run, {what}: child probe {len(seen)} steps {w.calls} cycles {len(cycles(f))}")
    finally:
        W.c13_interface = orig
    mp.write_text(good)
    cdir, fx = _waiting(f, [6])
    mp.write_text(json.dumps(man))
    w = FakeWatcher(f["root"])
    rc = approve(f, cdir.name, "req-1", watcher=w)
    check(rc == "STEP1_EXECUTION_SET_UNDECLARED" and not w.calls and not (cdir / "approval.json").exists(),
          "G46", f"approve, key absent: {rc} {w.calls}")
    mp.write_text(good)
    rc = approve(f, cdir.name, "req-1")
    check(rc == 0, "FIX", f"control: approve with the key: {rc}")
    return "loop start and approve refuse without the Step 1 declaration"


class _EditBeforeStep5(FakeWatcher):
    """mode 'manifest': Step 3 removes diagnostics_level from the workspace's reinforcement.json
    (a mid-cycle edit, attack s26e N-c i); mode 'argv': Step 5's argv is built without the level
    (what WATCHER does for an undeclared key)."""

    def __init__(self, root, mode):
        super().__init__(root)
        self.mode = mode

    def run_step(self, step, params, _loop=None):
        if step == 5 and self.mode == "argv":
            params = {k: v for k, v in params.items() if k != "diagnostics_level"}
        r = super().run_step(step, params, _loop=_loop)
        if step == 3 and self.mode == "manifest":
            rp = self.root / "agent_manifests" / "reinforcement.json"
            m = json.loads(rp.read_text())
            m["default_params"].pop("diagnostics_level")
            rp.write_text(json.dumps(m))
        return r


def g47_step5_checked_before_it_runs():
    """N-c (i): the Step 5 declaration and argv are checked in the loop's step hook immediately
    before Step 5's child starts. (a) the manifest loses the key while Step 3 runs: Step 5 never
    starts (no Step 5 intent in the journal), approval APPROVAL_FAILED with rc
    STEP5_DIAGNOSTICS_UNDECLARED, cycle STOPPED; (b) Step 5's argv lacks the level:
    STEP5_DIAGNOSTICS_ARGV, same; (c) the REAL WatcherAgent._run_step_streaming with the hook
    raises before subprocess.Popen; (d) control: [3, 5, 6] with the key runs all three."""
    W = WL()
    out = {}
    for mode, code in (("manifest", "STEP5_DIAGNOSTICS_UNDECLARED"), ("argv", "STEP5_DIAGNOSTICS_ARGV")):
        f = make_ws(f"g47_{mode}")
        cdir, fx = _waiting(f, [3, 5, 6])
        w = _EditBeforeStep5(f["root"], mode)
        rc = approve(f, cdir.name, "req-1", watcher=w)
        ap = jread(cdir / "approval.json") if (cdir / "approval.json").is_file() else {}
        cy = jread(cdir / "cycle.json") if (cdir / "cycle.json").is_file() else {}
        ran = [s for s, _ in w.calls]
        i5 = [o for o in W.read_jsonl(cdir / "children.jsonl")
              if o.get("event") == "intent" and o.get("kind") == "step" and o.get("step") == 5]
        check(rc == 1 and ap.get("state") == W.A_FAILED and (ap.get("failed") or {}).get("rc") == code,
              "G47", f"({mode}) rc {rc} approval {ap.get('state')} {ap.get('failed')}")
        check(not i5 and 6 not in ran and cy.get("state") == "STOPPED", "G47",
              f"({mode}) Step 5 intent {len(i5)} steps {ran} cycle {cy.get('state')}")
        out[mode] = code
    # (c) real WATCHER: the hook raises before Popen
    WAm = WA()
    tmp = (WORK / "g47_real").resolve()
    shutil.rmtree(tmp, ignore_errors=True)
    (tmp / "agent_manifests").mkdir(parents=True)
    rman = json.loads((CODE / "agent_manifests" / "reinforcement.json").read_text())
    rman["default_params"].pop("diagnostics_level", None)
    (tmp / "agent_manifests" / "reinforcement.json").write_text(json.dumps(rman))
    hook = W.StepHook(W.ChildJournal(str(tmp / "children.jsonl")),
                      ws=types.SimpleNamespace(root=str(tmp)))
    wa = WAm.WatcherAgent.__new__(WAm.WatcherAgent)
    wa._loop_ctx = hook
    popen = []
    o_popen = subprocess.Popen
    subprocess.Popen = lambda *a, **k: (popen.append(a), o_popen(["true"]))[1]
    try:
        try:
            wa._run_step_streaming(["python3", "step5.py", "--diagnostics-level", "full"], 5, 60)
            got = None
        except W.LoopRefusal as e:
            got = e.code
    finally:
        subprocess.Popen = o_popen
    check(got == "STEP5_DIAGNOSTICS_UNDECLARED" and not popen and hook.refusal is not None
          and not (tmp / "children.jsonl").exists(), "G47",
          f"(c) real _run_step_streaming: {got} popen {len(popen)}")
    out["real_watcher"] = got
    # (d) control
    f = make_ws("g47_control")
    cdir, fx = _waiting(f, [3, 5, 6])
    w = FakeWatcher(f["root"])
    rc = approve(f, cdir.name, "req-1", watcher=w)
    check(rc == 0 and [s for s, _ in w.calls] == [3, 5, 6], "FIX", f"control: {rc} {w.calls and [s for s, _ in w.calls]}")
    check(not any("training_curves" in p for _, p in w.calls), "G47", "[B128 c] a real replay got the practice switch")
    return out


def run_loop_day(f):
    """One new draw without a regime: True when its [6] sealed."""
    publish_next(f)
    rc, w = run_loop(f)
    return rc == 0 and [s for s, _ in w.calls] == [6] and \
        jread(last_cycle(f) / "cycle.json")["state"] == "COMPLETE"


def g48_regime_replay_review():
    """Regime proposals, B1 reject/Step-6 resilience, B2 step1 fallback, G4/G5/G6 and cuts."""
    import inspect

    W = WL()
    full = list(W.FULL_REPLAY_STEPS)
    inspect.signature(W.validate_steps).bind(full)
    check(not hasattr(W, "validate_regime_plan") and not hasattr(W, "check_regime_preflight"),
          "G48", "cut helpers are still exported")
    check("allow_full" not in inspect.signature(W.load_fixture).parameters, "G48",
          "load_fixture still accepts allow_full")

    # Validation & cut fixture contracts
    f_fix = make_ws("g48_fix")
    for bad_steps in (full, [1, 6], [0, *full], [True, *full[1:]], [1.0, *full[1:]],
                      [1, 3, 2, 4, 5, 6], [1, 2, 3, 4, 5, 5, 6], "6", {"6": 1}):
        try:
            W.validate_steps(bad_steps)
        except W.LoopRefusal as exc:
            check(exc.code == "STEPS_NOT_ALLOWED_V1", "G48", f"bad steps {bad_steps}: {exc.code}")
        else:
            check(False, "G48", f"admitted {bad_steps}")
        if isinstance(bad_steps, list):
            try:
                W.load_fixture(fixture_file(f_fix, bad_steps))
            except W.LoopRefusal as exc:
                check(exc.code == "STEPS_NOT_ALLOWED_V1", "G48", f"fixture {bad_steps}: {exc.code}")
            else:
                check(False, "G48", f"fixture admitted {bad_steps}")
    check(W.validate_steps(full, allow_full=True) == full, "G48", "allow_full failed")
    for legacy in ([6], [3, 6], [5, 6], [3, 5, 6]):
        check(W.validate_steps(legacy) == legacy, "G48", f"legacy list refused: {legacy}")

    # Legacy [3, 5, 6] fixture works with mode=replay and seals [6] after reject + switch off
    pol_fix = f_fix["root"] / "watcher_policies.json"
    pol_fix.write_text(json.dumps({"loop_regime_search": {"mode": "replay"}}))
    check(run_loop(f_fix)[0] == 0, "G48", "fix genesis failed")
    publish_next(f_fix)
    rc, w = run_loop(f_fix, fixture=fixture_file(f_fix, [3, 5, 6]), histories="pinned")
    c_fix = last_cycle(f_fix)
    check(rc == 0 and not w.calls and jread(c_fix / "decision.json")["steps"] == [3, 5, 6],
          "G48", "legacy fixture under mode=replay failed")
    check(reject(f_fix, c_fix.name, "req-1") == 0, "G48", "legacy fixture reject failed")
    pol_fix.write_text(json.dumps({"loop_regime_search": {"mode": "off"}}))
    rc, w = run_loop(f_fix)
    check(rc == 0 and [s for s, _ in w.calls] == [6], "G48", "legacy fixture reject->[6] failed")

    # B2: switch on with histories=step1 prints start notice, grades & records regime, seals [6]
    f_b2 = make_ws("g48_b2")
    (f_b2["root"] / "watcher_policies.json").write_text(
        json.dumps({"loop_regime_search": {"mode": "replay"}}))
    check(run_loop(f_b2)[0] == 0, "G48", "B2 genesis failed")
    publish_next(f_b2)
    msgs_b2 = []
    with Env(STUB_REGIME_AUDIT="1"):
        rc, w = run_loop(f_b2, histories="step1", out=msgs_b2.append)
    c_b2 = last_cycle(f_b2)
    dec_b2, cy_b2 = jread(c_b2 / "decision.json"), jread(c_b2 / "cycle.json")
    check(rc == 0 and [s for s, _ in w.calls] == [6]
          and any(m.startswith("[LOOP] loop_regime_search: --loop-histories pinned is missing")
                  for m in msgs_b2)
          and any("REGIME_NOT_PROPOSED REGIME_HISTORIES_REQUIRED" in m for m in msgs_b2),
          "G48", f"B2 start/notice/step6 wrong: rc={rc}, calls={w.calls}, msgs={msgs_b2}")
    check(dec_b2["steps"] == [6] and dec_b2["needs_approval"] is False and dec_b2["origin"] == "routine"
          and dec_b2["regime_not_proposed"]["reason"] == "REGIME_HISTORIES_REQUIRED"
          and cy_b2["state"] == "COMPLETE"
          and cy_b2["regime_not_proposed"]["reason"] == "REGIME_HISTORIES_REQUIRED"
          and not (c_b2 / "pending.json").exists(),
          "G48", "B2 decision/cycle record wrong")
    publish_next(f_b2)
    rc, w = run_loop(f_b2)
    check(rc == 0 and [s for s, _ in w.calls] == [6]
          and "regime_not_proposed" not in jread(last_cycle(f_b2) / "decision.json"),
          "G48", "B2 next ordinary start was affected")

    # Main regime ws: proposal, G4, dispatch refusal, all B1 rows, G5, G6
    f = make_ws("g48")
    f["rows"] = make_rows(110)     # this gate publishes more draws than make_ws holds
    root = f["root"]
    config = root / "distributed_config.json"
    shutil.copy(CODE / config.name, config)
    policies = root / "watcher_policies.json"
    policy_replay = {"loop_regime_search": {"mode": "replay"}}
    policies.write_text(json.dumps(policy_replay))
    rc, w = run_loop(f)
    check(rc == 0 and [s for s, _ in w.calls] == [6], "G48", "synthetic genesis failed")

    def _commands(text):
        return [ln for ln in text.splitlines() if "watcher_agent.py" in ln]

    def _want_commands(cid, rq):
        cmd = f"PYTHONPATH=. {shlex.quote(sys.executable)} agents/watcher_agent.py"
        return [f"{cmd} --{a}-loop {cid} --request-id {rq}" for a in ("reject", "approve")]

    def _propose(prev=None):
        publish_next(f)
        msgs = []
        with Env(STUB_REGIME_AUDIT="1"):
            rc_p, w_p = run_loop(f, histories="pinned", out=msgs.append)
        cd = last_cycle(f)
        d = jread(cd / "decision.json")
        p = jread(cd / "pending.json")
        rq = p["request_id"]
        check(rc_p == 0 and not w_p.calls and d["steps"] == full and d["needs_approval"] is True
              and d["origin"] == p["origin"] == "chapter13_regime"
              and p.get("previous_rejected") == prev
              and d["regime_search"].get("previous_rejected") == prev,
              "G48", f"proposal mismatch on {cd.name}: origin={d.get('origin')}/{p.get('origin')}")
        wlines = [m for m in msgs if "WAITING_APPROVAL" in m]
        check(len(wlines) == 1 and _commands(wlines[0]) == _want_commands(cd.name, rq)
              and "Once the next draw is out, do not use the reject line." in wlines[0]
              and "It marks the request stale; that draw is not counted" in wlines[0]
              and "put the file back exactly as it was" in wlines[0]
              and "later" not in wlines[0].split(_want_commands(cd.name, rq)[0])[0],
              "G48", f"G4 waiting text lacks the two whole commands: {wlines}")
        if prev is not None:
            tag = "(an earlier rejected request: unknown," if prev == "unknown" else \
                f"(replaces rejected {prev['cycle_id']} {prev['request_id']})"
            check(tag in wlines[0], "G48", f"G5 waiting line missing tag {tag}: {wlines[0]}")
        cwd = os.getcwd()
        os.chdir(root)
        try:
            try:
                runner(f).run()
            except W.LoopRefusal as exc:
                check(exc.code == "WAITING_APPROVAL"
                      and _commands(exc.detail) == _want_commands(cd.name, rq),
                      "G48", f"G4 resume waiting detail wrong: {exc.detail}")
                if prev is not None:
                    check(tag in exc.detail,
                          "G48", f"G5 resume detail wrong: {exc.detail}")
            else:
                check(False, "G48", "resume did not refuse WAITING_APPROVAL")
        finally:
            os.chdir(cwd)
        return cd, d, p, rq

    c1, dec1, pend1, req1 = _propose(None)
    cwd = os.getcwd()
    os.chdir(root)
    try:
        w_ap = FakeWatcher(root)
        msgs_ap = []
        try:
            runner(f, w_ap, out=msgs_ap.append).approve(c1.name, req1)
        except W.LoopRefusal as exc:
            check(exc.code == "REGIME_DISPATCH_UNAVAILABLE" and not w_ap.calls
                  and len(exc.detail) < 400
                  and _commands("\n".join(msgs_ap)) == _want_commands(c1.name, req1),
                  "G48", f"G4 approve refusal wrong: {exc.code} {exc.detail} {msgs_ap}")
        else:
            check(False, "G48", "approve did not refuse")
    finally:
        os.chdir(cwd)

    # F29: forged needs_approval=False refused BINDING_MISMATCH
    forged = dict(dec1, needs_approval=False)
    forged.pop("decision_sha256")
    forged["decision_sha256"] = W.sha256_obj(forged)
    forged_p = dict(pend1, decision_sha256=forged["decision_sha256"])
    forged_p.pop("request_sha256")
    forged_p["request_sha256"] = W.sha256_obj(forged_p)
    (c1 / "decision.json").write_text(json.dumps(forged))
    (c1 / "pending.json").write_text(json.dumps(forged_p))
    check(approve(f, c1.name, req1) == "BINDING_MISMATCH", "G48", "F29 needs_approval=False passed")
    (c1 / "decision.json").write_text(json.dumps(dec1))
    (c1 / "pending.json").write_text(json.dumps(pend1))

    # B1 row: switch off while waiting -> WAITING_APPROVAL, approve refused, reject ok, loop seals [6]
    policies.write_text(json.dumps({"loop_regime_search": {"mode": "off"}}))
    check(run_loop(f)[0] == "WAITING_APPROVAL", "G48", "B1 wait stopped on switch off")
    check(approve(f, c1.name, req1) == "REGIME_POLICY_CHANGED", "G48", "F06 switch off approved")
    check(reject(f, c1.name, req1) == 0, "G48", "B1 reject blocked on switch off")
    rc, w = run_loop(f)
    check(rc == 0 and [s for s, _ in w.calls] == [6]
          and jread(c1 / "cycle.json")["approval"] == "REJECTED",
          "G48", f"B1 off reject->[6] failed: rc={rc}")

    # B1 row + G5: +1 byte to policy while waiting -> approve refused, reject ok, loop seals [6]
    policies.write_text(json.dumps(policy_replay))
    c2, _d2, _p2, req2 = _propose({"cycle_id": c1.name, "request_id": req1})
    policies.write_bytes(policies.read_bytes() + b"\n")
    check(run_loop(f)[0] == "WAITING_APPROVAL", "G48", "B1 wait stopped on +1B policy")
    check(approve(f, c2.name, req2) == "REGIME_POLICY_CHANGED", "G48", "F06 +1B policy approved")
    check(reject(f, c2.name, req2) == 0, "G48", "B1 reject blocked on +1B policy")
    rc, w = run_loop(f)
    check(rc == 0 and [s for s, _ in w.calls] == [6], "G48", f"B1 +1B policy reject->[6]: {rc}")

    # B1 row: +1 byte to distributed_config.json while waiting -> reject ok, loop seals [6]
    policies.write_text(json.dumps(policy_replay))
    c3, _d3, _p3, req3 = _propose({"cycle_id": c2.name, "request_id": req2})
    cfg_bytes = config.read_bytes()
    config.write_bytes(cfg_bytes + b"\n")
    check(run_loop(f)[0] == "WAITING_APPROVAL", "G48", "B1 wait stopped on +1B config")
    check(reject(f, c3.name, req3) == 0, "G48", "B1 reject blocked on +1B config")
    rc, w = run_loop(f)
    check(rc == 0 and [s for s, _ in w.calls] == [6], "G48", f"B1 +1B config reject->[6]: {rc}")
    config.write_bytes(cfg_bytes)

    # B1 row: HALT set while waiting -> approve STOP_PRESENT, reject ok, loop pauses halt, then seals [6]
    c4, _d4, _p4, req4 = _propose({"cycle_id": c3.name, "request_id": req3})
    halt = Path(FakeWatcher(root).config.halt_file)
    halt.touch()
    check(approve(f, c4.name, req4) == "STOP_PRESENT", "G48", "F07 halt approved")
    check(reject(f, c4.name, req4) == 0, "G48", "B1 reject blocked on HALT")
    msgs_h = []
    rc, w = run_loop(f, out=msgs_h.append)
    check(rc == 0 and not w.calls and any("[LOOP] halt" in m for m in msgs_h)
          and not (c4 / "cycle.json").exists(),
          "G48", f"B1 halt after reject did not pause like main: rc={rc}, msgs={msgs_h}")
    halt.unlink()
    rc, w = run_loop(f)
    check(rc == 0 and [s for s, _ in w.calls] == [6], "G48", f"B1 post-unhalt reject->[6]: {rc}")

    # B1 rows: reject first while clean, then switch off + 1B policy before --loop
    c5, _d5, _p5, req5 = _propose({"cycle_id": c4.name, "request_id": req4})
    check(reject(f, c5.name, req5) == 0, "G48", "B1 pre-change reject failed")
    check(reject(f, c5.name, req5) == "NOT_WAITING_APPROVAL", "G48", "rejected twice")
    policies.write_text(json.dumps({"loop_regime_search": {"mode": "off"}}) + "\n")
    rc, w = run_loop(f)
    check(rc == 0 and [s for s, _ in w.calls] == [6], "G48", f"B1 reject->off+1B->[6]: {rc}")

    # G4 stale handoff after new draw
    policies.write_text(json.dumps(policy_replay))
    c6, _d6, _p6, req6 = _propose({"cycle_id": c5.name, "request_id": req5})
    publish_next(f)
    check(approve(f, c6.name, req6) == 0 and jread(c6 / "cycle.json")["state"] == "APPROVAL_STALE",
          "G48", "stale handoff on new draw failed")

    # The stale handoff leaves the new draw unread: that day runs [6]
    check(run_loop(f)[0] == 0 and jread(last_cycle(f) / "cycle.json")["state"] == "COMPLETE",
          "G48", "day after stale")

    # The link: none after a stale request; it is a note, so an older folder that is moved away or
    # a changed copy in pending.json refuses nothing, before and after the rejection
    c7, _d7, _p7, req7 = _propose(None)
    check(reject(f, c7.name, req7) == 0 and run_loop(f)[0] == 0, "G48", "reject after stale failed")
    link7 = {"cycle_id": c7.name, "request_id": req7}
    away = root / "moved_away"
    for when in ("waiting", "rejected"):
        c8, _d8, p8, req8 = _propose(link7)
        if when == "waiting":
            c7.rename(away)
            p8 = dict(p8, previous_rejected={"cycle_id": "other", "request_id": "other"})
            p8.pop("request_sha256")
            p8["request_sha256"] = W.sha256_obj(p8)
            (c8 / "pending.json").write_text(json.dumps(p8))
            check(run_loop(f)[0] == "WAITING_APPROVAL", "G48", "older folder moved: stopped waiting")
        check(reject(f, c8.name, req8) == 0, "G48", f"older folder moved ({when}): reject refused")
        if when == "rejected":
            c7.rename(away)
        rc, w = run_loop(f)
        check(rc == 0 and [s for s, _ in w.calls] == [6], "G48",
              f"older folder moved ({when}): promised [6] dropped: {rc}")
        away.rename(c7)
        link7 = {"cycle_id": c8.name, "request_id": req8}
        c7 = c8

    # ... and an older folder that is damaged or missing before the proposal gives "unknown" (it is
    # put back afterwards, so each case stands alone)
    for name, text in (("decision.json", "{"), ("decision.json", "{}"), ("approval.json", "{"),
                       ("cycle.json", "{"), ("folder", None)):
        older = last_cycle(f)
        good = None if text is None else (older / name).read_bytes()
        if name in ("cycle.json", "folder"):       # the newest cycle must stay readable
            check(run_loop_day(f), "G48", "ordinary day between failed")
        if text is None:
            older.rename(away)
        else:
            (older / name).write_text(text)
        c9, _d9, _p9, req9 = _propose("unknown")
        if text is None:
            away.rename(older)
        else:
            (older / name).write_bytes(good)
        check(reject(f, c9.name, req9) == 0 and run_loop(f)[0] == 0, "G48",
              f"reject with an unknown link failed ({name})")

    # G6: result vs audit disagree -> [6] seals COMPLETE with regime_conflict + notice; each of the
    # audit's three signs of a regime (action, step list, trigger type) is enough alone
    other = {"should_trigger": True, "trigger_type": "consecutive_misses", "action": "learning_loop"}
    for sign, cfg in (("all", {}),
                      ("steps", {"audit_trigger": other, "steps_requested": full}),
                      ("type", {"audit_trigger": dict(other, trigger_type="regime_shift")})):
        publish_next(f)
        msgs_g6 = []
        with Env(STUB_REGIME_AUDIT=json.dumps({"outcome": "no_action_needed", "omit_trigger": True, **cfg})):
            rc, w = run_loop(f, histories="pinned", out=msgs_g6.append)
        cg6 = last_cycle(f)
        dec_g6, cy_g6 = jread(cg6 / "decision.json"), jread(cg6 / "cycle.json")
        check(rc == 0 and [s for s, _ in w.calls] == [6]
              and (dec_g6.get("regime_conflict") or {}).get("reason") == "REGIME_RESULT_AUDIT_CONFLICT"
              and (cy_g6.get("regime_conflict") or {}).get("reason") == "REGIME_RESULT_AUDIT_CONFLICT"
              and any("REGIME_RESULT_AUDIT_CONFLICT" in m for m in msgs_g6),
              "G48", f"G6 conflict not recorded/logged ({sign}): rc={rc}, dec={dec_g6.get('regime_conflict')}")

    # A regime day on which nothing can be proposed: graded, noted, [6] sealed, next start ordinary.
    # The policy file changes while Chapter 13 runs, or after a kill between grading and decision;
    # a kill after the decision does not ask the policy again; the workspace names another node.
    marker = root / "loop_workspace.json"
    marker_bytes = marker.read_bytes()
    pol_bytes = json.dumps(policy_replay).encode()
    off_bytes = json.dumps({"loop_regime_search": {"mode": "off"}}).encode()
    real_grade, real_decide, real_run = W.LoopRunner.grade, W.LoopRunner.check_and_decide, \
        W.LoopRunner.run_steps

    def _killed(*_a, **_k):
        raise SimKill("G48")

    for case, new_policy, hist, reason in (
            ("during grading", pol_bytes + b"\n", "pinned", "REGIME_POLICY_CHANGED"),
            ("during grading", pol_bytes + b"\n", "step1", "REGIME_POLICY_CHANGED"),
            ("during grading", off_bytes, "pinned", "REGIME_POLICY_CHANGED"),
            ("kill before decision", pol_bytes + b"\n", "pinned", "REGIME_POLICY_CHANGED"),
            ("kill before decision", off_bytes, "step1", "REGIME_POLICY_CHANGED"),
            ("kill after decision", pol_bytes + b"\n", "pinned", "REGIME_POLICY_CHANGED"),
            ("other node", pol_bytes, "pinned", "REGIME_EXECUTION_SET"),
            ("other node", pol_bytes, "step1", "REGIME_EXECUTION_SET")):
        tag = f"{case}, {hist}, {reason}"
        policies.write_bytes(pol_bytes)
        if case == "other node":
            marker.write_text(json.dumps(dict(json.loads(marker_bytes),
                                              execution_set_nodes="localhost,rig1")))
        publish_next(f)
        msgs_h = []

        def _grade(self, cdir, ctx):
            r = real_grade(self, cdir, ctx)
            if not case.startswith("kill before"):
                policies.write_bytes(new_policy)
            return r

        W.LoopRunner.grade = _grade
        if case == "kill before decision":
            W.LoopRunner.check_and_decide = _killed
        elif case == "kill after decision":
            W.LoopRunner.run_steps = _killed
        try:
            with Env(STUB_REGIME_AUDIT="1"):
                rc, w = run_loop(f, histories=hist, out=msgs_h.append)
        finally:
            W.LoopRunner.grade, W.LoopRunner.check_and_decide, W.LoopRunner.run_steps = \
                real_grade, real_decide, real_run
        if case.startswith("kill"):
            check(rc == "KILLED" and not w.calls, "G48", f"{tag}: setup kill: {rc}")
            policies.write_bytes(new_policy if case == "kill before decision" else pol_bytes)
            rc, w = run_loop(f, histories=hist, out=msgs_h.append)
        ch = last_cycle(f)
        dec_h = jread(ch / "decision.json")
        cy_h = jread(ch / "cycle.json") if (ch / "cycle.json").exists() else {}
        check(rc == 0 and [s for s, _ in w.calls] == [6] and dec_h["steps"] == [6]
              and str(cy_h.get("state")).startswith("COMPLETE") and not (ch / "pending.json").exists()
              and (dec_h.get("regime_not_proposed") or {}).get("reason") == reason
              and cy_h.get("regime_not_proposed") == dec_h["regime_not_proposed"]
              and sum(f"REGIME_NOT_PROPOSED {reason}" in m for m in msgs_h) == 1,
              "G48", f"{tag}: rc={rc} {cy_h.get('state')}/{cy_h.get('reason')} {msgs_h}")
        marker.write_bytes(marker_bytes)
        check(run_loop_day(f), "G48", f"{tag}: the next start is not ordinary")
    return "regime proposal, B1/B2, G4/G5/G6 and cuts verified"


def g49_regime_fault_guards():
    """Unit and integration guards for switch-off regime day and all un-cut planted faults."""
    W = WL()
    full = list(W.FULL_REPLAY_STEPS)

    # F28 + switch-off regime day: seals [6], never reads mode=off as on
    f_off = make_ws("g49_off")
    (f_off["root"] / "watcher_policies.json").write_text(
        json.dumps({"loop_regime_search": {"mode": "off"}}))
    check(run_loop(f_off)[0] == 0, "G49", "off genesis failed")
    publish_next(f_off)
    with Env(STUB_REGIME_AUDIT="1"):
        rc, w = run_loop(f_off, histories="pinned")
    c_off = last_cycle(f_off)
    check(rc == 0 and [s for s, _ in w.calls] == [6]
          and jread(c_off / "decision.json")["origin"] == "routine"
          and jread(c_off / "cycle.json")["state"] == "COMPLETE"
          and not (c_off / "approval.json").exists(),
          "G49", "F28: regime day with switch off did not run routine [6]")

    # F27: allow_full stays False when regime_policy is unset
    ctx_off = jread(c_off / "context.json")
    forged_full = dict(jread(c_off / "decision.json"), steps=full, needs_approval=True,
                       request_id="req-off")
    forged_full.pop("decision_sha256")
    forged_full["decision_sha256"] = W.sha256_obj(forged_full)
    cwd = os.getcwd()
    os.chdir(f_off["root"])
    try:
        bad = runner(f_off)._decision_binding(str(c_off), ctx_off, forged_full)
        check(W.unbound_code(bad) == "STEPS_NOT_ALLOWED_V1", "G49",
              f"F27: allow_full leaked into off mode: {bad}")
    finally:
        os.chdir(cwd)

    # F31: resumed [6] under regime_policy refuses tampered decision even after SEALED
    f_f31 = make_ws("g49_f31")
    (f_f31["root"] / "watcher_policies.json").write_text(
        json.dumps({"loop_regime_search": {"mode": "replay"}}))
    check(run_loop(f_f31)[0] == 0, "G49", "f31 genesis failed")
    publish_next(f_f31)
    rc, _ = run_loop(f_f31, FakeWatcher(f_f31["root"], {6: "ok_then_kill"}))
    check(rc == "KILLED", "G49", f"F31 setup kill expected KILLED, got {rc}")
    c31 = last_cycle(f_f31)
    d31 = jread(c31 / "decision.json")
    d31_bad = dict(d31, c13_outcome="tampered")
    d31_bad.pop("decision_sha256")
    d31_bad["decision_sha256"] = W.sha256_obj(d31_bad)
    (c31 / "decision.json").write_text(json.dumps(d31_bad))
    rc, _ = run_loop(f_f31)
    check(rc == 1 and jread(c31 / "cycle.json")["state"] == "STOPPED", "G49",
          f"F31: resumed sealed [6] did not stop on tampered decision: rc={rc}")

    # Retained trigger/audit/history/binding guards on a live waiting cycle
    f = make_ws("g49")
    root = f["root"]
    (root / "watcher_policies.json").write_text(
        json.dumps({"loop_regime_search": {"mode": "replay"}}))
    check(run_loop(f)[0] == 0, "G49", "reg genesis failed")
    publish_next(f)
    with Env(STUB_REGIME_AUDIT="1"):
        rc, _ = run_loop(f, histories="pinned")
    check(rc == 0, "G49", "reg proposal failed")
    cd = last_cycle(f)
    ctx = jread(cd / "context.json")
    res_bytes = (cd / "c13_result.json").read_bytes()
    res = json.loads(res_bytes)
    res_sha = sha256_bytes(res_bytes)
    dec_bytes = (cd / "decision.json").read_bytes()
    dec = json.loads(dec_bytes)
    pend_bytes = (cd / "pending.json").read_bytes()
    pend = json.loads(pend_bytes)
    req = pend["request_id"]
    audit_bytes = (cd / "c13_request_audit_only.json").read_bytes()
    audit = json.loads(audit_bytes)
    trig = res["result"]["steps"]["triggers"]

    def _rehash_res(obj):
        c = dict(obj)
        c.pop("payload_sha256")
        c["payload_sha256"] = W.c13_payload_sha256(c)
        return c

    # F32: direct eligibility arm mismatch
    res_arm = _rehash_res({**res, "sealed": {**res["sealed"],
                           "due_grade": {**res["sealed"]["due_grade"], "arm_id": "other_arm"}}})
    check(W.regime_grade_eligible(ctx, res_arm) is False, "G49",
          "F32: regime_grade_eligible ignored arm mismatch")

    os.chdir(root)
    try:
        r = runner(f, FakeWatcher(root))
        # F01: run_steps refuses FULL_REPLAY_STEPS
        ok_f01, st_f01, rc_f01 = r.run_steps(str(cd), ctx, list(full), approval=True)
        check(not ok_f01 and st_f01 == 1 and rc_f01 == "REGIME_DISPATCH_UNAVAILABLE"
              and not r.watcher.calls,
              "G49", f"F01: run_steps did not refuse full list: {(ok_f01, st_f01, rc_f01)}")

        # F14: wrong trigger_type must stay [6]
        res_f14 = _rehash_res({**res, "result": {"steps": {"triggers": {
            "should_trigger": True, "trigger_type": "consecutive_misses", "action": "full_pipeline"}}}})
        d_f14 = r._replay_decision(str(cd), ctx, res_f14, W.sha256_obj(res_f14))
        check(d_f14["steps"] == [6] and d_f14["needs_approval"] is False, "G49",
              f"F14: wrong trigger_type produced {d_f14['steps']}")

        # F15: wrong action must stay [6]
        res_f15 = _rehash_res({**res, "result": {"steps": {"triggers": {
            "should_trigger": True, "trigger_type": "regime_shift", "action": "learning_loop"}}}})
        d_f15 = r._replay_decision(str(cd), ctx, res_f15, W.sha256_obj(res_f15))
        check(d_f15["steps"] == [6] and d_f15["regime_conflict"]["reason"] == "REGIME_RESULT_AUDIT_CONFLICT",
              "G49", f"F15: wrong action produced {d_f15['steps']}")

        # F22: real trigger conflicts with matching [3, 5, 6] fixture AND gate rebuild
        fx_path = fixture_file(f, [3, 5, 6])
        ctx_fx = dict(ctx, fixture={"pinned_path": fx_path,
                                    "sha256": sha256_bytes(Path(fx_path).read_bytes())})
        for tag_c, bad_ctx in (("fixture", ctx_fx), ("rebuild", dict(ctx, gate={"rebuild": True}))):
            try:
                r._replay_decision(str(cd), bad_ctx, res, res_sha)
            except W.LoopRefusal as exc:
                check(exc.code == "REGIME_REQUEST_CONFLICT", "G49", f"F22 {tag_c}: {exc.code}")
            else:
                check(False, "G49", f"F22 {tag_c} did not conflict with real trigger")

        # F16: a remote execution set is never proposed ([6], noted), and refused on approval
        old_esn = r.ws.marker["execution_set_nodes"]
        r.ws.marker["execution_set_nodes"] = ["rig2"]
        try:
            d_f16 = r._replay_decision(str(cd), ctx, res, res_sha)
            check(d_f16["steps"] == [6] and d_f16["needs_approval"] is False
                  and d_f16["regime_not_proposed"]["reason"] == "REGIME_EXECUTION_SET",
                  "G49", f"F16: remote execution set proposed {d_f16['steps']}")
            try:
                r._replay_decision(str(cd), ctx, res, res_sha, saved=dec, check_policy=True)
            except W.LoopRefusal as exc:
                check(exc.code == "REGIME_EXECUTION_SET", "G49", f"F16: {exc.code}")
            else:
                check(False, "G49", "F16: remote execution set accepted on approval")
        finally:
            r.ws.marker["execution_set_nodes"] = old_esn

        # F17: _replay_decision without pinned histories must fall back to [6] REGIME_HISTORIES_REQUIRED
        d_f17 = r._replay_decision(str(cd), dict(ctx, histories={"mode": "step1"}), res, res_sha)
        check(d_f17["steps"] == [6] and d_f17["regime_not_proposed"]["reason"] == "REGIME_HISTORIES_REQUIRED",
              "G49", "F17: unpinned histories did not record REGIME_HISTORIES_REQUIRED")
        # ... and such a day still checks its audit evidence
        res_m15 = _rehash_res({**res, "approval_request": {**res["approval_request"], "sha256": "0" * 64}})
        try:
            r._replay_decision(str(cd), dict(ctx, histories={"mode": "step1"}), res_m15, res_sha)
        except W.LoopRefusal as exc:
            check(exc.code == "REGIME_AUDIT_UNBOUND", "G49", f"step1 day, audit digest: {exc.code}")
        else:
            check(False, "G49", "step1 day did not check its audit")
    finally:
        os.chdir(cwd)

    # F18: changed pinned history refused
    tr_path = cd / "train_history.json"
    tr_bytes = tr_path.read_bytes()
    tr_path.write_bytes(tr_bytes + b"\n")
    check(approve(f, cd.name, req) == "REGIME_HISTORIES_CHANGED", "G49",
          "F18: changed pinned history accepted")
    tr_path.write_bytes(tr_bytes)

    # F08: audit digest mismatch refused
    ap_path = cd / "c13_request_audit_only.json"
    ap_path.write_bytes(audit_bytes + b"\n")
    check(approve(f, cd.name, req) == "REGIME_AUDIT_UNBOUND", "G49", "F08: audit digest unchecked")
    ap_path.write_bytes(audit_bytes)

    # F09, F10, F11: audit context / pid / evaluation mismatches (recomputing approval_request sha)
    for tag_a, mut in (
        ("F09", {"audit_context": {"loop_cycle_id": "cyc_other"}}),
        ("F10", {"pid": audit["pid"] + 1}),
        ("F11", {"evaluation": {**trig, "window_decay": 999}}),
    ):
        a_mod = dict(audit, **mut)
        ap_path.write_text(json.dumps(a_mod))
        r_mod = _rehash_res({**res, "approval_request": {
            **res["approval_request"], "sha256": sha256_bytes(ap_path.read_bytes())}})
        (cd / "c13_result.json").write_text(json.dumps(r_mod))
        check(approve(f, cd.name, req) == "REGIME_AUDIT_UNBOUND", "G49",
              f"{tag_a}: mismatched audit field accepted")
    ap_path.write_bytes(audit_bytes)
    (cd / "c13_result.json").write_bytes(res_bytes)

    # F13: child journal match required
    ch_path = cd / "children.jsonl"
    ch_bytes = ch_path.read_bytes()
    lines = [json.loads(ln) for ln in ch_bytes.decode("utf-8").splitlines() if ln.strip()]
    for e in lines:
        if e.get("event") == "started" and isinstance(e.get("pid"), int):
            e["pid"] = e["pid"] + 99
    ch_path.write_text("\n".join(json.dumps(e) for e in lines) + "\n")
    check(approve(f, cd.name, req) == "REGIME_AUDIT_UNBOUND", "G49",
          "F13: missing child journal match accepted")
    ch_path.write_bytes(ch_bytes)

    # F12: durable grade required
    pg_path = f["led"] / "pool_grades.jsonl"
    pg_bytes = pg_path.read_bytes()
    pg_path.write_text("")
    check(approve(f, cd.name, req) == "REGIME_AUDIT_UNBOUND", "G49",
          "F12: missing durable grade accepted")
    pg_path.write_bytes(pg_bytes)

    # F26: pending origin or schema mismatch refused (even with valid request_sha256)
    for field in ("origin", "schema"):
        p_f26 = dict(pend, **{field: "replay_fixture"})
        p_f26.pop("request_sha256")
        p_f26["request_sha256"] = W.sha256_obj(p_f26)
        (cd / "pending.json").write_text(json.dumps(p_f26))
        check(approve(f, cd.name, req) == "BINDING_MISMATCH", "G49",
              f"F26: pending {field} mismatch passed")
    (cd / "pending.json").write_bytes(pend_bytes)

    # F24: rehashed saved [3, 5, 6] decision differs from its [1..6] source
    d_f24 = dict(dec, steps=[3, 5, 6])
    d_f24.pop("decision_sha256")
    d_f24["decision_sha256"] = W.sha256_obj(d_f24)
    p_f24 = dict(pend, steps=[3, 5, 6], decision_sha256=d_f24["decision_sha256"])
    p_f24.pop("request_sha256")
    p_f24["request_sha256"] = W.sha256_obj(p_f24)
    (cd / "decision.json").write_text(json.dumps(d_f24))
    (cd / "pending.json").write_text(json.dumps(p_f24))
    check(approve(f, cd.name, req) == "BINDING_MISMATCH", "G49",
          "F24: forged [3, 5, 6] decision passed without source match")
    (cd / "decision.json").write_bytes(dec_bytes)
    (cd / "pending.json").write_bytes(pend_bytes)
    return "switch off and all retained planted faults guarded"


def g50_seal_without_decision():
    """Attack s776a B2: decision.json damaged or missing after Step 6 started. A finished, partial or
    foreign seal is never followed by another Step 6; nothing sealed goes on as before.
    Read s792a: also without pre_seal.json; a refusal names the file that must be put back."""
    class ForeignKill(FakeWatcher):
        def _step6(self, params, mode):
            super()._step6(params, "foreign")
            raise SimKill("after a foreign seal")

    def _lost(name, mode, how, regime=None, also=()):
        """One finished day, then a day killed in Step 6 whose decision.json is lost."""
        f = make_ws(f"g50_{name}")
        if regime:
            (f["root"] / "watcher_policies.json").write_text(
                json.dumps({"loop_regime_search": {"mode": regime}}))
        if name != "first_day":
            check(run_loop(f)[0] == 0, "G50", f"{name}: first day")
            publish_next(f)
        w = (ForeignKill(f["root"]) if mode == "foreign" else FakeWatcher(f["root"], {6: mode}))
        with Env(**({"STUB_REGIME_AUDIT": "1"} if regime else {})):
            check(run_loop(f, w)[0] == "KILLED", "G50", f"{name}: fixture")
        c = last_cycle(f)
        check((c / "pre_seal.json").is_file() and not (c / "cycle.json").exists(), "G50",
              f"{name}: fixture records")
        if how == "missing":
            (c / "decision.json").unlink()
        elif how == "damaged":
            (c / "decision.json").write_text("{")
        for p in also:
            (f["led"] / p if p == "pool_grades.jsonl" else c / p).unlink()
        return f, c, f["led"] / "sealed_pools.jsonl"

    def _refused(name, f, path):
        """One start: refused, the file named, no Step 6, nothing written."""
        def _tree():
            return {str(p): (p.stat().st_mtime_ns, p.stat().st_size) for p in f["root"].rglob("*")
                    if p.is_file() and p.name != ".loop_workspace.claim"}
        before, w, cwd, text = _tree(), FakeWatcher(f["root"]), os.getcwd(), "not refused"
        os.chdir(f["root"])
        try:
            runner(f, w).run()
        except WL().LoopRefusal as e:
            text = f"{e.code} {e.detail}"
        except OSError as e:
            text = f"a crash, not a refusal: {e}"
        finally:
            os.chdir(cwd)
        check(text.startswith("CYCLE_RECORD_UNREADABLE") and not w.calls and _tree() == before,
              "G50", f"{name}: {text} {w.calls}")
        check(f"Put {path} back exactly as it was" in text and "must both be whole" in text
              and "Do not delete either file." in text and text.index("workspace for good")
              < text.index("start --loop again"), "G50", f"{name}: words: {text}")

    def _stops(name, mode, how, reason, regime=None, also=()):
        f, c, led = _lost(name, mode, how, regime, also)
        before, msgs = led.read_bytes(), []
        rc, w = run_loop(f, out=msgs.append)
        cy, text = cycle_state(f), "\n".join(msgs)
        check(rc == 1 and not w.calls and led.read_bytes() == before, "G50",
              f"{name}: Step 6 ran again or the ledger changed: {rc} {w.calls}")
        check(cy["state"] == "STOPPED" and cy["reason"] == reason and cy["hand_on"] is None
              and cy["seal"]["arms"], "G50", f"{name}: {cy['state']} {cy['reason']}")
        audit = c / "c13_request_audit_only.json"
        check(cy.get("audit_request_ref") == ({"path": str(audit), "sha256": sha256_bytes(
            audit.read_bytes())} if regime else None), "G50",
              f"{name}: audit link {cy.get('audit_request_ref')}")
        check("Step 6 was not run again" in text and "stopped for good" in text
              and "new workspace" in text and "watcher_agent.py" not in text, "G50",
              f"{name}: printed {text}")
        rc, w = run_loop(f)
        check(rc == "LATEST_CYCLE_STOPPED" and not w.calls and led.read_bytes() == before, "G50",
              f"{name}: later start {rc}")
        return before

    for name, how, regime in (("damaged", "damaged", None), ("missing", "missing", None),
                              ("first_day", "missing", None), ("regime_on", "missing", "replay"),
                              ("regime_off", "damaged", "off")):
        raw = _stops(name, "ok_then_kill", how, "grade_without_decision", regime)
        rows = [json.loads(x) for x in raw.splitlines()]
        keys = [json.dumps(r["target"], sort_keys=True) + r["arm_id"] for r in rows]
        check(len(keys) == len(set(keys)) == (1 if name == "first_day" else 2), "G50",
              f"{name}: not one ledger line per draw")
    _stops("abstained", "abstain_then_kill", "missing", "grade_without_decision")
    _stops("partial", "ledger_no_receipts", "missing", "partial_seal")
    _stops("foreign", "foreign", "missing", "readback_mismatch")
    # B1: pre_seal.json lost as well. R01: the result and the grade lost as well
    for name, mode, reason, also in (
            ("no_pre_seal", "ok_then_kill", "grade_without_decision", ("pre_seal.json",)),
            ("first_day", "ok_then_kill", "grade_without_decision", ("pre_seal.json",)),
            ("no_pre_seal_abstained", "abstain_then_kill", "grade_without_decision",
             ("pre_seal.json",)),
            ("no_pre_seal_partial", "ledger_no_receipts", "partial_seal", ("pre_seal.json",)),
            ("no_result", "ok_then_kill", "grade_without_decision",
             ("c13_result.json", "pool_grades.jsonl"))):
        _stops(name, mode, "missing", reason, also=also)

    # Step 6 had not sealed: the decision is made again and [6] seals once, as before
    for also in ((), ("pre_seal.json",)):
        f, c, led = _lost("unsealed", "killed_unsealed", "missing", also=also)
        rc, w = run_loop(f)
        check(rc == 0 and [s for s, _ in w.calls] == [6] and cycle_state(f)["state"] == "COMPLETE"
              and len(led.read_bytes().splitlines()) == 2, "G50", f"unsealed: {rc} {w.calls}")

    # no pre_seal.json: Step 6 never started; as before
    f = make_ws("g50_no_boundary")
    real = WL().write_pre_seal_boundary

    def _kill(*_a):
        raise SimKill("before the boundary")
    WL().write_pre_seal_boundary = _kill
    try:
        check(run_loop(f)[0] == "KILLED", "G50", "no boundary: fixture")
    finally:
        WL().write_pre_seal_boundary = real
    (last_cycle(f) / "decision.json").unlink()
    rc, w = run_loop(f)
    check(rc == 0 and [s for s, _ in w.calls] == [6] and cycle_state(f)["state"] == "COMPLETE",
          "G50", f"no boundary: {rc} {w.calls}")

    # unreadable records: refused, nothing written; readable again: the seal is found
    f, c, led = _lost("unreadable", "ok_then_kill", "missing")
    bnd = (c / "pre_seal.json").read_bytes()
    for bad in (b"{", b"null", b"{}", b"[1]", b'{"ledger": {}}'):
        (c / "pre_seal.json").write_bytes(bad)
        _refused(f"pre_seal.json {bad}", f, c / "pre_seal.json")
    # F3: a folder or a dead link in its place is not "missing"
    (c / "pre_seal.json").unlink()
    (c / "pre_seal.json").mkdir()
    _refused("pre_seal.json is a folder", f, c / "pre_seal.json")
    (c / "pre_seal.json").rmdir()
    (c / "pre_seal.json").symlink_to(c / "nowhere.json")
    _refused("pre_seal.json is a dead link", f, c / "pre_seal.json")
    (c / "pre_seal.json").unlink()
    (c / "pre_seal.json").write_bytes(bnd)
    led.chmod(0)
    _refused("ledger may not be read", f, led)
    led.chmod(0o644)
    check(run_loop(f)[0] == 1 and cycle_state(f)["reason"] == "grade_without_decision", "G50",
          "pre_seal.json put back: the seal was not found")
    f, c, led = _lost("first_day", "ok_then_kill", "missing")
    raw = led.read_bytes()
    led.unlink()
    _refused("first day's ledger gone", f, led)
    led.write_bytes(raw)
    check(run_loop(f)[0] == 1 and cycle_state(f)["reason"] == "grade_without_decision", "G50",
          "ledger put back: the seal was not found")
    f, c, led = _lost("unsealed", "killed_unsealed", "missing")
    rcp = Path(PC().receipts_path(str(led)))
    rcp.write_bytes(rcp.read_bytes()[:-5])
    _refused("receipts file cut", f, rcp)

    # G1: decision.json is there but may not be read: refused; readable again: the cycle goes on
    for mode, steps in (("ok_then_kill", []), ("killed_unsealed", [6])):
        f, c, led = _lost("no_right", mode, "whole")
        (c / "decision.json").chmod(0)
        _refused(f"decision.json may not be read, {mode}", f, c / "decision.json")
        (c / "decision.json").chmod(0o644)
        rc, w = run_loop(f)
        check(rc == 0 and [s for s, _ in w.calls] == steps
              and cycle_state(f)["state"].startswith("COMPLETE") and cycle_state(f)["decision_sha256"]
              and len(led.read_bytes().splitlines()) == 2 and run_loop_day(f), "G50",
              f"decision.json readable again, {mode}: {rc} {w.calls}")

    # F4, F5: the same on a day that waits for a person, and on a day a person has rejected
    for answered in (False, True):
        name = "rejected day" if answered else "waiting day"
        f = make_ws(f"g50_no_right_{'rejected' if answered else 'waiting'}")
        (f["root"] / "watcher_policies.json").write_text(
            json.dumps({"loop_regime_search": {"mode": "replay"}}))
        check(run_loop(f, histories="pinned")[0] == 0, "G50", f"{name}: first day")
        publish_next(f)
        with Env(STUB_REGIME_AUDIT="1"):
            rc, w = run_loop(f, histories="pinned")
        c = last_cycle(f)
        check((c / "pending.json").is_file() and not w.calls, "G50", f"{name}: fixture {rc}")
        if answered:
            check(reject(f, c.name, jread(c / "pending.json")["request_id"]) == 0, "G50",
                  f"{name}: fixture reject")
        (c / "decision.json").chmod(0)
        _refused(f"decision.json may not be read, {name}", f, c / "decision.json")
        (c / "decision.json").chmod(0o644)
        rc, w = run_loop(f, histories="pinned")
        good = ((rc == 0 and [s for s, _ in w.calls] == [6] and cycle_state(f)["state"] == "COMPLETE")
                if answered else
                (rc == "WAITING_APPROVAL" and not w.calls and not (c / "cycle.json").exists()))
        check(good, "G50", f"decision.json readable again, {name}: {rc} {w.calls}")
    return "one seal per draw, also without pre_seal.json; unsealed goes on as before"


def _answered_day(name, mode, regime=True):
    """One finished day, then a day killed in Step 6. regime: a rejected request."""
    f = make_ws(name)
    if regime:
        (f["root"] / "watcher_policies.json").write_text(
            json.dumps({"loop_regime_search": {"mode": "replay"}}))
    check(run_loop(f, histories="pinned")[0] == 0, name, "first day")
    publish_next(f)
    if regime:
        with Env(STUB_REGIME_AUDIT="1"):
            run_loop(f, histories="pinned")
        c = last_cycle(f)
        check(reject(f, c.name, jread(c / "pending.json")["request_id"]) == 0, name, "reject")
    w = FakeWatcher(f["root"], {6: mode})
    check(run_loop(f, w, histories="pinned")[0] == "KILLED", name, "fixture kill")
    return f, last_cycle(f), f["led"] / "sealed_pools.jsonl"


def _files(f):
    return {str(p): (p.stat().st_mtime_ns, p.stat().st_size) for p in f["root"].rglob("*")
            if p.is_file() and p.name != ".loop_workspace.claim"}


def g51_one_read_error_is_not_a_lost_record():
    """Beta X-M1-ITEM27 R1, finding 2: one error at each read of a whole decision.json (and of
    pre_seal.json on an answered day) at a sealed cycle; the next clean start completes the cycle."""
    real, seen = Path.read_bytes, []
    for regime, names in ((False, ("decision.json",)), (True, ("decision.json", "pre_seal.json"))):
        for name in names:
            nth = 0
            while True:
                nth += 1
                tag = f"{'answered' if regime else 'ordinary'} day, {name}, read {nth}"
                f, c, led = _answered_day("g51", "ok_then_kill", regime)
                before, n = _files(f), {"reads": 0}

                def _read(p):
                    if p == c / name:
                        n["reads"] += 1
                        if n["reads"] == nth:
                            raise OSError(5, "Input/output error", str(p))
                    return real(p)
                Path.read_bytes = _read
                try:
                    rc, w = run_loop(f, histories="pinned")
                finally:
                    Path.read_bytes = real
                if n["reads"] < nth:
                    break
                check(rc == "CYCLE_RECORD_UNREADABLE" and not w.calls and _files(f) == before,
                      "G51", f"{tag}: {rc} {(cycle_state(f) or {}).get('reason')}")
                rc, w = run_loop(f, histories="pinned")
                cy = cycle_state(f)
                rows = [json.loads(x) for x in led.read_bytes().splitlines()]
                check(rc == 0 and not w.calls and cy["state"] == "COMPLETE_RECOVERED"
                      and cy["decision_sha256"] == jread(c / "decision.json")["decision_sha256"]
                      and sum(r["target"]["date"] == cy["target_draw"]["date"] and r["target"]["session"]
                              == cy["target_draw"]["session"] for r in rows) == 1 and run_loop_day(f),
                      "G51", f"{tag}, clean start: {rc} {cy}")
                seen.append(tag)
            check(nth == 2, "G51", f"{name} was read {nth - 1} times, not once")
    # missing and malformed stay as they are
    for text in (None, "{", "\xff"):
        f, c, led = _answered_day("g51", "ok_then_kill", False)
        (c / "decision.json").unlink() if text is None else \
            (c / "decision.json").write_bytes(text.encode("latin-1"))
        check(run_loop(f)[0] == 1 and cycle_state(f)["reason"] == "grade_without_decision", "G51",
              f"decision.json {text!r}")
    return f"{len(seen)} read errors, each refused and then recovered"


def g52_audit_that_may_not_be_read():
    """Beta X-M1-ITEM27 R1, finding 4: a seal without a decision, and the audit may not be read."""
    f = make_ws("g52")
    check(run_loop(f)[0] == 0, "G52", "first day")
    publish_next(f)
    with Env(STUB_REGIME_AUDIT="1"):
        check(run_loop(f, FakeWatcher(f["root"], {6: "ok_then_kill"}))[0] == "KILLED", "G52", "kill")
    c = last_cycle(f)
    (c / "decision.json").unlink()
    audit = c / "c13_request_audit_only.json"
    before, cwd, w, text = _files(f), os.getcwd(), FakeWatcher(f["root"]), "not refused"
    audit.chmod(0)
    os.chdir(f["root"])
    try:
        runner(f, w).run()
    except WL().LoopRefusal as e:
        text = f"{e.code} {e.detail}"
    except OSError as e:
        text = f"a crash, not a refusal: {e}"
    finally:
        os.chdir(cwd)
    check(text.startswith("CYCLE_RECORD_UNREADABLE") and f"Put {audit} back" in text
          and not w.calls and _files(f) == before, "G52", f"{text} {w.calls}")
    audit.chmod(0o644)
    rc, w = run_loop(f)
    cy = cycle_state(f)
    check(rc == 1 and not w.calls and cy["reason"] == "grade_without_decision"
          and cy["audit_request_ref"]["sha256"] == sha256_bytes(audit.read_bytes()), "G52", f"{rc} {cy}")
    return "refused and named; readable again: the stop is written with the audit"


def g53_words_in_betas_sequence():
    """Beta X-M1-ITEM27 R1, finding 3: halt, rejection, the draw is out, the halt is lifted. The
    printed words are held against what the loop then does."""
    def _waiting_day(name):
        f = make_ws(name)
        (f["root"] / "watcher_policies.json").write_text(
            json.dumps({"loop_regime_search": {"mode": "replay"}}))
        check(run_loop(f, histories="pinned")[0] == 0, "G53", "first day")
        publish_next(f)
        msgs = []
        with Env(STUB_REGIME_AUDIT="1"):
            run_loop(f, histories="pinned", out=msgs.append)
        c = last_cycle(f)
        halt = Path(FakeWatcher(f["root"]).config.halt_file)
        halt.touch()
        return f, c, jread(c / "pending.json")["request_id"], halt, "\n".join(msgs)

    f, c, req, halt, text = _waiting_day("g53_left_waiting")
    order = ["A rejection can stop the loop for good", "every new start is refused",
             "Do not reject while the loop is stopped by a stop switch",
             "when the seal cannot be finished before the next draw is out", "Leave the request waiting",
             "again with the same options as before", "--reject-loop",
             "must print this cycle as COMPLETE before the next draw is out",
             "start nothing and show the cycle to the operator", "do not use the reject line",
             "--approve-loop", "Then start --loop again with the same options as before",
             "put the file back exactly as it was", "docs/WATCHER_HALT_RUNBOOK.md"]
    flat, at = text.replace("\n", " "), -1
    for words in order:
        new = flat.find(words, at + 1)
        check(new > at, "G53", f"missing or out of order: {words!r} in {text}")
        at = new
    check("take the stop switch away" not in flat and (CODE / order[-1]).is_file(), "G53", text)
    # as the words say: left waiting, stale once the draw is out, then the loop goes on
    check(approve(f, c.name, req) == "STOP_PRESENT", "G53", "halt: not refused")
    publish_next(f)
    halt.unlink()
    check(approve(f, c.name, req) == 0 and cycle_state(f)["state"] == "APPROVAL_STALE", "G53", "stale")
    rc, w = run_loop(f, histories="pinned")
    check(rc == 0 and [s for s, _ in w.calls] == [6] and cycle_state(f)["state"] == "COMPLETE",
          "G53", f"the day after a stale request: {rc}")
    # against the words: rejected during the halt
    f, c, req, halt, _text = _waiting_day("g53_rejected")
    msgs, cwd = [], os.getcwd()
    os.chdir(f["root"])
    try:
        check(runner(f, out=msgs.append).reject(c.name, req, "selftest") == 0, "G53", "reject")
    finally:
        os.chdir(cwd)
    said = msgs[-1].replace("\n", " ")
    check("same options as before" in said and order[7] in said and order[8] in said
          and "seals [6] once" not in said, "G53", f"after the rejection: {msgs}")
    msgs = []
    rc, w = run_loop(f, histories="pinned", out=msgs.append)
    check(rc == 0 and not w.calls and not any("COMPLETE" in m for m in msgs), "G53", f"halt: {msgs}")
    publish_next(f)
    halt.unlink()
    check(approve(f, c.name, req) == "NOT_WAITING_APPROVAL", "G53", "a rejected request was marked")
    got = []
    for _ in range(3):              # what "start nothing" keeps a person from
        rc, w = run_loop(f, histories="pinned")
        got.append((rc, (cycle_state(f) or {}).get("reason")))
    check(got == [(0, "sealed"), (1, "grade_not_counted"), ("LATEST_CYCLE_STOPPED",
                                                              "grade_not_counted")], "G53", str(got))
    return "left waiting: goes on; rejected during a halt: stops for good, as the words say"


def g54_both_records_lost():
    """Beta X-M1-ITEM27 R1, Q1: decision.json and pre_seal.json gone, and the ledger holds this draw
    from another dataset version: no Step 6, the stop a whole pre_seal.json gives too. A line of an
    earlier draw stops nothing."""
    f = make_ws("g54")
    check(run_loop(f)[0] == 0, "G54", "first day")
    publish_next(f)

    class ForeignKill(FakeWatcher):
        def _step6(self, params, mode):
            super()._step6(params, mode)
            raise SimKill("after the seal")
    check(run_loop(f, ForeignKill(f["root"], {6: "foreign"}))[0] == "KILLED", "G54", "fixture")
    c = last_cycle(f)
    kept = ("decision.json", "pre_seal.json")
    for n in kept:
        (c / n).unlink()
    rc, w = run_loop(f)
    rows = (f["led"] / "sealed_pools.jsonl").read_bytes().splitlines()
    check(rc == 1 and not w.calls and cycle_state(f)["reason"] == "readback_mismatch"
          and len(rows) == 2, "G54", f"{rc} {w.calls} {len(rows)} lines")
    # nothing sealed: an ordinary restart, also behind the seals of two other draws
    f = make_ws("g54_unsealed")
    check(run_loop(f)[0] == 0 and run_loop_day(f), "G54", "two days")
    publish_next(f)
    check(run_loop(f, FakeWatcher(f["root"], {6: "killed_unsealed"}))[0] == "KILLED", "G54", "kill")
    for n in kept:
        (last_cycle(f) / n).unlink()
    rc, w = run_loop(f)
    check(rc == 0 and [s for s, _ in w.calls] == [6] and cycle_state(f)["state"] == "COMPLETE"
          and len((f["led"] / "sealed_pools.jsonl").read_bytes().splitlines()) == 3, "G54", f"{rc}")
    return "another version's seal is never followed by a second; nothing sealed goes on as before"


def _with_read_error(path, nth, start):
    """start() with one EIO at the nth read of path. (its result, reads seen)"""
    real, n = Path.read_bytes, {"reads": 0}

    def _read(p):
        if str(p) == str(path):
            n["reads"] += 1
            if n["reads"] == nth:
                raise OSError(5, "Input/output error", str(p))
        return real(p)
    Path.read_bytes = _read
    try:
        return start(), n["reads"]
    finally:
        Path.read_bytes = real


def _each_read_refused(tag, make, name, reads, last, wrote=None):
    """One read error at each read of cycle record `name`: refused, nothing written, no Step 6; the next
    clean start does what it does without the error. make() -> f; last = (rc, steps, state). wrote =
    (read, files): what the same start had already written before the error at that read."""
    for nth in range(1, reads + 2):
        f = make()
        c, before = last_cycle(f), _files(f)
        (rc, w), n = _with_read_error(c / name, nth, lambda: run_loop(f, histories="pinned"))
        if n < nth:
            break
        new = {k for k, v in _files(f).items() if before.get(k) != v} | (set(before) - set(_files(f)))
        check(rc == "CYCLE_RECORD_UNREADABLE" and not w.calls
              and {Path(k).name for k in new} == set(wrote[1] if wrote and wrote[0] == nth else ()), tag,
              f"{name}, read {nth}: {rc} {w.calls} {(cycle_state(f) or {}).get('reason')} {new}")
        rc, w = run_loop(f, histories="pinned")
        cy = cycle_state(f) or {}
        check((rc, [s for s, _ in w.calls], cy.get("state")) == last, tag,
              f"{name}, read {nth}, clean start: {rc} {w.calls} {cy}")
        rows = [json.loads(x)["target"] for x in
                (f["led"] / "sealed_pools.jsonl").read_bytes().splitlines()]
        check(all(rows.count(t) == 1 for t in rows), tag, f"{name}, read {nth}: two lines")
    check(nth == reads + 1, tag, f"{name} was read {nth - 1} times, not {reads}")
    return reads


def _foreign_day(name, regime=False):
    """Like _answered_day, but Step 6 sealed the draw from another dataset version."""
    real = FakeWatcher._step6

    def _step6(self, params, mode):
        rc = real(self, params, mode)
        if mode == "foreign":
            raise SimKill("after a foreign seal")
        return rc
    FakeWatcher._step6 = _step6
    try:
        return _answered_day(name, "foreign", regime)
    finally:
        FakeWatcher._step6 = real


def _switch_on_day(name, mode, regime_day=False):
    """The switch is on. One finished day, then a day killed: a name = just before that record is
    written, else a Step 6 mode. regime_day: that day proposes a full rerun (mode None: it waits)."""
    f = make_ws(name)
    (f["root"] / "watcher_policies.json").write_text(
        json.dumps({"loop_regime_search": {"mode": "replay"}}))
    check(run_loop(f, histories="pinned")[0] == 0, name, "first day")
    publish_next(f)
    W, w = WL(), FakeWatcher(f["root"], {6: mode or "ok"})
    real = W.write_json_atomic

    def _write(p, o):
        if os.path.basename(str(p)) == mode:
            raise SimKill(mode)
        return real(p, o)
    W.write_json_atomic = _write
    try:
        with Env(**({"STUB_REGIME_AUDIT": "1"} if regime_day else {})):
            rc = run_loop(f, w, histories="pinned")[0]
    finally:
        W.write_json_atomic = real
    check(rc == ("KILLED" if mode else 0) and cycle_state(f) is None, name, f"fixture: {rc}")
    return f


def g55_result_read_error():
    """Limit 35: with the switch on, an error reading c13_result.json is refused at each of its reads."""
    sealed, runs = (0, [], "COMPLETE_RECOVERED"), (0, [6], "COMPLETE")
    waits, n = ("WAITING_APPROVAL", [], None), 0
    for make, reads, last, *wrote in (
            (lambda: _switch_on_day("g55", "ok_then_kill"), 1, sealed),
            (lambda: _switch_on_day("g55", "killed_unsealed"), 2, runs),
            (lambda: _switch_on_day("g55", "decision.json"), 3, runs,
             (3, ("decision.json", "grade_check.json"))),
            (lambda: _answered_day("g55", "killed_unsealed")[0], 1, runs),
            (lambda: _switch_on_day("g55", "pending.json", True), 1, (0, [], None)),
            (lambda: _switch_on_day("g55", None, True), 1, waits)):
        n += _each_read_refused("G55", make, "c13_result.json", reads, last, *wrote)
    # the two commands: refused by name, no refusal line written, and the request still waits
    for command in (approve, reject):
        f = _switch_on_day("g55", None, True)
        c = last_cycle(f)
        req, before = jread(c / "pending.json")["request_id"], _files(f)
        rc, _n = _with_read_error(c / "c13_result.json", 1, lambda: command(f, c.name, req))
        check(rc == "CYCLE_RECORD_UNREADABLE" and _files(f) == before, "G55", f"{command}: {rc}")
        check(run_loop(f, histories="pinned")[0] == "WAITING_APPROVAL", "G55", "no longer waits")
    # missing and malformed stay as they are
    for text in (None, "{"):
        f = _switch_on_day("g55", "ok_then_kill")
        p = last_cycle(f) / "c13_result.json"
        p.unlink() if text is None else p.write_text(text)
        check(run_loop(f, histories="pinned")[0] == 1
              and cycle_state(f)["reason"] == "BINDING_MISMATCH", "G55", f"c13_result.json {text!r}")
    return f"{n} read errors, each refused and then settled"


def g56_no_second_seal_without_boundary():
    """Limit 36: decision.json whole. An error reading pre_seal.json is refused; missing or malformed,
    a seal of another version is found all the same; nothing sealed goes on as before."""
    n = 0
    for mode, last in (("ok_then_kill", (0, [], "COMPLETE_RECOVERED")),
                       ("foreign", (1, [], "STOPPED")), ("killed_unsealed", (0, [6], "COMPLETE"))):
        def make():
            return (_foreign_day("g56") if mode == "foreign" else _answered_day("g56", mode, False))[0]
        if mode != "killed_unsealed":
            n += _each_read_refused("G56", make, "pre_seal.json", 1, last)
        else:                       # the second read is the readback after Step 6, in the same start
            f = make()
            before = _files(f)
            (rc, w), _n = _with_read_error(last_cycle(f) / "pre_seal.json", 1, lambda: run_loop(f))
            check(rc == "CYCLE_RECORD_UNREADABLE" and not w.calls and _files(f) == before, "G56",
                  f"{mode}: {rc} {w.calls}")
        for regime in (False, True):
            for text in (None, "{"):
                f, c, led = (_foreign_day("g56", regime) if mode == "foreign"
                             else _answered_day("g56", mode, regime))
                p = c / "pre_seal.json"
                p.unlink() if text is None else p.write_text(text)
                rc, w = run_loop(f, histories="pinned")
                cy = cycle_state(f)
                check((rc, [s for s, _ in w.calls], cy["state"]) == last and len(
                    led.read_bytes().splitlines()) == 2 and (mode != "foreign" or cy["reason"]
                                                             == "readback_mismatch"), "G56",
                      f"{mode}, regime {regime}, pre_seal.json {text!r}: {rc} {w.calls} {cy['reason']}")
    return "one line per draw in every case"


def g57_second_decision_read():
    """Limit 37: an error at any read of decision.json when nothing was sealed yet, also at its second
    read just before Step 6 or before pending.json, is refused; the next clean start goes on."""
    runs, n = (0, [6], "COMPLETE"), 0
    for make, last in ((lambda: _answered_day("g57", "killed_unsealed", False)[0], runs),
                       (lambda: _answered_day("g57", "killed_unsealed")[0], runs),
                       (lambda: _switch_on_day("g57", "pending.json", True), (0, [], None))):
        n += _each_read_refused("G57", make, "decision.json", 2, last)
    # a fresh day: the two reads after the decision was written in the same start
    for nth in (1, 2):
        f = make_ws("g57")
        real, seen = Path.read_bytes, {"n": 0}

        def _read(p):
            if p.name == "decision.json":
                seen["n"] += 1
                if seen["n"] == nth:
                    raise OSError(5, "Input/output error", str(p))
            return real(p)
        Path.read_bytes = _read
        try:
            rc, w = run_loop(f)
        finally:
            Path.read_bytes = real
        check(rc == "CYCLE_RECORD_UNREADABLE" and not w.calls and cycle_state(f) is None, "G57",
              f"fresh day, read {nth}: {rc} {w.calls}")
        rc, w = run_loop(f)
        check((rc, [s for s, _ in w.calls], cycle_state(f)["state"]) == runs, "G57", f"then {rc}")
    return f"{n + 2} read errors, each refused and then sealed once"


def g58_draw_time_switch_real_mode_only():
    """Items 52/53: grade_draw_time is read in the folder of the graded stream, and never acts in a loop
    workspace (replay, practice), whatever the setting says; shipped on (owner 2026-12-28 6:33 PM)."""
    import chapter_13_diagnostics as D
    shipped = json.loads((CODE / "watcher_policies.json").read_text())
    check(shipped.get(D.DRAW_TIME_SWITCH, {}).get("mode") == "on", "G58", "the shipped setting is not on")
    f = make_ws("g58")
    (f["root"] / "watcher_policies.json").write_text(json.dumps({D.DRAW_TIME_SWITCH: {"mode": "on"}}))
    rc, w = run_loop(f)
    check(rc == 0 and cycle_state(f)["state"] == "COMPLETE", "G58", f"replay cycle with the setting on: {rc}")
    argv = jread(last_cycle(f) / "grade_call.json")["argv"]
    grades = Path(argv[argv.index("--pool-grades") + 1])
    check(grades.exists() and "draw_time" not in grades.read_text(), "G58", "a replay grade was held against a draw time")
    out = {}
    for mode, marker in (("on", None), ("off", None), ("missing", None), ("on", "stray"), ("on", "replay"), ("on", "practice"),
                         ("on", "another stream"), ("on", "real")):
        root = (WORK / f"g58_{mode}_{marker}").resolve()
        shutil.rmtree(root, ignore_errors=True)
        root.mkdir(parents=True)
        if mode != "missing":
            (root / "watcher_policies.json").write_text(json.dumps({D.DRAW_TIME_SWITCH: {"mode": mode}}))
        home = root / "data" / "practice" / "s" if marker == "practice" else root
        (home / "predictions").mkdir(parents=True)
        if marker == "practice":           # practice keeps its stream deeper than its marker
            (home / "watcher_policies.json").write_bytes((root / "watcher_policies.json").read_bytes())
        if marker:
            said = {"schema": WL().SCHEMA_WORKSPACE, "mode": "real" if marker == "real" else "replay", "workspace": str(root),
                    "stream": {"ledger_dir": str((root / "elsewhere" if marker == "another stream" else home) / "predictions")}}
            (root / WL().MARKER_NAME).write_text(json.dumps({} if marker == "stray" else said))
        got, policy = D.stream_draw_times(home / "predictions")
        made_up = marker in ("replay", "practice")
        want = str(root / "configs" / "scraper_6p2.json") if mode == "on" and not made_up else None
        check(got == want and (policy is None) == (mode == "missing" and not made_up)
              and (not made_up or policy["path"] == str(root / WL().MARKER_NAME)), "G58",
              f"{mode} marker={marker}: {got!r}, {policy!r}, want {want!r}")
        out[f"{mode}/{marker or 'stream'}"] = got is not None
    return out


GATES = [g01_claim_fixed_path, g02_claim_not_inherited, g03_c13_child_journaled,
         g04_grade_call_recovery_none, g05_approval_precedence, g06_abstain_refs,
         g07_stopped_disposition, g08_fixture_pinned, g09_genesis_exact_missing,
         g10_selected_grade, g11_list_encoding_parser, g12_receipt_cuts, g13_open_tail_before_seal,
         g14_stream_binding, g15_audit_only, g16_result_checks, g17_step_child_outlives_parent,
         g18_approval_binding, g19_seal_k_validation, g20_checkpoint_preflight, g21_default_parity,
         g22_journal_at_popen, g40_step5_diagnostics_level_full,
         g41_fixture_steps_every_cycle, g42_approve_checks_steps, g43_execution_set_required,
         g44_step5_diagnostics_declared, g45_decision_bound_on_every_route,
         g46_step1_manifest_declares_set, g47_step5_checked_before_it_runs,
         g48_regime_replay_review, g49_regime_fault_guards, g50_seal_without_decision,
         g51_one_read_error_is_not_a_lost_record, g52_audit_that_may_not_be_read,
         g53_words_in_betas_sequence, g54_both_records_lost, g55_result_read_error,
         g56_no_second_seal_without_boundary, g57_second_decision_read,
         g58_draw_time_switch_real_mode_only]


# ===================================================================== child modes =========
def c13_stub(argv):
    """Stand-in for chapter_13_orchestrator.py --once (lane G interface draft). Grades with the
    real load_sealed_grading. Never prints a draw value."""
    if "--help" in argv:
        flags = ["--once", "--json", "--no-llm", "--pool-source", "--dataset-pointer", "--sealed-arm",
                 "--sealed-ledger", "--pool-grades", "--outcome-known-log"]
        if not os.environ.get("STUB_NO_RESULT_FLAG"):
            flags += ["--result-json", "--loop-cycle-id"]
        if not os.environ.get("STUB_NO_AUDIT_FLAGS"):
            flags += ["--approval-requests", "--audit-request-path"]
        print(" ".join(flags))
        return 0
    a = {}
    i = 0
    while i < len(argv):
        if argv[i].startswith("--") and i + 1 < len(argv) and not argv[i + 1].startswith("--"):
            a[argv[i]] = argv[i + 1]
            i += 2
        else:
            a[argv[i]] = True
            i += 1
    time.sleep(float(os.environ.get("STUB_SLEEP_BEFORE", "0")))
    import chapter_13_diagnostics as D
    _p, _act, sg = D.load_sealed_grading(dataset_pointer=a["--dataset-pointer"],
                                         sealed_ledger=a["--sealed-ledger"],
                                         pool_grades=a["--pool-grades"],
                                         sealed_arm=a["--sealed-arm"],
                                         outcome_known_log=a["--outcome-known-log"])
    time.sleep(float(os.environ.get("STUB_SLEEP_AFTER_GRADE", "0")))
    if os.environ.get("STUB_RC"):
        return int(os.environ["STUB_RC"])
    if os.environ.get("STUB_DUE_OVERRIDE") and sg.get("due_grade") is not None:
        sg["due_grade"].update(json.loads(os.environ["STUB_DUE_OVERRIDE"]))
    reg_raw = os.environ.get("STUB_REGIME_AUDIT")
    reg_cfg = (json.loads(reg_raw) if reg_raw.startswith("{") else {}) if reg_raw else None
    reg_active = reg_cfg is not None and (sg.get("counted_due_new") or reg_cfg.get("even_uncounted"))
    outcome = os.environ.get("STUB_OUTCOME") or (
        reg_cfg.get("outcome", "pending_approval") if reg_active
        else ("no_action_needed" if sg.get("counted_due_new") else "no_counted_grade"))
    ident = {k: sg.get(k) for k in ("dataset_pointer", "grading_version_id", "grading_dataset_sha256",
                                    "due_target", "primary_arm", "primary_arm_source", "sealed_ledger",
                                    "pool_grades", "outcome_known_log")}
    if os.environ.get("STUB_IDENT_OVERRIDE"):
        ident.update(json.loads(os.environ["STUB_IDENT_OVERRIDE"]))
    req = None
    inv = {"pid": os.getpid()}
    result_body = {}
    if reg_active:
        cyc = os.environ.get("STUB_CYCLE_ID") or a.get("--loop-cycle-id")
        trig = reg_cfg.get("trigger", {"should_trigger": True, "trigger_type": "regime_shift",
                                        "action": reg_cfg.get("action", "full_pipeline")})
        audit_trig = reg_cfg.get("audit_trigger", {"should_trigger": True, "trigger_type": "regime_shift",
                                                   "action": reg_cfg.get("audit_action", "full_pipeline")})
        req_id = reg_cfg.get("request_id", f"ch13_stub_{cyc}")
        if not reg_cfg.get("omit_trigger"):
            result_body = {"steps": {"triggers": trig}}
        inv = {"pid": os.getpid(), "cwd": os.path.realpath(os.getcwd()), "argv": C13_STUB + argv}
        if reg_cfg.get("write_audit", True) and a.get("--audit-request-path"):
            audit_act = reg_cfg.get("audit_action", audit_trig.get("action", "full_pipeline"))
            audit_body = {
                "schema": "tfm.c13.audit_only_request.v1",
                "request_id": req_id,
                "status": "audit_only",
                "record_only": True,
                "audit_context": {"loop_cycle_id": cyc},
                "action_requested": audit_act,
                "steps_requested": reg_cfg.get(
                    "steps_requested", [1, 2, 3, 4, 5, 6] if audit_act == "full_pipeline" else [3, 5, 6]),
                "evaluation": audit_trig,
                "pid": os.getpid(),
            }
            ap = Path(a["--audit-request-path"])
            ap.write_text(json.dumps(audit_body))
            req = {"path": str(ap), "sha256": sha256_bytes(ap.read_bytes()), "request_id": req_id,
                   "status": "audit_only", "mode": "audit_only"}
    elif outcome in ("pending_approval", "escalated"):
        if os.environ.get("STUB_AUDIT") and a.get("--audit-request-path"):
            Path(a["--audit-request-path"]).write_text(json.dumps({"status": "audit_only", "record_only": True}))
            req = {"mode": "audit_only", "path": a["--audit-request-path"], "status": "audit_only",
                   "request_id": "ch13_stub"}
        if os.environ.get("STUB_WRITE_PENDING"):
            Path("pending_approval.json").write_text(json.dumps({"status": "pending", "steps_to_run": [3, 5, 6]}))
            req = {"mode": "actionable", "path": os.path.abspath("pending_approval.json"), "status": "pending"}
    payload = {"schema": "tfm.c13.once_result.v1",
               "loop_cycle_id": os.environ.get("STUB_CYCLE_ID") or a.get("--loop-cycle-id"),
               "c13_cycle_id": "cycle_stub", "outcome": outcome, "error": None,
               "invocation": inv,
               "inputs": {"outcome_known_log": a.get("--outcome-known-log"), "use_llm": False,
                          "approval_requests": a.get("--approval-requests", "actionable")},
               "sealed": sg, "grading_identity": ident, "approval_request": req, "result": result_body}
    payload["payload_sha256"] = sha256_bytes(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                                        default=str).encode("utf-8"))
    if os.environ.get("STUB_NO_RESULT"):
        return 0
    rp = a.get("--result-json")
    if rp:
        if os.environ.get("STUB_RESULT_GARBAGE"):
            Path(rp).write_text("{not json")
        else:
            Path(rp).write_text(json.dumps(payload, indent=2, default=str))
    return 0


def loop_child(spec):
    spec = json.loads(spec)
    root = Path(spec["root"])
    W = WL()
    f = {"root": root}
    os.chdir(root)
    if spec["mode"] == "hold_claim":
        ws = W.load_workspace(str(root))
        r = W.LoopRunner(FakeWatcher(root), ws, primary_k=20, c13_cmd=C13_STUB, out=lambda *_: None)
        r.start("hold", None, None, spec.get("runs_dir"))
        (root / "HOLDING").write_text(str(os.getpid()))
        time.sleep(spec.get("seconds", 30))
        return 0
    modes = {int(k): v for k, v in (spec.get("modes") or {}).items()}
    w = FakeWatcher(root, modes)
    if spec["mode"] == "loop":
        rc, _ = run_loop(f, w)
        return rc if isinstance(rc, int) else 9
    if spec["mode"] == "approve":
        r = approve(f, spec["cycle"], spec["request_id"], w)
        return r if isinstance(r, int) else 9
    return 2


# ===================================================================== driver =============
def classify(e):
    if isinstance(e, Missing):
        return "MISSING"
    if isinstance(e, AssertionError):
        return "BEHAVIOUR"
    return "CRASH"


def run_gate(fn):
    try:
        res = fn()
        return {"gate": fn.__name__, "status": "PASS", "detail": res}
    except Exception as e:  # noqa: BLE001
        return {"gate": fn.__name__, "status": "FAIL", "class": classify(e),
                "error": f"{type(e).__name__}: {e}"[:700],
                "tb": traceback.format_exc(limit=5)[-1200:] if classify(e) == "CRASH" else None}


def _gate_id(fn):
    return fn.__name__.split("_")[0].upper()


def main(argv):
    if argv and argv[0] == "--c13-stub":
        return c13_stub(argv[1:])
    if argv and argv[0] == "--loop-child":
        return loop_child(argv[1])
    WORK.mkdir(parents=True, exist_ok=True)
    if "--mutants" in argv:
        i = argv.index("--mutants")
        only = argv[i + 1].split(",") if i + 1 < len(argv) and argv[i + 1].startswith("M") else None
        return run_mutants(only)
    sel = GATES
    if "--only" in argv:
        pfx = argv[argv.index("--only") + 1].upper()
        sel = [g for g in GATES if _gate_id(g).startswith(pfx)]
    results = []
    for fn in sel:
        t = time.time()
        r = run_gate(fn)
        r["seconds"] = round(time.time() - t, 2)
        results.append(r)
        line = f"{r['status']:4s} {fn.__name__:36s} {r['seconds']:7.2f}s"
        if r["status"] == "FAIL":
            line += f"  {r['class']}: {r['error'][:400]}"
            if r.get("tb"):
                line += "\n" + r["tb"]
        print(line, flush=True)
    summary = {"work": str(WORK), "code": str(CODE), "mutant": MUTANT, "mutant_hits": MUT_HITS["n"],
               "results": results}
    (WORK / (f"result_{MUTANT}.json" if MUTANT else "result.json")).write_text(
        json.dumps(summary, indent=2, default=str))
    print(f"RESULT_JSON {json.dumps({'mutant': MUTANT, 'hits': MUT_HITS['n'], 'status': [(r['gate'], r['status'], r.get('error', '')[:300]) for r in results]})}", flush=True)
    n_fail = sum(r["status"] == "FAIL" for r in results)
    print(f"{len(results) - n_fail} passed, {n_fail} failed; outputs {WORK}", flush=True)
    return 1 if n_fail else 0


def run_mutants(only=None):
    rows, unmutated = [], {}

    def _plain(gid):
        if gid not in unmutated:
            env0 = dict(os.environ, WL_SELFTEST_DIR=str(WORK / f"plain_{gid}"), CUDA_VISIBLE_DEVICES="")
            env0.pop("WL_MUTANT", None)
            p0 = subprocess.run([PY, "-u", THIS, "--only", gid], capture_output=True, text=True,
                                env=env0, timeout=1800)
            l0 = next((x for x in p0.stdout.splitlines() if x.startswith("RESULT_JSON ")), None)
            unmutated[gid] = bool(l0) and all(x[1] == "PASS" for x in json.loads(l0[12:])["status"])
        return unmutated[gid]

    for mid, (_f, _pairs, gid, desc) in MUTANTS.items():
        if only and mid not in only:
            continue
        if not _plain(gid):
            rows.append((mid, gid, desc, "GATE FAILS UNMUTATED (no verdict)", ""))
            print(f"{mid} {gid} GATE FAILS UNMUTATED  {desc}", flush=True)
            continue
        env = dict(os.environ, WL_MUTANT=mid, WL_SELFTEST_DIR=str(WORK / f"mut_{mid}"), CUDA_VISIBLE_DEVICES="")
        p = subprocess.run([PY, "-u", THIS, "--only", gid], capture_output=True, text=True, env=env,
                           timeout=1800)
        line = next((x for x in p.stdout.splitlines() if x.startswith("RESULT_JSON ")), None)
        if line is None:
            rows.append((mid, gid, desc, "ERROR", p.stderr[-300:]))
            print(f"{mid} {gid} ERROR  {p.stderr[-300:]}", flush=True)
            continue
        res = json.loads(line[len("RESULT_JSON "):])
        stat = res["status"][0] if res["status"] else (gid, "NONE", "")
        if res["hits"] == 0:
            verdict = "NOT APPLIED (mutated text not found)"
        elif stat[1] == "PASS":
            verdict = "SURVIVED"
        elif f"[{gid}]" in stat[2]:
            verdict = "KILLED"
        else:
            verdict = "FAILED OTHERWISE"
        rows.append((mid, gid, desc, verdict, stat[2][:200]))
        print(f"{mid} {gid} {verdict:10s} {desc} | {stat[2][:160]}", flush=True)
    (WORK / "mutants.json").write_text(json.dumps(rows, indent=2))
    n_k = sum(r[3] == "KILLED" for r in rows)
    print(f"MUTANTS {n_k}/{len(rows)} killed", flush=True)
    return 0 if n_k == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
