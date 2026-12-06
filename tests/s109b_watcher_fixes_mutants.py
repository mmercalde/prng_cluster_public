"""Mutant runner for tests/test_watcher_fixes_r14_r15_r17_b21.py (s109b).

Each mutant is one exact text replacement in one file, applied to a hard-linked copy of the work tree
under --work (the mutated file is rewritten, so the real tree is never touched). The test file is run
against each copy; a mutant is KILLED when pytest fails. The unmutated copy must pass.

usage: python tests/s109b_watcher_fixes_mutants.py --work <dir inside the work folder> [--out results.json]
"""
import argparse
import json
import os
import shutil
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEST = "tests/test_watcher_fixes_r14_r15_r17_b21.py"
WA, THC, POL = "agents/watcher_agent.py", "training_health_check.py", "watcher_policies.json"

MUTANTS = [
    ("B21a_policy_legacy", POL, '    "grading_rules": "fixed",\n', ''),
    ("B21b_base_0", POL, '"early_stop_round_base": 1,', '"early_stop_round_base": 0,'),
    ("CD06_winner_not_read", THC, "        winner = _winner_from_summary(cs)\n", "        winner = None\n"),
    ("R15c_nn_rule_off", WA, '_nn_ok = _graded_family == "neural_net"', '_nn_ok = True'),
    ("R17_use_llm_gate_off", WA, "                and _use_llm\n", ""),
    ("R14_no_run_prefix", WA, '    tag = f"run {watcher_run_name()}"', '    tag = ""'),
    ("R14_no_truncation", WA, "    if len(message) > TELEGRAM_MAX_CHARS:", "    if False:"),
    ("R14_run_step_drops_reason", WA, '                    "reason_lines": _reason,', '                    "reason_lines": [],'),
    ("R14_escalation_ignores_reason", WA,
     "        _why = [f\"Step's own words: {l}\" for l in (_res.get('reason_lines') or [])]", "        _why = []"),
    ("R14_no_pass_text", WA, "                    notify_telegram(safe_text(lambda: self._step_pass_message(step, end_step, results,",
     "                    (lambda *a: None)(safe_text(lambda: self._step_pass_message(step, end_step, results,"),
    ("R14_no_step5_pass_text", WA,
     "                        notify_telegram(safe_text(lambda: self._step_pass_message(5, end_step, results, health=_health)))",
     "                        pass"),
    ("R14_step5_double_text", WA, "                _health_follows = (step == 5 and TRAINING_HEALTH_CHECK_AVAILABLE",
     "                _health_follows = (False and TRAINING_HEALTH_CHECK_AVAILABLE"),
    ("R14_change_summary_claims_reach", WA,
     "            if declared is not None and k in declared:\n",
     "            if True:\n"),
    ("R14_compare_models_ignored", WA,
     "(no_effect if (k == 'model_type' and compare_on) else reach).append(item)",
     "reach.append(item)"),
    ("R14_build_not_guarded", WA, "        return build()\n    except Exception as e:",
     "        return build()\n    except ImportError as e:"),
    ("R14_reasoning_attr_required", WA, 'reasoning=getattr(decision, "reasoning", None)',
     "reasoning=decision.reasoning"),
    ("R14_retry_text_old", WA,
     '                                changed=getattr(self, \'_last_retry_changed\', None) or "unknown",',
     '                                changed="RETRY with modified params",'),
]


def copy_tree(dst):
    if os.path.exists(dst):
        shutil.rmtree(dst)
    ign = shutil.ignore_patterns("tmp", ".git", "__pycache__", "results")
    shutil.copytree(REPO, dst, ignore=ign, copy_function=os.link, symlinks=True)


def run_tests(tree, basetemp):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", TMPDIR=basetemp + "_t")
    os.makedirs(env["TMPDIR"], exist_ok=True)
    p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider",
                        f"--basetemp={basetemp}", TEST], cwd=tree, env=env,
                       capture_output=True, text=True, timeout=900)
    tail = [l for l in p.stdout.splitlines() if l.startswith(("FAILED", "ERROR")) or " passed" in l
            or " failed" in l]
    return p.returncode, tail[-3:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--out")
    a = ap.parse_args()
    work = os.path.abspath(a.work)
    assert work.startswith(REPO + os.sep), "work dir must be inside the work folder"
    os.makedirs(work, exist_ok=True)
    rows = []
    tree = os.path.join(work, "tree")
    copy_tree(tree)
    rc, tail = run_tests(tree, os.path.join(work, "bt_base"))
    rows.append({"mutant": "(none)", "rc": rc, "killed": None, "tail": tail})
    print("(none)", rc, tail, flush=True)
    for name, rel, old, new in MUTANTS:
        copy_tree(tree)
        path = os.path.join(tree, rel)
        src = open(path).read()
        n = src.count(old)
        if n != 1:
            rows.append({"mutant": name, "rc": None, "killed": None, "tail": [f"pattern count {n}"]})
            print(name, "PATTERN COUNT", n, flush=True)
            continue
        os.unlink(path)  # break the hard link before writing
        with open(path, "w") as f:
            f.write(src.replace(old, new))
        rc, tail = run_tests(tree, os.path.join(work, "bt_" + name))
        rows.append({"mutant": name, "file": rel, "rc": rc, "killed": rc != 0, "tail": tail})
        print(name, "KILLED" if rc else "SURVIVED", tail, flush=True)
    shutil.rmtree(tree)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(rows, f, indent=1)
    ok = rows[0]["rc"] == 0 and all(r["killed"] for r in rows[1:])
    print("ALL KILLED, base green" if ok else "NOT ALL KILLED / base red")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
