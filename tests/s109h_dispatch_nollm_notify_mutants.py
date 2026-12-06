"""Mutant runner for tests/test_watcher_dispatch_nollm_notify.py (s109h).

Same mechanics as tests/s109b_watcher_fixes_mutants.py: each mutant is one exact text replacement in one
file, applied to a hard-linked copy of the work tree under --work (the mutated file is rewritten, so the
real tree is never touched). The test file is run against each copy; a mutant is KILLED when pytest
fails. The unmutated copy must pass.

usage: python tests/s109h_dispatch_nollm_notify_mutants.py --work <dir inside the work folder> [--out results.json]
"""
import argparse
import json
import os
import shutil
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEST = "tests/test_watcher_dispatch_nollm_notify.py"
WA, WD, POL = "agents/watcher_agent.py", "agents/watcher_dispatch.py", "watcher_policies.json"

MUTANTS = [
    # NOLLM: watcher_dispatch.py
    ("D1_selfplay_restart_ungated", WD,
     "        if not _llm_enabled(self):  # [s109h R1-7]\n            logger.info(f\"[{run_id}] Not restarting",
     "        if False:  # [s109h R1-7]\n            logger.info(f\"[{run_id}] Not restarting"),
    ("D2_no_result_restart_ungated", WD,
     "            # Ensure LLM is restarted before returning\n            if is_gpu_heavy and _llm_enabled(self) and",
     "            # Ensure LLM is restarted before returning\n            if is_gpu_heavy and"),
    ("D3_step_failed_restart_ungated", WD,
     "            if is_gpu_heavy and _llm_enabled(self) and hasattr(self, 'llm_lifecycle') and self.llm_lifecycle:  # [s109h R1-7]\n"
     "                self.llm_lifecycle.ensure_running()\n            return False\n        # <<< F2_STEP_FAILED_END",
     "            if is_gpu_heavy and hasattr(self, 'llm_lifecycle') and self.llm_lifecycle:  # [s109h R1-7]\n"
     "                self.llm_lifecycle.ensure_running()\n            return False\n        # <<< F2_STEP_FAILED_END"),
    ("D4_eval_restart_ungated", WD,
     "        # ── Restart LLM for evaluation ───────────────────────────\n        if is_gpu_heavy and _llm_enabled(self) and",
     "        # ── Restart LLM for evaluation ───────────────────────────\n        if is_gpu_heavy and"),
    ("D5_advisor_ungated", WD,
     'if request_type == "selfplay_retrain" and not _llm_enabled(self):',
     "if False:"),
    ("D6_gate_always_on", WD,
     '    return bool(getattr(getattr(self, "config", None), "use_llm", False))  # S109H_LLM_GATE',
     "    return True  # S109H_LLM_GATE"),
    ("D7_gate_default_on", WD,
     '"use_llm", False))  # S109H_LLM_GATE',
     '"use_llm", True))  # S109H_LLM_GATE'),
    ("D8_gate_reads_wrong_key", WD,
     '    return bool(getattr(getattr(self, "config", None), "use_llm", False))  # S109H_LLM_GATE',
     '    return bool(getattr(getattr(self, "config", None), "use_grammar", True))  # S109H_LLM_GATE'),
    # INFO: watcher_agent.py and the policy
    ("N1_info_reader_always_on", WA,
     '        return info.get("enabled", False) is True  # S109H_INFO_SWITCH',
     "        return True  # S109H_INFO_SWITCH"),
    ("N2_info_reader_truthy", WA,
     '        return info.get("enabled", False) is True  # S109H_INFO_SWITCH',
     '        return bool(info.get("enabled", False))  # S109H_INFO_SWITCH'),
    ("N3_info_reader_wrong_switch", WA,
     '            info = json.load(f).get("notifications", {}).get("classes", {}).get("info", {})',
     '            _n = json.load(f).get("notifications", {}); info = {"enabled": _n.get("info_on_complete", False)}'),
    ("N4_step_pass_ungated", WA,
     ' and not _health_follows and info_texts_enabled():',
     " and not _health_follows:"),
    ("N5_step5_pass_ungated", WA,
     "                        if info_texts_enabled():  # [R1-4 s109h]",
     "                        if True:  # [R1-4 s109h]"),
    ("N6_policy_switch_off", POL,
     '      "info": {\n        "enabled": true,',
     '      "info": {\n        "enabled": false,'),
    ("N7_degraded_text_gated_too", WA,
     "                            notify_telegram(safe_text(lambda: build_step_message(\n"
     "                                \"DEGRADED\", 5, self._health_why(_health, results),",
     "                            info_texts_enabled() and notify_telegram(safe_text(lambda: build_step_message(\n"
     "                                \"DEGRADED\", 5, self._health_why(_health, results),"),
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
