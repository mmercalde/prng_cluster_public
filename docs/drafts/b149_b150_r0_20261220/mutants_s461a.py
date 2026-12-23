#!/usr/bin/env python3
"""[B149 s461a] mutants of the B149 guard; each must be killed (>= 1 failing gate) by tests/test_b149_long_int_guard.py.

Usage: python mutants_s461a.py <repo> <scratch dir>. Each mutant is a copy of the Step 5 file with one text change,
run side by side, stopping at the first failing gate (one pytest process and one scratch folder per mutant) with B149_MPO pointing at it. CPU only.
"""
import concurrent.futures as cf
import os
import subprocess
import sys
from pathlib import Path

REPO, WORK = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
SRC = (REPO / "meta_prediction_optimizer_anti_overfit.py").read_text()
CALL = """    _b149_fault = _b149_long_int_fault(args.survivors)
    if _b149_fault:
        print(f"ERROR: [B149] Step 5 refused before any family ran: {_b149_fault}", file=sys.stderr, flush=True)
        sys.exit(1)
"""
AFTER_ITEM4 = """                                           getattr(args, 'step3_binding', None))
"""


def moved(s):
    assert s.count(CALL) == 1 and s.count(AFTER_ITEM4) == 1
    return s.replace(CALL, "").replace(AFTER_ITEM4, AFTER_ITEM4 + CALL)


MUTANTS = {
    "M1_call_removed": ("_b149_fault = _b149_long_int_fault(args.survivors)", "_b149_fault = None"),
    "M2_limit_inclusive": ("        if digits > limit:\n", "        if digits >= limit:\n"),
    "M3a_carry_not_accumulated": ("                    carry += k\n", "                    carry = k\n"),
    "M3b_carry_not_checked": ("                if carry + k > limit:\n", "                if k > limit:\n"),
    "M4_confirm_pass_skipped": ("    if not found:\n        return None", "    if False:\n        return None"),
    "M5_sign_counted": ('digits = len(s) - (s[:1] == "-")', "digits = len(s)"),
    "M6_unreadable_refused": ("    except OSError:\n        return None\n    if first is None:",
                              "    except OSError:\n        return 'unreadable'\n    if first is None:"),
    "M7_no_limit_not_skipped": ("    if not limit:\n        return None\n    digit = bytes",
                                "    if limit is None:\n        return None\n    digit = bytes"),
    "M8_guard_after_item4": moved,
    "M9_location_order": ("stack.extend(reversed([(v, f\"{path}[{j}]\")", "stack.extend(([(v, f\"{path}[{j}]\")"),
    "M11_scan_needle_too_long": ('needle = b"0" * (limit + 1)', 'needle = b"0" * (limit + 2)'),
    "M12_scan_table_drops_9": ("0x30 <= b <= 0x39 else", "0x30 <= b <= 0x38 else"),
    "M10_exit_code": ("{_b149_fault}\", file=sys.stderr, flush=True)\n        sys.exit(1)",
                      "{_b149_fault}\", file=sys.stderr, flush=True)\n        sys.exit(3)"),
}


def run(name):
    m = MUTANTS[name]
    if callable(m):
        text = m(SRC)
    else:
        assert SRC.count(m[0]) == 1, (name, SRC.count(m[0]))
        text = SRC.replace(m[0], m[1])
    d = WORK / name
    d.mkdir(parents=True, exist_ok=True)
    mpo = d / "meta_prediction_optimizer_anti_overfit.py"
    mpo.write_text(text)
    env = dict(os.environ, B149_MPO=str(mpo), CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")   # side by side, one thread each
    p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider",
                        str(REPO / "tests/test_b149_long_int_guard.py"), "--basetemp", str(d / "pt")],
                       cwd=str(REPO), env=env, capture_output=True, text=True)
    (d / "pytest.log").write_text(p.stdout + p.stderr)
    summary = [l for l in p.stdout.splitlines() if " passed" in l or " failed" in l][-1:]
    return name, p.returncode, summary[0] if summary else "(no summary)"


if __name__ == "__main__":
    with cf.ThreadPoolExecutor(max_workers=os.cpu_count()) as ex:
        results = sorted(ex.map(run, MUTANTS))
    for name, rc, summary in results:
        print(f"{name:28s} {'KILLED' if rc != 0 else 'SURVIVED'}  {summary}")
    sys.exit(0 if all(rc != 0 for _, rc, _ in results) else 1)
