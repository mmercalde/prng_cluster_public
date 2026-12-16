#!/usr/bin/env python3
"""B136 mutants, s311a round. s308a's 35 mutants (mutants_s308a.py, three anchors moved by this round and restated
here) plus this round's. Each mutant is one replacement in a scratch copy of meta_prediction_optimizer_anti_overfit.py;
tests/test_b136_step5_all_families_failed.py runs against it (B136_MPO=<copy>) and must go red.
Nothing here measures hit rate.

Usage (from the repo root, venv active):
  python docs/drafts/step5_b136_20261211/mutants_s311a.py <scratch dir> [lane index] [lane count]
Env MUTANTS_ONLY=a,b reruns named mutants; MUTANTS_K=<expr> passes -k <expr> to pytest (a red in the selected tests
still kills; used for this round's N mutants: MUTANTS_K="test_i or test_c6 or test_b1_ or test_b2_ or test_b4_"). Writes <scratch dir>/mutants_s311a[_lane].json. Exit 0 only if all killed.
"""
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
SRC = REPO / "meta_prediction_optimizer_anti_overfit.py"
TEST = "tests/test_b136_step5_all_families_failed.py"

_spec = importlib.util.spec_from_file_location("mutants_s308a", str(HERE / "mutants_s308a.py"))
_m308 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_m308)

# anchors this round moved (same mutation, new text)
MOVED = {
    "M25_nonfinite_r2_runtimeerror": (
        "                _b136_cls = RuntimeError if _b94_bad_r2 == \"missing\" else Step5FitFailure",
        "                _b136_cls = RuntimeError"),
    "M29_single_degenerate_exits_2": (
        "        sys.exit(_b136_degenerate_exit())\n    \n    print()",
        "        sys.exit(2)\n    \n    print()"),
    "M30_child_degenerate_takes_single_path": (
        "        if _b136_degenerate_exit() == B136_DEGENERATE_CHILD_EXIT:  # [B136 s308a/s311a] a compare child",
        "        if False:  # [B136 s308a/s311a] a compare child"),
}

NEW = [
    # input check before any family (owner 12-12 08:00 items 2 and 3; attack s310a A1, A3)
    ("N1_input_check_not_called", "    _b136_fault = _b136_input_fault(args.survivors, args.test_holdout)\n",
     "    _b136_fault = None\n"),
    ("N2_test_holdout_not_checked", "    if not 0.0 < th < 1.0:\n", "    if False:\n"),
    ("N3_test_holdout_zero_allowed", "    if not 0.0 < th < 1.0:\n", "    if not 0.0 <= th < 1.0:\n"),
    ("N4_top_level_type_not_checked", "            if first is None or first[1] != \"start_array\":",
     "            if first is None:"),
    ("N5_ijson_parse_error_not_caught", "    except (OSError, ValueError, ijson.JSONError) as err:",
     "    except (OSError, ValueError) as err:"),
    ("N6_no_target_passes", "    if rows == 0:\n        return None\n    return (f\"target field",
     "    return None\n    return (f\"target field"),
    ("N7_empty_list_refused", "    if rows == 0:\n        return None\n    return (f\"target field",
     "    if rows == 0:\n        return \"no rows\"\n    return (f\"target field"),
    ("N8_ijson_only_top_level_target",
     "                if isinstance(item, dict) and (B136_TARGET_FIELD in (item.get(\"features\") or {})\n"
     "                                               or B136_TARGET_FIELD in item):",
     "                if isinstance(item, dict) and (B136_TARGET_FIELD in item):"),
    ("N9_ijson_only_features_target",
     "                if isinstance(item, dict) and (B136_TARGET_FIELD in (item.get(\"features\") or {})\n"
     "                                               or B136_TARGET_FIELD in item):",
     "                if isinstance(item, dict) and (B136_TARGET_FIELD in (item.get(\"features\") or {})):"),
    ("N10_no_ijson_type_not_checked", "        if not isinstance(data, list):\n            return f\"survivors file",
     "        if False:\n            return f\"survivors file"),
    ("N11_no_ijson_target_not_checked", "        if any(isinstance(item, dict) and (B136_TARGET_FIELD in",
     "        if True or any(isinstance(item, dict) and (B136_TARGET_FIELD in"),
    ("N12_no_ijson_read_error_not_caught",
     "        except (OSError, ValueError) as err:\n            return f\"survivors file {survivors_file} cannot be read",
     "        except ZeroDivisionError as err:\n            return f\"survivors file {survivors_file} cannot be read"),
    ("N13_refusal_exits_3",
     "        print(f\"ERROR: [B136] Step 5 refused before any family ran: {_b136_fault}\", file=sys.stderr, flush=True)\n"
     "        sys.exit(1)",
     "        print(f\"ERROR: [B136] Step 5 refused before any family ran: {_b136_fault}\", file=sys.stderr, flush=True)\n"
     "        sys.exit(3)"),
    # A2: the degenerate sidecar records the exit used
    ("N14_sidecar_exit_fixed_2", "\"exit_code\": _b136_degenerate_exit()  # [B136 s311a]", "\"exit_code\": 2  # [B136 s311a]"),
    ("N15_sidecar_exit_fixed_3", "\"exit_code\": _b136_degenerate_exit()  # [B136 s311a]", "\"exit_code\": 3  # [B136 s311a]"),
    ("N16_degenerate_exit_always_3",
     "    return B136_DEGENERATE_CHILD_EXIT if os.environ.get(\"S88_COMPARE_MODELS_CHILD\") else STEP5_ALL_FAMILIES_FAILED_EXIT",
     "    return STEP5_ALL_FAMILIES_FAILED_EXIT"),
    # A4: no r2 key is a code fault
    ("N17_missing_r2_key_is_fit_failure",
     "                _b136_cls = RuntimeError if _b94_bad_r2 == \"missing\" else Step5FitFailure",
     "                _b136_cls = Step5FitFailure"),
]

MUTANTS = [(n, *MOVED[n]) if n in MOVED else (n, o, w) for n, o, w in _m308.MUTANTS] + NEW


def main():
    scratch = Path(sys.argv[1]).resolve()
    lane, lanes = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (0, 1)
    only = set(os.environ.get("MUTANTS_ONLY", "").split(",")) - {""}
    scratch.mkdir(parents=True, exist_ok=True)
    src = SRC.read_text()
    results = []
    for i, (name, old, new) in enumerate(MUTANTS):
        if i % lanes != lane or (only and name not in only):
            continue
        n = src.count(old)
        if n != 1:
            results.append({"mutant": name, "status": f"ANCHOR COUNT {n}"})
            print(name, "ANCHOR COUNT", n, flush=True)
            continue
        d = scratch / name
        d.mkdir(exist_ok=True)
        mut = d / "meta_prediction_optimizer_anti_overfit.py"
        mut.write_text(src.replace(old, new))
        env = dict(os.environ, B136_MPO=str(mut))
        sel = ["-k", os.environ["MUTANTS_K"]] if os.environ.get("MUTANTS_K") else []
        p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider",
                            f"--basetemp={d / 'bt'}", TEST, *sel], cwd=str(REPO), env=env, capture_output=True, text=True,
                           timeout=1800)
        tail = [l for l in p.stdout.splitlines() if l.strip()][-1:] or [""]
        status = "KILLED" if p.returncode != 0 else "SURVIVED"
        results.append({"mutant": name, "status": status, "pytest_rc": p.returncode, "tail": tail[0],
                        "k": os.environ.get("MUTANTS_K", "")})
        print(name, status, tail[0], flush=True)
    suffix = f"_lane{lane}" if lanes > 1 else ""
    (scratch / f"mutants_s311a{suffix}.json").write_text(json.dumps(results, indent=2))
    sys.exit(0 if results and all(r["status"] == "KILLED" for r in results) else 1)


if __name__ == "__main__":
    main()
