#!/usr/bin/env python3
"""B136 mutants (s308a fix round). Each mutant is one replacement in a scratch copy of
meta_prediction_optimizer_anti_overfit.py; tests/test_b136_step5_all_families_failed.py runs against it
(B136_MPO=<copy>) and must go red. Nothing here measures hit rate.

Usage (from the repo root, venv active):
  python docs/drafts/step5_b136_20261211/mutants_s308a.py <scratch dir> [lane index] [lane count]
Writes <scratch dir>/mutants_s308a[_lane].json and prints one line per mutant. Exit 0 only if every mutant is killed.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SRC = REPO / "meta_prediction_optimizer_anti_overfit.py"
TEST = "tests/test_b136_step5_all_families_failed.py"

MUTANTS = [
    # parent: the exit rule
    ("M1_exit_for_always_3", "    if kinds and all(k.get(\"kind\") in B136_FIT_KINDS for k in kinds.values()):",
     "    if True:"),
    ("M2_exit_for_always_1", "    if kinds and all(k.get(\"kind\") in B136_FIT_KINDS for k in kinds.values()):",
     "    if False:"),
    ("M3_exit_for_any_instead_of_all", "    if kinds and all(k.get(\"kind\") in B136_FIT_KINDS for k in kinds.values()):",
     "    if kinds and any(k.get(\"kind\") in B136_FIT_KINDS for k in kinds.values()):"),
    ("M4_all_failed_any_instead_of_all", "all(rc != 0 for rc in codes.values())", "any(rc != 0 for rc in codes.values())"),
    ("M5_empty_record_counts", "return codes if codes and all(", "return codes if all("),
    ("M6_signal_codes_not_counted", "all(rc != 0 for rc in codes.values())", "all(rc > 0 for rc in codes.values())"),
    ("M7_code_4", "STEP5_ALL_FAMILIES_FAILED_EXIT = 3", "STEP5_ALL_FAMILIES_FAILED_EXIT = 4"),
    ("M8_apply_on_returns_1", "                return _b136[1]\n            return 1", "                return 1\n            return 1"),
    ("M9_apply_off_returns_0", "        _b136_say(_b136, \"no model of this run is canonical\")\n        return _b136[1]",
     "        _b136_say(_b136, \"no model of this run is canonical\")\n        return 0"),
    ("M10_record_on_partial_runs", "    codes = _b136_all_failed(summary[\"models\"])\n    if codes is None:\n        return None",
     "    codes = _b136_all_failed(summary[\"models\"]) or {m: r.get(\"returncode\") for m, r in summary[\"models\"].items()}\n"
     "    if not codes:\n        return None"),
    ("M11_kinds_not_recorded", "    summary[\"all_families_failed_kinds\"] = got\n", ""),
    # parent: reading the record
    ("M12_kinds_not_collected", "        if rc != 0:  # [B136 s308a] kept aside", "        if False:  # [B136 s308a] kept aside"),
    ("M13_no_record_path_given", "        env[B136_CHILD_OUTCOME_ENV] = os.path.abspath(_b136_rec)\n", ""),
    ("M14_stale_record_not_refused", "            if os.path.lexists(_b136_rec):", "            if False:"),
    ("M15_family_not_checked", " or rec.get(\"family\") != family:", ":"),
    ("M16_schema_not_checked", "if not isinstance(rec, dict) or rec.get(\"schema\") != B136_CHILD_OUTCOME_SCHEMA or",
     "if not isinstance(rec, dict) or"),
    ("M17_exit_not_checked", "kind not in B136_FIT_KINDS or rec.get(\"exit\") != rc or B136_FIT_KINDS[kind] != rc:",
     "kind not in B136_FIT_KINDS or B136_FIT_KINDS[kind] != rc:"),
    ("M18_kind_exit_pair_not_checked", "kind not in B136_FIT_KINDS or rec.get(\"exit\") != rc or B136_FIT_KINDS[kind] != rc:",
     "kind not in B136_FIT_KINDS or rec.get(\"exit\") != rc:"),
    ("M19_unreadable_record_raises", "    except (OSError, ValueError) as err:\n        return \"code_fault\"",
     "    except ZeroDivisionError as err:\n        return \"code_fault\""),
    # child: where a fit failure is raised
    ("M20_rows_val_not_checked", "    if n_train == 0 or n_val == 0:", "    if n_train == 0:"),
    ("M21_trainer_rows_not_checked", "        _b136_check_fit_rows(model_type, X_train, X_val)  # [B136 s308a]\n", ""),
    ("M22a_nn_optuna_trial_rows_not_checked",
     "        _b136_check_fit_rows(\"neural_net\", X_train, X_val)  # [B136 s308a]\n        npz_path = self._export_split_npz(X_train, y_train, X_val, y_val,\n",
     "        npz_path = self._export_split_npz(X_train, y_train, X_val, y_val,\n"),
    ("M22b_nn_final_fit_rows_not_checked",
     "        _b136_check_fit_rows(\"neural_net\", X_train, X_val)  # [B136 s308a]\n        # Export the exact split",
     "        # Export the exact split"),
    ("M23_empty_file_is_valueerror",
     "                if _b136_rows == 0:  # [B136 s308a]", "                if False:  # [B136 s308a]"),
    ("M24_no_ijson_empty_file_not_fit",
     "            if isinstance(data, list) and len(data) == 0:  # [B136 s308a] as the ijson path",
     "            if False:  # [B136 s308a] as the ijson path"),
    ("M25_nonfinite_r2_runtimeerror",
     "                raise Step5FitFailure(  # [B136 s308a] a RuntimeError as before: the fit gave no finite score",
     "                raise RuntimeError(  # [B136 s308a] a RuntimeError as before: the fit gave no finite score"),
    ("M26_nn_wrapper_loses_kind", "_b136_cls = Step5FitFailure if isinstance(e, Step5FitFailure) else RuntimeError",
     "_b136_cls = RuntimeError"),
    # child: main()
    ("M27_run_fit_failure_not_caught",
     "    except Step5FitFailure as e:  # [B136 s308a] only the named fit failures",
     "    except ZeroDivisionError as e:  # [B136 s308a] only the named fit failures"),
    ("M28_constructor_fit_failure_not_caught",
     "    except Step5FitFailure as e:  # [B136 s308a] the survivors file has no rows",
     "    except ZeroDivisionError as e:  # [B136 s308a] the survivors file has no rows"),
    ("M29_single_degenerate_exits_2", "        sys.exit(STEP5_ALL_FAMILIES_FAILED_EXIT)\n    \n    print()",
     "        sys.exit(2)\n    \n    print()"),
    ("M30_child_degenerate_takes_single_path",
     "        if os.environ.get('S88_COMPARE_MODELS_CHILD'):  # [B136 s308a] a compare child",
     "        if False:  # [B136 s308a] a compare child"),
    ("M31_child_degenerate_recorded_as_fit",
     "_b136_write_child_outcome(\"degenerate_signal\", args.model_type", "_b136_write_child_outcome(\"fit_failure\", args.model_type"),
    ("M32_record_write_failure_ignored",
     "    if not _b136_write_child_outcome(\"fit_failure\", family, err, STEP5_ALL_FAMILIES_FAILED_EXIT):\n        sys.exit(1)",
     "    _b136_write_child_outcome(\"fit_failure\", family, err, STEP5_ALL_FAMILIES_FAILED_EXIT)"),
    ("M33_record_written_outside_compare", "    if not path or not os.environ.get(\"S88_COMPARE_MODELS_CHILD\"):",
     "    if not path:"),
    ("M34_fit_failure_exit_1", "        sys.exit(1)\n    sys.exit(STEP5_ALL_FAMILIES_FAILED_EXIT)\n\n\ndef main():",
     "        sys.exit(1)\n    sys.exit(1)\n\n\ndef main():"),
]


def main():
    scratch = Path(sys.argv[1]).resolve()
    lane, lanes = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (0, 1)
    only = set(os.environ.get("MUTANTS_ONLY", "").split(",")) - {""}   # rerun named mutants only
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
        p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider",
                            f"--basetemp={d / 'bt'}", TEST], cwd=str(REPO), env=env, capture_output=True, text=True,
                           timeout=1800)
        tail = [l for l in p.stdout.splitlines() if l.strip()][-1:] or [""]
        status = "KILLED" if p.returncode != 0 else "SURVIVED"
        results.append({"mutant": name, "status": status, "pytest_rc": p.returncode, "tail": tail[0]})
        print(name, status, tail[0], flush=True)
    suffix = f"_lane{lane}" if lanes > 1 else ""
    (scratch / f"mutants_s308a{suffix}.json").write_text(json.dumps(results, indent=2))
    sys.exit(0 if all(r["status"] == "KILLED" for r in results) else 1)


if __name__ == "__main__":
    main()
