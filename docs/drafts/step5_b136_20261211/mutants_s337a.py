#!/usr/bin/env python3
"""B136 mutants, s337a round (held round d2; owner 2026-12-12 16:24 items 4, 5 and 2026-12-13 question card; attack
s331a A1-A3). s324a's 63 mutants (mutants_s324a.py; the input-check anchors this round rewrote are restated here, same
mutation, new text) plus this round's Q1-Q19. Each mutant is one replacement in a scratch copy of
meta_prediction_optimizer_anti_overfit.py; tests/test_b136_step5_all_families_failed.py runs against it
(B136_MPO=<copy>) and must go red. Nothing here measures hit rate.

Usage (from the repo root, venv active):
  python docs/drafts/step5_b136_20261211/mutants_s337a.py <scratch dir> [lane index] [lane count]
Env MUTANTS_ONLY=a,b reruns named mutants; MUTANTS_K=<expr> passes -k <expr> to pytest (a red in the selected tests
still kills). Writes <scratch dir>/mutants_s337a[_lane].json. Exit 0 only if all killed.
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

_spec = importlib.util.spec_from_file_location("mutants_s324a", str(HERE / "mutants_s324a.py"))
_m324 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_m324)

LACKING = ('    lacking = sum(counts[k] for k in ("missing", "null", "nonfinite", "not_number", "not_object"))\n')
IJSON_LOOP = ('                for i, item in enumerate(ijson.items(f, "item")):\n'
              '                    _see(i, item)\n')
JSON_LOOP = ('        for i, item in enumerate(data):\n'
             '            _see(i, item)\n')
IJSON_EXCEPT = ('        except (ValueError, ijson.JSONError) as err:  # ijson.JSONError is not a ValueError (ijson 3.4); '
                'NaN lands here\n            ijson_err = err\n            _reset()\n')

# s324a mutants whose anchor this round rewrote (same mutation, new text)
MOVED = {
    "N4_top_level_type_not_checked": (
        '                if first is not None and first[1] != "start_array":\n',
        '                if False:\n'),
    "N5_ijson_parse_error_not_caught": (
        "        except (ValueError, ijson.JSONError) as err:  # ijson.JSONError",
        "        except (ValueError,) as err:  # ijson.JSONError"),
    "N6_no_target_passes": (LACKING, "    lacking = 0\n"),
    "P2_ijson_scan_stops_at_first_target": (
        IJSON_LOOP, IJSON_LOOP + '                    if counts["ok"]:\n                        break\n'),
    "P3_no_ijson_scan_stops_at_first_target": (
        JSON_LOOP, JSON_LOOP + '            if counts["ok"]:\n                break\n'),
    "P4_count_not_named": (
        '        every = "every one" if lacking == rows else f"{lacking:,}"\n', '        every = "some"\n'),
    "P6_null_rows_not_counted": (LACKING, LACKING.replace('"null", ', "")),
    "N12_no_ijson_read_error_not_caught": (
        "        except (OSError, ValueError) as err:\n            err = ijson_err or err\n",
        "        except ZeroDivisionError as err:\n            err = ijson_err or err\n"),
}

NEW = [
    # 16:24 item 4: NaN/Infinity counts as missing
    ("Q1_nonfinite_is_ok", '    return "ok" if finite else "nonfinite"\n', '    return "ok"\n'),
    ("Q2_nonfinite_not_counted", LACKING, LACKING.replace('"nonfinite", ', "")),
    ("Q3_overflowing_int_is_ok", "    except OverflowError:   # an int beyond float range\n        finite = False\n",
     "    except OverflowError:   # an int beyond float range\n        finite = True\n"),
    # owner 2026-12-13: parse NaN-tolerant on both paths
    ("Q4_ijson_nan_refused_as_unreadable", IJSON_EXCEPT,
     IJSON_EXCEPT.replace("            _reset()\n",
                          '            return f"survivors file {survivors_file} cannot be read as JSON"\n')),
    ("Q5_no_reset_after_ijson_refusal", IJSON_EXCEPT, IJSON_EXCEPT.replace("            _reset()\n", "")),
    ("Q6_json_path_not_nan_tolerant", "                data = json.load(f, parse_constant=float)\n",
     "                data = json.load(f, parse_constant=lambda c: float(\"x\" + c))\n"),
    # 16:24 item 5: a non-number target exits 1
    ("Q7_bool_is_a_number", "    if isinstance(value, bool) or not isinstance(value, (int, float, decimal.Decimal)):\n",
     "    if not isinstance(value, (int, float, decimal.Decimal)):\n"),
    ("Q8_non_number_is_ok", '        return "not_number"\n', '        return "ok"\n'),
    ("Q9_string_is_a_number",
     "    if isinstance(value, bool) or not isinstance(value, (int, float, decimal.Decimal)):\n",
     "    if isinstance(value, bool) or not isinstance(value, (int, float, decimal.Decimal, str)):\n"),
    ("Q10_decimal_refused",
     "    if isinstance(value, bool) or not isinstance(value, (int, float, decimal.Decimal)):\n",
     "    if isinstance(value, bool) or not isinstance(value, (int, float)):\n"),
    ("Q11_not_number_not_counted", LACKING, LACKING.replace('"not_number", ', "")),
    # owner 2026-12-13: own parts, in the owner's order and words
    ("Q12_nonfinite_part_worded_as_not_a_number", '("nonfinite", "NaN/Infinity")', '("nonfinite", "not a number")'),
    ("Q13_not_number_part_dropped", '("not_number", "not a number"),', ""),
    ("Q14_no_thousands_separator", 'is missing from {every} of the {rows:,} survivor rows "',
     'is missing from {every} of the {rows} survivor rows "'),
    # 16:24 item 4: bad features and lacking targets, one message names both
    ("Q15_bad_features_hides_target", "        if not lacking:\n            return f\"{feat_msg}:",
     "        if True:\n            return f\"{feat_msg}:"),
    ("Q16_combined_message_drops_features",
     '            return f"{feat_msg}; and {target_msg}: an input or code fault; Step 5 does not fill it with 0.0"\n',
     '            return f"{target_msg}: an input or code fault; Step 5 does not fill it with 0.0"\n'),
    ("Q17_bad_rows_not_in_total", "    rows = sum(counts.values()) + len(bad)\n", "    rows = sum(counts.values())\n"),
    # a file neither parser can read keeps ijson's own error in the message (s324a's text, test_i1 not_json)
    ("Q19_broken_file_reports_json_error_not_ijson", "            err = ijson_err or err\n", "            pass\n"),
    ("Q18_bad_row_count_not_named", '        more = f" ({len(bad)} rows in all)" if len(bad) > 1 else ""\n',
     '        more = ""\n'),
]

MUTANTS = [(n, *MOVED[n]) if n in MOVED else (n, o, w) for n, o, w in _m324.MUTANTS] + NEW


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
                            f"--basetemp={d / 'bt'}", TEST, *sel], cwd=str(REPO), env=env, capture_output=True,
                           text=True, timeout=1800)
        tail = [l for l in p.stdout.splitlines() if l.strip()][-1:] or [""]
        status = "KILLED" if p.returncode != 0 else "SURVIVED"
        results.append({"mutant": name, "status": status, "pytest_rc": p.returncode, "tail": tail[0],
                        "k": os.environ.get("MUTANTS_K", "")})
        print(name, status, tail[0], flush=True)
    suffix = f"_lane{lane}" if lanes > 1 else ""
    (scratch / f"mutants_s337a{suffix}.json").write_text(json.dumps(results, indent=2))
    sys.exit(0 if results and all(r["status"] == "KILLED" for r in results) else 1)


if __name__ == "__main__":
    main()
