#!/usr/bin/env python3
"""B136 mutants, s324a round (owner 12-12 09:38; attack s317a B1-B3). s311a's 52 mutants (mutants_s311a.py; the
input-check anchors this round rewrote are restated here, same mutation) plus this round's P1-P11. Each mutant is one
replacement in a scratch copy of meta_prediction_optimizer_anti_overfit.py; tests/test_b136_step5_all_families_failed.py
runs against it (B136_MPO=<copy>) and must go red. Nothing here measures hit rate.

Usage (from the repo root, venv active):
  python docs/drafts/step5_b136_20261211/mutants_s324a.py <scratch dir> [lane index] [lane count]
Env MUTANTS_ONLY=a,b reruns named mutants; MUTANTS_K=<expr> passes -k <expr> to pytest (a red in the selected tests
still kills). Writes <scratch dir>/mutants_s324a[_lane].json. Exit 0 only if all killed.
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

_spec = importlib.util.spec_from_file_location("mutants_s311a", str(HERE / "mutants_s311a.py"))
_m311 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_m311)

# s311a mutants whose anchor this round rewrote (same mutation, new text)
MOVED = {
    "N6_no_target_passes": (
        "    lacking = counts[\"missing\"] + counts[\"null\"] + counts[\"not_object\"]\n",
        "    lacking = 0\n"),
    "N7_empty_list_refused": (
        "    if rows == 0:\n        return None\n",
        "    if rows == 0:\n        return \"no rows\"\n"),
    "N8_ijson_only_top_level_target": (
        "    if B136_TARGET_FIELD in features:\n        value = features[B136_TARGET_FIELD]\n    elif",
        "    if False:\n        value = features[B136_TARGET_FIELD]\n    elif"),
    "N9_ijson_only_features_target": (
        "    elif B136_TARGET_FIELD in item:\n", "    elif False:\n"),
    "N11_no_ijson_target_not_checked": (
        "        for i, item in enumerate(data):\n", "        for i, item in enumerate(data[:0]):\n"),
}

NEW = [
    # owner 09:38: any row without the target -> 1, field and count named
    ("P1_only_all_missing_refused", "    if lacking:\n", "    if lacking == rows:\n"),
    ("P2_ijson_scan_stops_at_first_target",
     "            for i, item in enumerate(ijson.items(f, \"item\")):\n                if not _see(i, item):",
     "            for i, item in enumerate(ijson.items(f, \"item\")):\n                if not _see(i, item) or counts[\"ok\"]:"),
    ("P3_no_ijson_scan_stops_at_first_target",
     "        for i, item in enumerate(data):\n            if not _see(i, item):",
     "        for i, item in enumerate(data):\n            if not _see(i, item) or counts[\"ok\"]:"),
    ("P4_count_not_named", "        every = \"every one\" if lacking == rows else f\"{lacking}\"\n",
     "        every = \"some\"\n"),
    # s317a B1: null counts as missing (one constant)
    ("P5_null_not_missing", "B136_NULL_TARGET_IS_MISSING = True\n", "B136_NULL_TARGET_IS_MISSING = False\n"),
    ("P6_null_rows_not_counted", "    lacking = counts[\"missing\"] + counts[\"null\"] + counts[\"not_object\"]\n",
     "    lacking = counts[\"missing\"] + counts[\"not_object\"]\n"),
    ("P7_non_object_row_passes", "    if not isinstance(item, dict):\n        return \"not_object\"\n",
     "    if not isinstance(item, dict):\n        return \"ok\"\n"),
    # s317a B2: an empty test split when a working split exists
    ("P8_empty_split_not_checked", "    if int(rows * th) == 0 and _b136_split_can_work(rows):\n",
     "    if False:\n"),
    ("P9_empty_split_refused_for_tiny_windows", "    if int(rows * th) == 0 and _b136_split_can_work(rows):\n",
     "    if int(rows * th) == 0:\n"),
    ("P10_split_rule_off_by_one", "    train_val = rows - 1\n", "    train_val = rows\n"),
    # s317a B3: a 'features' that is not an object
    ("P11_bad_features_not_refused",
     "    if \"features\" in item and not isinstance(item[\"features\"], dict):\n        return \"bad_features\"\n",
     "    if False:\n        return \"bad_features\"\n"),
]

MUTANTS = [(n, *MOVED[n]) if n in MOVED else (n, o, w) for n, o, w in _m311.MUTANTS] + NEW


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
    (scratch / f"mutants_s324a{suffix}.json").write_text(json.dumps(results, indent=2))
    sys.exit(0 if results and all(r["status"] == "KILLED" for r in results) else 1)


if __name__ == "__main__":
    main()
