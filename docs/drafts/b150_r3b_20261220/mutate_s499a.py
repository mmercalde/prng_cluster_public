"""mutate.py ID FILE: apply mutant ID (one exact text edit, must hit exactly once) to FILE in place."""
import sys
M = {
 "K3_freeze_skips_json_rows": ("tests/test_b136_step5_all_families_failed.py",
     "    if got != J6_B150_JSON_ROWS_SRC:\n", "    if False:\n"),
 "K4_j6_json_cases_removed": ("tests/test_b136_step5_all_families_failed.py",
     "    for label, path, Xw, yw, block in cases:\n", "    for label, path, Xw, yw, block in cases[:0]:\n"),
 "K5_structure_all_files": ("tests/test_ch14_diag_land_defaults.py",
     "                if b150 and rel == B150_SIDECAR_REL:\n", "                if b150:\n"),
 "K6_additions_union": ("tests/test_ch14_diag_land_defaults.py",
     "    ok = added == want and not removed and argv_ok",
     "    ok = set(k for v in added.values() for k in v) == set(k for v in want.values() for k in v) and not removed and argv_ok"),
 "K1_json_rows_comment": ("meta_prediction_optimizer_anti_overfit.py",
     "    with open(survivors_file) as f:\n        return json.load(f)\n",
     "    # a comment\n    with open(survivors_file) as f:\n        return json.load(f)\n"),
 "K2_json_rows_fill_1": ("meta_prediction_optimizer_anti_overfit.py",
     "    with open(survivors_file) as f:\n        return json.load(f)\n",
     "    with open(survivors_file) as f:\n        _r = json.load(f)\n    for _i in _r:\n"
     "        if isinstance(_i, dict) and isinstance(_i.get('features'), dict):\n"
     "            _i['features'].setdefault('holdout_quality', 1.0)\n    return _r\n"),
}
mid, path = sys.argv[1], sys.argv[2]
ids = mid.split("+")
for i in ids:
    rel, old, new = M[i]
    p = path
    t = open(p).read()
    assert t.count(old) == 1, (i, t.count(old))
    open(p, "w").write(t.replace(old, new))
    print("applied", i, "to", p)
