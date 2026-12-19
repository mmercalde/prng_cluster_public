"""s396a D: own mutants, one per fix item; each run against all d7b suites (scratch)."""
import json, os, shutil, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

root = Path(sys.argv[1])
rec, sel, reds = "scripts/proof_record.py", "scripts/proof_select_measured.py", "scripts/proof_main_reds.json"
cases = [
 ("0 control", rec, "no change", "def listed_signature(", "def listed_signature("),
 ("1 GAP-2", rec, "drop Step 0 completion-sentinel agreement",
  'and sentinel == ("FAIL" if failures else "PASS") and rc == bool(failures)', 'and rc == bool(failures)'),
 ("2 B4b", reds, "admission-stall entry matched as tail, not exact",
  '"path": "tests/test_s172_admission_stall.py",\n      "args": [],\n      "match": "exact"',
  '"path": "tests/test_s172_admission_stall.py",\n      "args": [],\n      "match": "tail"'),
 ("3 B6b", sel, "ignore package (directory) names when finding shadows",
  "old_modules.update(path.parts[:-1])", "pass"),
 ("4 GAP-T", sel, "accept a map whose eligible flag is false",
  'or model["eligible"] is not True', ''),
 ("5 mask", rec, "tail rule loses its word boundary",
  'message.endswith(" " + rule[1])', 'message.endswith(rule[1])'),
 ("6 similar", rec, "drop the failure-count equality in listed_signature (zip truncates)",
  "if len(signature) == len(outcome.failures) and all(", "if all("),
]
suites = ["tests/test_proof_select.py", "tests/test_proof_record.py", "tests/test_proof_select_measured.py",
          "tests/attack_s387a", "tests/attack_s389a"]

def run(case):
    tag, module, desc, old, new = case
    tree = Path(tempfile.mkdtemp(prefix="s396a-mut-"))
    shutil.copytree(root / "scripts", tree / "scripts")
    shutil.copytree(root / "tests", tree / "tests", ignore=shutil.ignore_patterns("attack_s396a"))
    shutil.copytree(root / "docs/drafts/d7b_measured_selection_20261214", tree / "docs/drafts/d7b_measured_selection_20261214")
    src = (tree / module).read_text()
    assert src.count(old) == 1, (tag, src.count(old))
    (tree / module).write_text(src.replace(old, new, 1))
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="")
    p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--deselect", "tests/attack_s387a/test_s387a_attacks.py::test_break_b2_main_red_file_is_not_gitignored", *suites],
                       cwd=tree, env=env, capture_output=True, text=True)
    last = p.stdout.strip().splitlines()[-1]
    failed = [l for l in p.stdout.splitlines() if l.startswith("FAILED")]
    shutil.rmtree(tree)
    return [tag, desc, p.returncode, last, failed[:3]]

with ThreadPoolExecutor(7) as pool:
    for row in pool.map(run, cases):
        print(json.dumps(row), flush=True)
