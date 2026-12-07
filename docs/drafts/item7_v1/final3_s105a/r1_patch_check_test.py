"""s105a proof (not for landing): the R1 patch's keep/withhold rule on gate state folders made by
real gate tries (the blind suite's scenarios: real U2/U3/U4 code, child doubles, synthetic data).
Run from a lane copy of the tree (cwd = tree root). Executes ONLY the patch's '# 2b.' block,
taken from the patched copy of ~/bin/tfm_state_backup.sh, with HOME pointed at a fake home."""
import os
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path.cwd() / "tests"))
from test_walk_forward_gate_blind import *  # noqa: F401,F403,E402  fixtures root, scen
import test_walk_forward_gate_blind as B  # noqa: E402

PATCHED = Path(os.environ["S105A_PATCHED_SCRIPT"])
KEEP_DIR = Path(os.environ["S105A_R1_KEEP"])


def _block():
    s = PATCHED.read_text()
    i = s.index("# 2b. ~/tfm_gate_state")
    j = s.index("# 3. main-tree git-ignored config/state")
    return s[i:j]


def _run_block(home):
    inc, exc = [], []
    g = {"os": os, "HOME": str(home), "EXCLUDED": exc,
         "add_file": lambda src, dest: inc.append((src, dest)),
         "fsize": lambda p: os.lstat(p).st_size}
    exec(compile(_block(), "patch_block_2b", "exec"), g)
    return inc, exc


@pytest.mark.parametrize("case", ["insufficient", "error", "clean"])
def test_r1_rule_on_a_real_try_folder(scen, case):
    s, _ = B._skip_case(scen, case)
    s.run()
    src = Path(s.paths.root)
    home = KEEP_DIR / f"home_{case}"
    if home.exists():
        shutil.rmtree(home)
    shutil.copytree(src, home / "tfm_gate_state", symlinks=True)
    # an orphan folder as declare_try makes it (walk_forward_gate.py:747-750)
    td = home / "tfm_gate_state" / "tries" / s.slice
    orphan = td / "orphans" / "1_1700000000"
    shutil.copytree(td / "1", orphan)
    inc, exc = _run_block(home)
    every = sorted(str(p.relative_to(home / "tfm_gate_state"))
                   for p in (home / "tfm_gate_state").rglob("*") if p.is_file())
    kept = sorted(os.path.relpath(a, home / "tfm_gate_state") for a, _ in inc)
    assert all(d == os.path.join("gate_state", k) for (a, d), k in zip(sorted(inc), kept))
    tries_kept = [k for k in kept if k.startswith("tries/")]
    assert sorted(tries_kept) == sorted([f"tries/{s.slice}/1/declaration.json",
                                         f"tries/{s.slice}/1/arms_file.json",
                                         f"tries/{s.slice}/orphans/1_1700000000/declaration.json",
                                         f"tries/{s.slice}/orphans/1_1700000000/arms_file.json"]), tries_kept
    withheld = [e for e in every if e not in kept]
    assert withheld and all(w.startswith("tries/") for w in withheld), withheld
    assert f"tries/{s.slice}/1/gate_result.json" in withheld
    assert any(w.startswith(f"tries/{s.slice}/1/grade/") for w in withheld) or case == "error"
    assert [k for k in kept if not k.startswith("tries/")] == [e for e in every if not e.startswith("tries/")]
    assert "journal.jsonl" in kept
    assert len(exc) == 1 and exc[0][1] == -1 and "sealed per-try results" in exc[0][2]
    assert "gate_result" not in repr(exc)
    (KEEP_DIR / f"listing_{case}.txt").write_text(
        "KEPT\n" + "\n".join(kept) + "\nWITHHELD\n" + "\n".join(withheld) + "\nEXCLUDED_LINE\n"
        + repr(exc) + "\n")
    shutil.rmtree(home)
