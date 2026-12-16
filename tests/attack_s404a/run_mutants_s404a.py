"""Mutation runner for attack s404a. Each mutant: a copy of scripts/owner_land.py with one
text replacement, run against tests/test_owner_land_cwd_guard.py and tests/attack_s404a.
Usage: python run_mutants_s404a.py <repo_root> <workdir> <python>"""
import concurrent.futures as cf
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT, WORK, PY = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]

M = {
 "M01_no_nlink_check": [("    if current.st_nlink == 0:\n        raise FileNotFoundError(cwd)\n", "")],
 "M02_root_is_inside": [("            return False\n        current = parent", "            return True\n        current = parent")],
 "M03_ino_only": [("while not os.path.samestat(current, main):", "while not current.st_ino == main.st_ino:")],
 "M04_walk_by_path_parent": [('        cwd /= ".."', "        cwd = cwd.parent")],
 "M05_keep_GIT_env": [('env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}', "env = dict(os.environ)")],
 "M06_no_discovery_across_fs": [('env.update(LC_ALL="C", GIT_DISCOVERY_ACROSS_FILESYSTEM="1")', 'env.update(LC_ALL="C")')],
 "M07_any_128_is_outside": [('if (result.returncode == 128 and result.stderr.rstrip(b"\\n") ==\n                b"fatal: not a git repository (or any of the parent directories): .git"):', "if result.returncode == 128:")],
 "M08_not_worktree_raises": [('    if inside == b"false":\n        return None', '    if inside == b"false":\n        raise ValueError("not a work tree")')],
 "M09_main_common_none_is_outside": [('                        if main_common is None:\n                            raise ValueError(f"Git common directory missing for {repo}")\n', ""),
                                     ("inside = common.resolve(strict=True) == main_common.resolve(strict=True)", "inside = main_common is not None and common.resolve(strict=True) == main_common.resolve(strict=True)")],
 "M10_no_resolve_common": [("inside = common.resolve(strict=True) == main_common.resolve(strict=True)", "inside = common == main_common")],
 "M11_lookup_readlink_path": [('                    lookup = Path(f"/proc/{pid}/cwd")', "                    lookup = cwd")],
 "M12_moved_notice_refuses": [("        elif notice != ignored[pid]:\n            out(notice)", "        elif notice != ignored[pid]:\n            probs.append(notice)")],
 "M13_moved_notice_silent": [("        elif notice != ignored[pid]:\n            out(notice)", "        elif notice != ignored[pid]:\n            pass")],
 "M14_any_coordinator_label": [('if what.endswith(" (coordinator)"):', 'if "coordinator" in what:')],
 "M15_notices_only_when_clean": [("    for notice in ignored.values():\n        out(notice)\n", "    for notice in (ignored.values() if not probs else ()):\n        out(notice)\n")],
 "M16_git_cwd_realpath": [('subprocess.run(["git", *args], cwd=cwd,', 'subprocess.run(["git", *args], cwd=os.path.realpath(cwd),')],
 "M17_narrow_except": [("            except Exception:                          # any lookup", "            except (OSError, ValueError):  # any lookup")],
}


def run(name, reps):
    d = WORK / name
    shutil.rmtree(d, ignore_errors=True)
    (d / "scripts").mkdir(parents=True)
    shutil.copytree(ROOT / "tests" / "attack_s404a", d / "tests" / "attack_s404a",
                    ignore=shutil.ignore_patterns("__pycache__", "run_mutants*"))
    shutil.copy(ROOT / "tests" / "test_owner_land_cwd_guard.py", d / "tests")
    src = (ROOT / "scripts" / "owner_land.py").read_text()
    for old, new in reps:
        if src.count(old) != 1:
            return name, "BAD-PATTERN", "", ""
        src = src.replace(old, new)
    if name != "M00_unmutated":
        assert src != (ROOT / "scripts" / "owner_land.py").read_text()
    (d / "scripts" / "owner_land.py").write_text(src)
    env = dict(os.environ, TMPDIR=str(d), PYTHONDONTWRITEBYTECODE="1",
               S404A_SCRIPT=str(d / "scripts" / "owner_land.py"))
    res = []
    for label, target in (("pkg", "tests/test_owner_land_cwd_guard.py"), ("att", "tests/attack_s404a")):
        cp = subprocess.run([PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-rfX",
                             f"--basetemp={d}/bt_{label}", target], cwd=d, env=env,
                            capture_output=True, text=True, timeout=600)
        (d / f"{label}.log").write_text(cp.stdout + cp.stderr)
        last = (cp.stdout.strip().splitlines() or ["?"])[-1]
        failed = [l.split("::")[-1].split(" ")[0] for l in cp.stdout.splitlines() if l.startswith(("FAILED", "XPASS"))]
        res.append((cp.returncode, last, failed))
    return name, res


jobs = {"M00_unmutated": []} | M
with cf.ThreadPoolExecutor(max_workers=8) as ex:
    for out in ex.map(lambda kv: run(*kv), jobs.items()):
        name, res = out[0], out[1]
        if res == "BAD-PATTERN":
            print(name, "BAD-PATTERN"); continue
        killed = any(r[0] != 0 for r in res)
        print(f"{name}: {'KILLED' if killed else 'SURVIVED'} | pkg rc={res[0][0]} {res[0][1]} {res[0][2]} | att rc={res[1][0]} {res[1][1]} {res[1][2]}")
