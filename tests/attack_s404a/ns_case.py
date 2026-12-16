"""Run one same-namespace case inside `unshare -rm`: lander and coordinator share a private
mount namespace. argv[1] = base dir, argv[2] = case name. Prints the verdict as one line."""
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _s404a_common as c  # noqa: E402

base, case = Path(sys.argv[1]), sys.argv[2]
mod = c.load()
main = base / "main"


def mount(*a):
    subprocess.run(["mount", *a], check=True)


if case == "bind_whole_main_subdir":
    t = base / "mnt_bindmain"; t.mkdir(); mount("--bind", str(main), str(t)); cwd = t / "scripts"
elif case == "bind_subfolder":
    t = base / "mnt_bindsub"; t.mkdir(); mount("--bind", str(main / "scripts"), str(t)); cwd = t
elif case == "tmpfs_inside_main":
    t = main / "scratch"; t.mkdir(); mount("-t", "tmpfs", "none", str(t)); (t / "d").mkdir(); cwd = t / "d"
elif case == "proof_clone_on_other_fs":
    t = base / "mnt_scratch"; t.mkdir(); mount("-t", "tmpfs", "none", str(t))
    c.git("clone", "-q", str(main), str(t / "proof")); cwd = t / "proof" / "scripts"
elif case == "plain_dir_on_other_fs":
    t = base / "mnt_plain"; t.mkdir(); mount("-t", "tmpfs", "none", str(t)); (t / "d").mkdir(); cwd = t / "d"
else:
    raise SystemExit(f"unknown case {case}")

co = c.Coord(base, cwd)
try:
    probs, ignored = c.check(mod, main, co.pid, co.argv)
finally:
    co.close()
print("VERDICT", c.verdict(probs, ignored))
