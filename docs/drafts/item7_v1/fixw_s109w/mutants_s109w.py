"""[s109w] Mutants of backup patch v5 (block 2b), each run against
tests/test_walk_forward_gate_backup_race_s109w.py through S109W_BACKUP_PATCH.
Usage (tree root, lane env as tmp/one.sh): python3 -B docs/drafts/item7_v1/fixw_s109w/mutants_s109w.py <outdir>
KILLED = the suite fails with the mutant. Writes only under <outdir>."""
import os, subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
V5 = (HERE / "R1_tfm_state_backup_gate_state_v5.patch").read_text()
V4 = HERE.parent / "fixpass3_s109p" / "R1_tfm_state_backup_gate_state_v4.patch"
MUT = {
    "M1_live_paths_queued": [("add_file(gate_snap[rel], ", "add_file(src, "),
                             ("gate_add_journal(gate_snap[rel], ", "gate_add_journal(src, "),
                             ("gate_add_requests(gate_snap[rel], ", "gate_add_requests(src, ")],
    "M2_no_journal_lock": [("_gate_fcntl.flock(fd, _gate_fcntl.LOCK_SH | _gate_fcntl.LOCK_NB)", "pass")],
    "M3_timeout_reads_anyway": [("                    return None\n+                _gate_time.sleep",
                                 "                    break\n+                _gate_time.sleep")],
    "M4_stale_snapshot_reused": [("+        os.unlink(os.path.join(GATE_SNAP_DIR, f))", "+        pass")],
}
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
lines = []
for name, reps in list(MUT.items()) + [("V4_unfixed", None)]:
    if reps is None:
        p = V4
    else:
        t = V5
        for a, b in reps:
            a2, b2 = ("+" + a, "+" + b) if not a.startswith(" ") and not a.startswith("+") else (a, b)
            if a2 not in t:
                a2, b2 = a, b
            if t.count(a2) != 1 and name != "M1_live_paths_queued":
                lines.append(f"{name} NOT_APPLIED"); t = None; break
            t = t.replace(a2, b2)
        if t is None:
            continue
        p = out / f"{name}.patch"; p.write_text(t)
    r = subprocess.run([sys.executable, "-B", "-m", "pytest", "-p", "no:cacheprovider", "-q", "-x",
                        "--basetemp", str(out / f"pt_{name}"),
                        "tests/test_walk_forward_gate_backup_race_s109w.py",
                        "-k", "not test_R_before"],
                       env=dict(os.environ, S109W_BACKUP_PATCH=str(p)), capture_output=True, text=True)
    last = (r.stdout.strip().splitlines() or ["?"])[-1]
    lines.append(f"{name} {'KILLED' if r.returncode else 'SURVIVED'} :: {last}")
    print(lines[-1], flush=True)
(out / "mutants_result.txt").write_text("\n".join(lines) + "\n")
