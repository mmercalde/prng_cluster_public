"""s408a: six mutants of the attack agent's own against U-34 fix round 3 (s407a).
Harness copied from EVIDENCE_s407a_mutants.py.txt (run/kill logic and kill set
unchanged: the two verify suites, the s407a tests, test_u34b_allocation.py,
test_u34b_step1.py, attack_s385a, attack_s401a). The s408a attack tests are NOT
in the kill set: the question is what the shipped tests catch.
  MS1_F4_final_guard_only_for_cancel_seen  the final-version guard in
      queue_record applies to CANCEL_SEEN only (any other label may replace CLOSED)
  MS2_Q3b_disposed_listener_not_closed     close won, listener not closed
  MS3_F2a_observer_not_joined              close() does not join the observer
  MS4_F2a_stop_wake_read_as_cancel         the observer's stop check removed
  MS5_Q6b_handover_only_on_good_ack        the gate hands the failure over only
      when the retry ack's outcome is applied/repeat
  MS6_F4_final_wait_full_deadline          the final-record wait uses the full
      reaper deadline, not the time left
usage: python mutants_s408a.py <package tree> <out dir> [name ...]"""
import json, os, re, shutil, subprocess, sys, hashlib
from concurrent.futures import ThreadPoolExecutor
SRC, OUT = sys.argv[1], sys.argv[2]
AL = "miner/allocation.py"; S1 = "window_optimizer_integration_final.py"
M = {
 "MS1_F4_final_guard_only_for_cancel_seen": [(AL,
   "            final = self._final_record_queued\n            snap = None if final else self._snapshot_locked(label)\n",
   "            final = self._final_record_queued and label == \"CANCEL_SEEN\"\n            snap = None if final else self._snapshot_locked(label)\n")],
 "MS2_Q3b_disposed_listener_not_closed": [(AL,
   "                try:\n                    ls.close()\n                except OSError:\n                    pass\n                raise AllocationError(",
   "                raise AllocationError(")],
 "MS3_F2a_observer_not_joined": [(AL,
   "            obs.join(left)                               # [s407a F2a] bounded",
   "            pass")],
 "MS4_F2a_stop_wake_read_as_cancel": [(AL,
   "            if hit and self._observer_stop.is_set():\n                return            # [s407a F2a] close() woke us to stop, not a cancel\n",
   "")],
 "MS5_Q6b_handover_only_on_good_ack": [(AL,
   "        self.alloc.note_kernel_action_failures([rec])\n",
   "        if getattr(ack, \"outcome\", None) in (\"applied\", \"repeat\"):\n            self.alloc.note_kernel_action_failures([rec])\n")],
 "MS6_F4_final_wait_full_deadline": [(AL,
   "            if not final_job.done.wait(left()):",
   "            if not final_job.done.wait(self.reaper_deadline_s):")],
}
TESTS = ["tests/verify_s405a", "tests/verify_s406a", "tests/test_u34b_fix3_s407a.py",
         "tests/test_u34b_allocation.py", "tests/test_u34b_step1.py",
         "tests/attack_s385a", "tests/attack_s401a"]
os.makedirs(OUT, exist_ok=True)
def run(name, muts):
    d = os.path.join(OUT, name); shutil.rmtree(d, ignore_errors=True)
    shutil.copytree(SRC, d, symlinks=True, ignore=shutil.ignore_patterns("__pycache__"))
    for path, old, new in muts:
        p = os.path.join(d, path); s = open(p).read()
        assert s.count(old) == 1, (name, old[:60], s.count(old))
        open(p, "w").write(s.replace(old, new))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", TMPDIR=os.path.join(OUT, "tmp"))
    os.makedirs(env["TMPDIR"], exist_ok=True)
    log = os.path.join(OUT, name + ".log")
    with open(log, "w") as fh:
        rc = subprocess.call([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-rfE", *TESTS,
                              f"--basetemp={OUT}/bt_{name}"], cwd=d, env=env, stdout=fh, stderr=subprocess.STDOUT, timeout=1200)
    txt = open(log).read()
    failed = sorted(set(re.findall(r"^(?:FAILED|ERROR) (\S+)", txt, re.M)))
    shutil.rmtree(d, ignore_errors=True)
    return name, {"rc": rc, "failed": failed, "tail": txt.strip().splitlines()[-1],
                  "log_sha256": hashlib.sha256(txt.encode()).hexdigest()}
only = sys.argv[3:]
jobs = {"BASELINE": []} | {k: v for k, v in M.items() if not only or k in only}
with ThreadPoolExecutor(max_workers=8) as ex:
    res = dict(ex.map(lambda kv: run(*kv), jobs.items()))
base = set(res["BASELINE"]["failed"])
for k, v in res.items():
    v["new_failures"] = sorted(set(v["failed"]) - base)
    v["verdict"] = "BASELINE" if k == "BASELINE" else ("KILLED" if v["new_failures"] else "SURVIVED")
    print(f"{k:45s} {v['verdict']:9s} {v['tail']}  new={[f.split('::')[-1] for f in v['new_failures']]}", flush=True)
json.dump(res, open(os.path.join(OUT, "summary.json"), "w"), indent=1, sort_keys=True)
