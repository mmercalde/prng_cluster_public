#!/usr/bin/env python3
"""test_step2_launcher_c1.py: Step 2 repair C1, run_scorer_meta_optimizer.sh
(docs/drafts/step2_repair_v1/READY_C1.md).

Run from the repository root:   python3 -B -u tests/test_step2_launcher_c1.py

CPU only. No GPU, no rig, no network, no main-tree write, no /dev/shm. Every case runs the
launcher (a byte-identical copy of this tree's run_scorer_meta_optimizer.sh) with bash, cwd
in a fixture tree under <root>/logs/test_step2_launcher_c1/ (ignored), removed and recreated
each run, HOME pointed into the fixture.

The fixture tree holds:
  real code    utils/ (the input check and the finalizer validators it imports),
               prng_registry.py, generate_scorer_jobs.py (the real job generator and study)
  real data    a COPY of run H's finalizer-published generation (.s172_accumulator/,
               provenance.json and the NPZs, read from ~/skipsw_run_thr3030, never written),
               the root alias symlink, and a summary bidirectional_survivors.json written
               NEWER than the NPZ (the condition that reached the converter, Ch3 audit F1)
  stubs        ramdisk_preload.sh (copies into <fixture>/ramdisk/step2, the same
               existence-only "already loaded" rule as the real one),
               convert_survivors_to_binary.py (records that it ran, exits 1),
               scripts_coordinator.py (writes per-scenario trial results from scorer_jobs.json),
               coordinator.py (MultiGPUCoordinator.collect_scorer_results returns them and
               records its argument), scp / ssh (bash functions and PATH executables that
               record the call and touch nothing)

CASES (exit codes: 0 ok, 2 bad TRIALS, 3 input refused, 4 collection failed)
  K-GOOD           JSON newer than NPZ; exit 0; converter never ran; the alias is still the
                   same symlink; NPZ and sidecar bytes unchanged; the finalizer's own alias
                   check (_bootstrap_root_aliases) accepts the tree afterwards (F2); collect
                   called with TRIALS; config = the best finite trial's params; no scp
                   carries an NPZ; no ssh
  K-REGULAR-FILE   alias replaced by a regular file with the same bytes: exit 3, no preload
  K-MISSING        alias absent (the old code converted here): exit 3, converter never ran
  K-WRONG-LINK     alias points straight at the generation dir, not via current: exit 3
  K-TAMPERED-NPZ   one byte of the generation's NPZ changed: exit 3
  K-TAMPERED-SIDE  provenance.json edited: exit 3
  K-STALE-RAMDISK  a stale copy already "loaded" in the ramdisk: exit 3 after preload, no jobs
  K-PARTIAL        3 of 5 results: exit 4, no optimal_scorer_config.json
  K-ALL-NEGINF     5 of 5 at -inf: exit 4, no config
  K-FOREIGN        4 results + a stale trial 2 with other params: exit 4, no config
  K-DUPLICATE      5 results + a second copy of trial 1: exit 4, no config
  K-BAD-TRIALS     TRIALS 'abc', '0', and 'abc' with --min-collected 1: exit 2, nothing preloaded
  K-OLD-CONFIG     an old optimal_scorer_config.json present + partial collection: exit 4, the
                   old file is left byte-identical (recorded fact: the shell does not delete it)
  K-MIN-COLLECTED  --min-collected 3 with 3 of 5 results: exit 0; the config is the best of the
                   3; the shortfall is printed as a WARNING; the Collection line shows the minimum
  K-MIN-COLL-BAD   --min-collected 6 (> TRIALS), 0 and 'x': exit 2, nothing preloaded
  K-STEP2-OFF-FILES  Stage 1 switch (lead Q1, 2026-11-24): the default run (off) writes no pin and
                   exactly the file list of a pin run minus optimal_scorer_config.pin.json; the
                   config is byte-identical between the two
  K-STEP2-MODE-BAD --step2-config-mode 'on': exit 2, nothing preloaded
  K-SURV-MISMATCH  [s57f W-2] one trial's recorded survivors_sha256 is not this run's NPZ: exit 4
                   with STEP2 SURVIVORS HASH MISMATCH naming it, no config, no pin (off and pin)
  K-SURV-MISSING   [s57f W-2] one result without survivors_sha256 (old worker): the same
MUTANTS: one source change each to the launcher copy; each must make its named case fail.
"""
import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
os.environ["TFM_RIG_PROFILE"] = "config"   # [s42a] opt-out: config addresses (75dc413), so the base-identity gates compare like with like
sys.path.insert(0, str(ROOT))
OUT = ROOT / "logs" / "test_step2_launcher_c1"
LAUNCHER = ROOT / "run_scorer_meta_optimizer.sh"
RUNH = Path("/home/michael/skipsw_run_thr3030")
TRIALS = 5
LAUNCHER_SRC = LAUNCHER.read_text()

ACC = ".s172_accumulator"
ALIAS = "bidirectional_survivors_binary.npz"

STUB_PRELOAD = r'''#!/bin/bash
# TEST STUB of ramdisk_preload.sh: same interface, fixture-local, no ssh, no /dev/shm.
RAMDISK_DIR="${STEP2_TEST_FIXTURE}/ramdisk/step2"
RAMDISK_SENTINEL="${RAMDISK_DIR}/.ready"
preload_ramdisk() {
    echo "preload $*" >> "${STEP2_TEST_FIXTURE}/calls.log"
    mkdir -p "$RAMDISK_DIR"
    local all=1
    for f in "$@"; do [ -f "$RAMDISK_DIR/$(basename "$f")" ] || all=0; done
    if [ -f "$RAMDISK_SENTINEL" ] && [ $all -eq 1 ]; then
        echo "    stub: already loaded (existence only, like the real one)"; return 0
    fi
    for f in "$@"; do cp "$f" "$RAMDISK_DIR/"; done
    touch "$RAMDISK_SENTINEL"
}
clear_ramdisk() { rm -rf "${RAMDISK_DIR:?}"; }
# [s57f B-1] the real preload exports the nodes whose copies verified; this stub has only localhost
export _RAMDISK_VERIFIED_NODES=" localhost" _RAMDISK_DOWN_NODES=""
ramdisk_verified_only() {
    local n out=""
    for n in "$@"; do
        if [[ " $_RAMDISK_VERIFIED_NODES " == *" $n "* ]]; then out="$out $n"
        else echo "WARNING: ramdisk copies on $n were not checked by this run's preload (stub)" >&2; fi
    done
    echo "${out# }"
}
'''

STUB_CONVERTER = '''import sys, pathlib
pathlib.Path("CONVERTER_EXECUTED").write_text(" ".join(sys.argv))
sys.exit(1)
'''

STUB_SCRIPTS_COORD = '''import hashlib, json, os, sys
open(os.path.join(os.environ["STEP2_TEST_FIXTURE"], "calls.log"), "a").write("scripts_coordinator " + " ".join(sys.argv[1:]) + "\\n")
jobs = json.load(open("scorer_jobs.json"))
scen = os.environ.get("STEP2_TEST_SCENARIO", "good")
# [s57f W-2] each result carries the trace the real worker writes: the sha256 of the survivor file
surv = hashlib.sha256(open("bidirectional_survivors_binary.npz", "rb").read()).hexdigest()
res = []
for j in jobs:
    i = int(j["args"][3]); p = json.loads(j["args"][4])
    res.append({"trial_id": i, "params": p, "accuracy": 0.01 * (i + 1), "status": "success",
                "survivors_sha256": surv})
if scen == "partial":
    res = res[:3]
elif scen == "allneginf":
    for r in res: r["accuracy"] = float("-inf"); r["status"] = "error"
elif scen == "foreign":
    stale = dict(res[2]); stale["params"] = dict(stale["params"], residue_mod_1=stale["params"]["residue_mod_1"] % 15 + 6)
    res = [r for r in res if r["trial_id"] != 2] + [stale]
elif scen == "duplicate":
    res = res + [dict(res[1])]
elif scen == "survmismatch":      # [s57f W-2] one trial scored other survivor bytes
    res[1]["survivors_sha256"] = "f" * 64
elif scen == "survmissing":       # [s57f W-2] one result from an old worker (no trace)
    del res[1]["survivors_sha256"]
json.dump(res, open(os.path.join(os.environ["STEP2_TEST_FIXTURE"], "stub_results.json"), "w"))
'''

STUB_COORDINATOR = '''import json, os
class MultiGPUCoordinator:
    def __init__(self, config):
        self.config = config
    def collect_scorer_results(self, total_trials, **kw):   # [s43b] study_name, local_results_dir
        fx = os.environ["STEP2_TEST_FIXTURE"]
        open(os.path.join(fx, "calls.log"), "a").write(f"collect_scorer_results {total_trials!r}\\n")
        return json.load(open(os.path.join(fx, "stub_results.json")))
'''

NET_STUB = '#!/bin/bash\necho "$(basename "$0") $*" >> "${STEP2_TEST_FIXTURE}/net.log"\nexit 0\n'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def build(name, launcher_src=None):
    fx = OUT / name
    fx.mkdir(parents=True)
    (fx / "home").mkdir()
    (fx / "bin").mkdir()
    shutil.copytree(ROOT / "utils", fx / "utils", ignore=shutil.ignore_patterns("__pycache__"))
    for f in ("prng_registry.py", "generate_scorer_jobs.py"):
        shutil.copy2(ROOT / f, fx / f)
    (fx / "run_scorer_meta_optimizer.sh").write_text(launcher_src or LAUNCHER_SRC)
    (fx / "ramdisk_preload.sh").write_text(STUB_PRELOAD)
    (fx / "convert_survivors_to_binary.py").write_text(STUB_CONVERTER)
    (fx / "scripts_coordinator.py").write_text(STUB_SCRIPTS_COORD)
    (fx / "coordinator.py").write_text(STUB_COORDINATOR)
    for f in ("survivor_scorer.py", "reinforcement_engine.py", "scorer_trial_worker.py"):
        (fx / f).write_text("# placeholder for the stubbed code-push scp\n")
    for f in ("train_history.json", "holdout_history.json", "ml_coordinator_config.json",
              "distributed_config.json"):
        (fx / f).write_text("{}\n")
    for tool in ("scp", "ssh"):
        t = fx / "bin" / tool
        t.write_text(NET_STUB)
        t.chmod(t.stat().st_mode | stat.S_IXUSR)
    # a copy of run H's published generation, links recreated exactly
    cur = os.readlink(RUNH / ACC / "current")
    gen_src = RUNH / ACC / cur
    (fx / ACC / "generations").mkdir(parents=True)
    shutil.copytree(gen_src, fx / ACC / cur, symlinks=True)
    os.symlink(cur, fx / ACC / "current")
    os.symlink(f"{ACC}/current/{ALIAS}", fx / ALIAS)
    os.symlink(f"{ACC}/current/bidirectional_survivors_all.npz", fx / "bidirectional_survivors_all.npz")
    js = fx / "bidirectional_survivors.json"
    js.write_text(json.dumps({"summary": "decides no winner", "row_count": 12156}))
    gen_npz = fx / ACC / cur / ALIAS
    t = os.stat(gen_npz).st_mtime
    os.utime(js, (t + 5, t + 5))            # JSON newer than NPZ: the old -nt trigger
    return fx


def run(fx, *args, scenario="good"):
    env = {k: v for k, v in os.environ.items() if not k.startswith("BASH_FUNC_")}
    env.update(STEP2_TEST_FIXTURE=str(fx), STEP2_TEST_SCENARIO=scenario, HOME=str(fx / "home"),
               PATH=f"{fx / 'bin'}:{env['PATH']}", PYTHONDONTWRITEBYTECODE="1")
    # The venv activate script reads ${LD_LIBRARY_PATH} under the launcher's `set -u`; a login shell
    # sets it (~/.bashrc), a bare environment does not, and then activation fails at activate:70.
    # BASE's launcher behaves the same (set -euo pipefail, then source). Pin it so the suite does
    # not depend on how it was started.
    env.setdefault("LD_LIBRARY_PATH", "")
    # bash functions take precedence over PATH, so venv activation cannot unshadow them
    env["BASH_FUNC_scp%%"] = '() { echo "scp $*" >> "$STEP2_TEST_FIXTURE/net.log"; return 0; }'
    env["BASH_FUNC_ssh%%"] = '() { echo "ssh $*" >> "$STEP2_TEST_FIXTURE/net.log"; return 0; }'
    r = subprocess.run(["bash", "run_scorer_meta_optimizer.sh", *args], cwd=fx, env=env,
                       capture_output=True, text=True, timeout=300)
    (fx / "launcher.stdout").write_text(r.stdout)
    (fx / "launcher.stderr").write_text(r.stderr)
    return r


def lines(p):
    return Path(p).read_text().splitlines() if Path(p).exists() else []


def expect_rc(r, want, fx):
    assert r.returncode == want, (f"rc {r.returncode} != {want}; stderr tail: "
                                  f"{r.stderr.strip().splitlines()[-3:] if r.stderr.strip() else ''}")


def no_converter(fx):
    assert not (fx / "CONVERTER_EXECUTED").exists(), "the legacy converter ran"


def no_npz_scp(fx):
    bad = [l for l in lines(fx / "net.log") if ".npz" in l]
    assert not bad, f"scp/ssh carried an NPZ: {bad[:3]}"


def no_jobs(fx):
    assert not (fx / "scorer_jobs.json").exists(), "jobs were generated after a refusal"


def gen_npz(fx):
    return fx / ACC / os.readlink(fx / ACC / "current") / ALIAS


def side(fx):
    return fx / ACC / os.readlink(fx / ACC / "current") / "provenance.json"


# ----------------------------------------------------------------------------- cases
def k_good(src=None):
    fx = build("good", src)
    link0, npz0, side0 = os.readlink(fx / ALIAS), sha(gen_npz(fx)), sha(side(fx))
    r = run(fx, str(TRIALS), "--sample-size", "10")
    expect_rc(r, 0, fx)
    no_converter(fx)
    assert os.path.islink(fx / ALIAS) and os.readlink(fx / ALIAS) == link0, "alias changed"
    assert sha(gen_npz(fx)) == npz0 and sha(side(fx)) == side0, "generation bytes changed"
    from utils import run_finalizer as rf
    rf._bootstrap_root_aliases(fx)          # raises PublicationError if F2 had happened
    calls = lines(fx / "calls.log")
    assert f"collect_scorer_results {TRIALS}" in calls, f"collect calls: {[c for c in calls if 'collect' in c]}"
    assert (fx / "ramdisk" / "step2" / ALIAS).exists()
    cfg = json.loads((fx / "optimal_scorer_config.json").read_text())
    jobs = json.load(open(fx / "scorer_jobs.json"))
    best = json.loads(jobs[TRIALS - 1]["args"][4])   # accuracy 0.01*(i+1): the last is best
    want = {k: v for k, v in best.items() if k not in ("sample_size", "optuna_trial_number")}
    assert cfg == want, f"config {cfg} != best params {want}"
    no_npz_scp(fx)
    assert not [l for l in lines(fx / "net.log") if l.startswith("ssh")], "ssh was called"
    pushes = [l for l in lines(fx / "net.log") if l.startswith("scp")]
    assert f"Collection: {TRIALS} of {TRIALS} trials accepted (minimum {TRIALS})" in r.stdout, \
        "the collection summary line is missing"
    return (f"rc 0; alias intact; finalizer alias check OK; collect({TRIALS}); config = trial "
            f"{TRIALS - 1}; stubbed code-push scp calls {len(pushes)} (no NPZ)")


def _refused(name, mutate, src=None, before_preload=True):
    fx = build(name, src)
    mutate(fx)
    r = run(fx, str(TRIALS), "--sample-size", "10")
    expect_rc(r, 3, fx)
    no_converter(fx)
    no_jobs(fx)
    no_npz_scp(fx)
    pre = [l for l in lines(fx / "calls.log") if l.startswith("preload")]
    if before_preload:
        assert not pre, "preload ran before the refusal"
    assert "REFUSED" in r.stderr or "not this generation" in r.stderr, r.stderr[-300:]
    msg = [l for l in r.stderr.splitlines() if "REFUSED" in l or "ramdisk copy" in l]
    return f"rc 3; {msg[0][:150] if msg else ''}"


def k_regular_file(src=None):
    def m(fx):
        data = (fx / ALIAS).read_bytes()
        os.unlink(fx / ALIAS)
        (fx / ALIAS).write_bytes(data)
    return _refused("regular_file", m, src)


def k_missing(src=None):
    return _refused("missing", lambda fx: os.unlink(fx / ALIAS), src)


def k_wrong_link(src=None):
    def m(fx):
        os.unlink(fx / ALIAS)
        os.symlink(f"{ACC}/{os.readlink(fx / ACC / 'current')}/{ALIAS}", fx / ALIAS)
    return _refused("wrong_link", m, src)


def k_tampered_npz(src=None):
    def m(fx):
        p = gen_npz(fx)
        b = bytearray(p.read_bytes()); b[-1] ^= 0x01
        p.write_bytes(bytes(b))
    return _refused("tampered_npz", m, src)


def k_tampered_side(src=None):
    def m(fx):
        p = side(fx)
        d = json.loads(p.read_text()); d["row_count"] = d["row_count"] + 1
        p.write_text(json.dumps(d, sort_keys=True, separators=(",", ":")))
    return _refused("tampered_side", m, src)


def k_stale_ramdisk(src=None):
    def m(fx):
        rd = fx / "ramdisk" / "step2"
        rd.mkdir(parents=True)
        (rd / ALIAS).write_bytes(b"stale copy from another run")
        for f in ("train_history.json", "holdout_history.json"):
            (rd / f).write_text("{}\n")
        (rd / ".ready").touch()
    return _refused("stale_ramdisk", m, src, before_preload=False)


def _collect_fail(name, scenario, src=None, old_config=None):
    fx = build(name, src)
    if old_config is not None:
        (fx / "optimal_scorer_config.json").write_text(old_config)
    r = run(fx, str(TRIALS), "--sample-size", "10", scenario=scenario)
    expect_rc(r, 4, fx)
    no_converter(fx)
    if old_config is None:
        assert not (fx / "optimal_scorer_config.json").exists(), "config written on failure"
    else:
        assert (fx / "optimal_scorer_config.json").read_text() == old_config, "old config changed"
    assert not list(fx.glob("optimal_scorer_config.json.tmp.*")), "temp config left behind"
    errs = [l for l in r.stderr.splitlines() if l.startswith("ERROR")]
    return f"rc 4; {'; '.join(e[7:90] for e in errs[:2])}"


def k_partial(src=None):
    return _collect_fail("partial", "partial", src)


def k_all_neginf(src=None):
    return _collect_fail("allneginf", "allneginf", src)


def k_foreign(src=None):
    return _collect_fail("foreign", "foreign", src)


def k_duplicate(src=None):
    return _collect_fail("duplicate", "duplicate", src)


def k_old_config(src=None):
    return _collect_fail("old_config", "partial", src, old_config='{"stale": "2026-03-11"}\n')


def _surv_refused(name, scenario, mode, src=None):
    """[s57f W-2] owner 2026-12-02 13:04: a trial whose recorded survivors_sha256 is not this run's
    NPZ (artifact_sha256), or has none, is refused: named ERROR, exit 4, no config, no pin."""
    fx = build(name, src)
    r = run(fx, str(TRIALS), "--sample-size", "10", "--step2-config-mode", mode, scenario=scenario)
    expect_rc(r, 4, fx)
    assert "STEP2 SURVIVORS HASH MISMATCH" in r.stderr, f"no named error: {r.stderr[-300:]}"
    assert "(1, " in r.stderr.split("STEP2 SURVIVORS HASH MISMATCH", 1)[1], "trial 1 not named"
    assert not (fx / "optimal_scorer_config.json").exists(), "config written"
    assert not (fx / "optimal_scorer_config.pin.json").exists(), "pin written"
    return f"{mode}: rc 4, STEP2 SURVIVORS HASH MISMATCH names trial 1"


def k_surv_mismatch(src=None):
    return "; ".join(_surv_refused(f"survmismatch_{m}", "survmismatch", m, src) for m in ("off", "pin"))


def k_surv_missing(src=None):
    return "; ".join(_surv_refused(f"survmissing_{m}", "survmissing", m, src) for m in ("off", "pin"))


def k_bad_trials(src=None):
    out = []
    # the last case gives --min-collected explicitly, so only the TRIALS check can stop it
    for tag, args in (("abc", ["abc"]), ("0", ["0"]), ("abc_min1", ["abc", "--min-collected", "1"])):
        fx = build(f"bad_trials_{tag}", src)
        r = run(fx, *args)
        expect_rc(r, 2, fx)
        assert not lines(fx / "calls.log"), "something ran before the TRIALS check"
        out.append(f"{' '.join(args)!r} rc 2")
    return "; ".join(out) + "; nothing preloaded"


def k_min_collected(src=None):
    fx = build("min_collected", src)
    r = run(fx, str(TRIALS), "--sample-size", "10", "--min-collected", "3", scenario="partial")
    expect_rc(r, 0, fx)
    no_converter(fx)
    cfg = json.loads((fx / "optimal_scorer_config.json").read_text())
    jobs = json.load(open(fx / "scorer_jobs.json"))
    best = json.loads(jobs[2]["args"][4])            # trials 0-2 returned; trial 2 is highest
    want = {k: v for k, v in best.items() if k not in ("sample_size", "optuna_trial_number")}
    assert cfg == want, f"config {cfg} != best of the collected {want}"
    assert "accepted because 3 >= --min-collected 3" in r.stderr, "shortfall not reported"
    assert f"Collection: 3 of {TRIALS} trials accepted (minimum 3)" in r.stdout
    return "rc 0 at 3/5 with --min-collected 3; config = trial 2; shortfall warned"


def _file_list(fx):
    """Relative paths written in the fixture, with the epoch-named study DB normalised."""
    import re
    skip = {"launcher.stdout", "launcher.stderr", "calls.log", "net.log", "stub_results.json"}
    out = set()
    for p in fx.rglob("*"):
        if p.is_file() or p.is_symlink():
            rel = str(p.relative_to(fx))
            if rel in skip or rel.startswith("home/"):
                continue
            out.add(re.sub(r"scorer_meta_opt_\d+", "scorer_meta_opt_<epoch>", rel))
    return out


def k_step2_off_files(src=None):
    off = build("step2_off", src)
    r0 = run(off, str(TRIALS), "--sample-size", "10")
    expect_rc(r0, 0, off)
    assert not (off / "optimal_scorer_config.pin.json").exists(), "a pin was written with the switch off"
    assert "Pin:" not in r0.stdout, "the off run reported a pin"
    on = build("step2_pin", src)
    r1 = run(on, str(TRIALS), "--sample-size", "10", "--step2-config-mode", "pin")
    expect_rc(r1, 0, on)
    assert (on / "optimal_scorer_config.pin.json").exists(), "pin mode wrote no pin"
    fo, fp = _file_list(off), _file_list(on)
    assert fp - fo == {"optimal_scorer_config.pin.json"} and fo - fp == set(), \
        f"file lists differ beyond the pin: only-off {sorted(fo - fp)}, only-pin {sorted(fp - fo)}"
    # the trials are the same pre-sampled study only up to the TPE seed, so compare by shape:
    cfg_off = json.loads((off / "optimal_scorer_config.json").read_text())
    cfg_on = json.loads((on / "optimal_scorer_config.json").read_text())
    assert set(cfg_off) == set(cfg_on), "config keys differ between off and pin"
    assert (on / "optimal_scorer_config.json").read_bytes() == json.dumps(cfg_on, indent=2).encode(), \
        "pin mode changed the flat config's format"
    assert (off / "optimal_scorer_config.json").read_bytes() == json.dumps(cfg_off, indent=2).encode(), \
        "off mode changed the flat config's format"
    return f"off: {len(fo)} files, no pin; pin: the same + optimal_scorer_config.pin.json; config format identical"


def k_step2_mode_bad(src=None):
    fx = build("step2_mode_bad", src)
    r = run(fx, str(TRIALS), "--step2-config-mode", "on")
    expect_rc(r, 2, fx)
    assert not lines(fx / "calls.log"), "something ran before the --step2-config-mode check"
    return "'on' rc 2; nothing preloaded"


def k_min_coll_bad(src=None):
    out = []
    for v in (str(TRIALS + 1), "0", "x"):
        fx = build(f"min_coll_bad_{v}", src)
        r = run(fx, str(TRIALS), "--min-collected", v)
        expect_rc(r, 2, fx)
        assert not lines(fx / "calls.log"), "something ran before the --min-collected check"
        out.append(f"'{v}' rc 2")
    return "; ".join(out) + "; nothing preloaded"


def k_legacy(src=None):
    """[item 4 fix N4] --legacy-scoring builds the full generator command line: every job
    carries --use-legacy-scoring (generate_scorer_jobs.py:139-140), the study and the
    --sample-size, and the run completes (before the fix: rc 127, '--legacy-scoring: command
    not found', run_scorer_meta_optimizer.sh:169-170 at 435a46b)."""
    fx = build("legacy", src)
    r = run(fx, str(TRIALS), "--sample-size", "10", "--legacy-scoring")
    expect_rc(r, 0, fx)
    no_converter(fx)
    assert "command not found" not in r.stderr, r.stderr[-300:]
    jobs = json.load(open(fx / "scorer_jobs.json"))
    assert len(jobs) == TRIALS, f"{len(jobs)} jobs != {TRIALS}"
    for j in jobs:
        a = j["args"]
        assert "--use-legacy-scoring" in a[5:], f"job {j['job_id']} lacks --use-legacy-scoring: {a[5:]}"   # [s43b] not last: --per-study-results follows
        assert "--optuna-study-name" in a and "--optuna-study-db" in a, f"study args missing: {a[5:]}"
        assert json.loads(a[4]).get("sample_size") == 10, f"--sample-size not passed: {a[4][:120]}"
    assert "Scoring method: LEGACY" in r.stdout, "the generator did not report LEGACY"
    assert (fx / "optimal_scorer_config.json").exists(), "no config written"
    return f"rc 0; {TRIALS} jobs, each with --use-legacy-scoring, study args and sample_size 10"


# ----------------------------------------------------------------------------- [s43r] ramdisk
# The REAL ramdisk_preload.sh (RAMDISK_BASE redirected into the fixture), nodes localhost and
# stubnode. stubnode's /dev/shm stand-in is <fixture>/remote_rd: ssh commands naming the
# redirected RAMDISK_DIR run there; scp into it copies there (or fails, STEP2_TEST_SCP_FAIL=1).
# The scripts_coordinator stub runs the REAL ScriptsCoordinator assignment on the --config it is
# given (default distributed_config.json) and records it, then returns the usual stub results.
REAL_PRELOAD_SRC = (ROOT / "ramdisk_preload.sh").read_text()
PRELOAD_BASE_LINE = 'RAMDISK_BASE="/dev/shm/prng"'
RD_SSH = r'''() { echo "ssh $*" >> "$STEP2_TEST_FIXTURE/net.log"; shift; local c="$*";
  case "$c" in *"$RD_LOCAL"*) bash -c "${c//"$RD_LOCAL"/$RD_REMOTE}";; *) return 0;; esac; }'''
RD_SCP = r'''() { echo "scp $*" >> "$STEP2_TEST_FIXTURE/net.log"; local a=("$@"); local n=${#a[@]};
  local d="${a[$((n-1))]}"; case "$d" in *:*"$RD_LOCAL"*) ;; *) return 0;; esac;
  [ -n "${STEP2_TEST_SCP_FAIL:-}" ] && return 1; local s;
  for s in "${a[@]:0:$((n-1))}"; do [[ "$s" == -* ]] && continue; cp "$s" "$RD_REMOTE/" || return 1; done; }'''
ASSIGN_COORD = '''import importlib.util, json, os, sys
a = sys.argv[1:]
cfg = a[a.index("--config") + 1] if "--config" in a else "distributed_config.json"
spec = importlib.util.spec_from_file_location("real_sc", os.environ["REAL_SC"])
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
sc = m.ScriptsCoordinator(config_file=cfg, jobs_file="scorer_jobs.json", preserve_paths=True)
sc.load_config(); sc.load_jobs()
json.dump({h: [j.job_id for j in js] for h, js in sc.assign_jobs_to_nodes().items() if js},
          open(os.path.join(os.environ["STEP2_TEST_FIXTURE"], "assign.json"), "w"))
''' + STUB_SCRIPTS_COORD


def _rd_build(name, src=None):
    fx = build(name, src)
    if REAL_PRELOAD_SRC.count(PRELOAD_BASE_LINE) != 1:
        raise AssertionError("ramdisk_preload.sh: RAMDISK_BASE line not found once")
    (fx / "ramdisk_preload.sh").write_text(REAL_PRELOAD_SRC.replace(
        PRELOAD_BASE_LINE, f'RAMDISK_BASE="{fx}/rd_local/prng"'))
    (fx / "scripts_coordinator.py").write_text(ASSIGN_COORD)
    node = {"username": "michael", "gpu_count": 1, "gpu_type": "cpu", "script_path": str(fx),
            "python_env": sys.executable, "max_concurrent_script_jobs": 1}
    (fx / "distributed_config.json").write_text(json.dumps(
        {"nodes": [dict(node, hostname="localhost"), dict(node, hostname="stubnode", script_path="/nowhere")]}))
    rr = fx / "remote_rd"
    rr.mkdir()
    (rr / ALIAS).write_bytes(b"stale NPZ from another run, same name")      # B2: a stale same-named copy
    for f in ("train_history.json", "holdout_history.json"):
        (rr / f).write_text("{}\n")
    (rr / ".ready").touch()
    return fx


def _rd_run(fx, scp_fail=False):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("BASH_FUNC_", "_RAMDISK_"))}
    env.update(STEP2_TEST_FIXTURE=str(fx), STEP2_TEST_SCENARIO="good", HOME=str(fx / "home"),
               PATH=f"{fx / 'bin'}:{env['PATH']}", PYTHONDONTWRITEBYTECODE="1",
               RD_LOCAL=f"{fx}/rd_local/prng/step2", RD_REMOTE=str(fx / "remote_rd"),
               REAL_SC=str(ROOT / "scripts_coordinator.py"), STEP2_TEST_SCP_FAIL="1" if scp_fail else "")
    env.setdefault("LD_LIBRARY_PATH", "")
    env["BASH_FUNC_ssh%%"], env["BASH_FUNC_scp%%"] = RD_SSH, RD_SCP
    r = subprocess.run(["bash", "run_scorer_meta_optimizer.sh", str(TRIALS), "--sample-size", "10"], cwd=fx,
                       env=env, capture_output=True, text=True, timeout=300)
    (fx / "launcher.stdout").write_text(r.stdout)
    (fx / "launcher.stderr").write_text(r.stderr)
    coord = [l for l in lines(fx / "calls.log") if l.startswith("scripts_coordinator")]
    assign = json.loads((fx / "assign.json").read_text()) if (fx / "assign.json").exists() else None
    return r, coord, assign


def k_rd_remote_stale_reloaded(src=None):
    """[s43r, map B2] stubnode holds .ready and the three names, the NPZ with other bytes. The
    preload compares sha256 and reloads it; stubnode keeps its jobs; no dispatch config."""
    fx = _rd_build("rd_remote_stale", src)
    r, coord, assign = _rd_run(fx)
    expect_rc(r, 0, fx)
    assert sha(fx / "remote_rd" / ALIAS) == sha(gen_npz(fx)), "stubnode still holds the stale NPZ"
    assert "Already loaded" not in r.stdout, "the preload kept a cache by name"
    assert coord and "--config" not in coord[0], f"coordinator argv changed: {coord}"
    assert assign and sorted(assign) == ["localhost", "stubnode"], f"assignment {assign}"
    return f"rc 0; stubnode NPZ reloaded (sha256 = generation); real assignment {sorted(assign)}; argv {coord[0][20:]}"


def k_rd_node_copy_fails(src=None):
    """[s43r, map option R-b] the same stale stubnode, its copy fails: WARNING names it, the
    coordinator gets distributed_config.json less stubnode, the real assignment gives it no job,
    the run completes on localhost."""
    fx = _rd_build("rd_copy_fails", src)
    r, coord, assign = _rd_run(fx, scp_fail=True)
    expect_rc(r, 0, fx)
    assert "WARNING: ramdisk copies on stubnode do not match" in r.stdout, "no WARNING names stubnode"
    assert coord and "--config step2_dispatch_nodes.json" in coord[0], f"coordinator argv {coord}"
    cfg = json.loads((fx / "step2_dispatch_nodes.json").read_text())
    assert [n["hostname"] for n in cfg["nodes"]] == ["localhost"], cfg["nodes"]
    assert cfg["ramdisk_dispatch"]["excluded_nodes"] == ["stubnode"], cfg["ramdisk_dispatch"]
    assert assign and sorted(assign) == ["localhost"] and len(assign["localhost"]) == TRIALS, f"assignment {assign}"
    assert (fx / "optimal_scorer_config.json").exists(), "no config written"
    return f"rc 0; WARNING names stubnode; dispatch nodes ['localhost']; real assignment {assign}"


CASES = [
    ("K-GOOD", k_good), ("K-REGULAR-FILE", k_regular_file), ("K-MISSING", k_missing),
    ("K-WRONG-LINK", k_wrong_link), ("K-TAMPERED-NPZ", k_tampered_npz),
    ("K-TAMPERED-SIDE", k_tampered_side), ("K-STALE-RAMDISK", k_stale_ramdisk),
    ("K-PARTIAL", k_partial), ("K-ALL-NEGINF", k_all_neginf), ("K-FOREIGN", k_foreign),
    ("K-DUPLICATE", k_duplicate), ("K-BAD-TRIALS", k_bad_trials), ("K-OLD-CONFIG", k_old_config),
    ("K-MIN-COLLECTED", k_min_collected), ("K-MIN-COLL-BAD", k_min_coll_bad),
    ("K-STEP2-OFF-FILES", k_step2_off_files), ("K-STEP2-MODE-BAD", k_step2_mode_bad),
    ("K-LEGACY", k_legacy),
    ("K-RD-REMOTE-STALE", k_rd_remote_stale_reloaded), ("K-RD-COPY-FAILS", k_rd_node_copy_fails),   # [s43r]
    ("K-SURV-MISMATCH", k_surv_mismatch), ("K-SURV-MISSING", k_surv_missing),                      # [s57f W-2]
]

MUTANTS = [
    ("MS1 converter call reinstated",
     'echo "Verifying Step 2 input binding',
     'python3 convert_survivors_to_binary.py bidirectional_survivors.json --output x.npz || true\n'
     'echo "Verifying Step 2 input binding', k_good),
    ("MS2 input check skipped",
     "if ! INPUT_IDENTITY=$(python3 -m utils.step2_input_check --root .); then",
     "if ! INPUT_IDENTITY=$(echo skipped); then", k_tampered_npz),
    ("MS3 ramdisk copy check dropped",
     'if ! python3 -m utils.step2_input_check --root . --also-copy "${RAMDISK_DIR}/${SURVIVORS}" >/dev/null; then',
     "if false; then", k_stale_ramdisk),
    ("MS4 collection gate removed", "if problems:\n", "if False:\n", k_partial),
    ("MS5 collect_scorer_results(1) restored", "coord.collect_scorer_results(\n    trials,",
     "coord.collect_scorer_results(\n    1,", k_good),
    ("MS6 study binding removed", "        foreign.append(tid)\n        continue\n", "        pass\n",
     k_foreign),
    ("MS7 finite-value check removed", "if not finite:\n", "if False:\n", k_all_neginf),
    ("MS8 TRIALS validation removed", 'if ! [[ "$TRIALS" =~ ^[1-9][0-9]*$ ]]; then', "if false; then",
     k_bad_trials),
    ("MS9 --min-collected ignored (all TRIALS required)", "if len(accepted) < min_collected:",
     "if len(accepted) < trials:", k_min_collected),
    ("MS10 --min-collected upper bound removed", ' || [ "$MIN_COLLECTED" -gt "$TRIALS" ]', "",
     k_min_coll_bad),
    ("MS11 pin written with the switch off", "if step2_config_mode != 'pin':\n", "if False:\n",
     k_step2_off_files),
    ("MS12 Step 2 switch default flipped to pin", 'STEP2_CONFIG_MODE="off"\n', 'STEP2_CONFIG_MODE="pin"\n',
     k_step2_off_files),
    ("MS13 --step2-config-mode not validated",
     'if [ "$STEP2_CONFIG_MODE" != "off" ] && [ "$STEP2_CONFIG_MODE" != "pin" ]; then', "if false; then",
     k_step2_mode_bad),
    ("MS14 backslash before --legacy-scoring dropped (the 435a46b bug, N4)",
     "        --sample-size $SAMPLE_SIZE \\\n        --legacy-scoring\n",
     "        --sample-size $SAMPLE_SIZE\n        --legacy-scoring\n", k_legacy),
    ("MS15 [s43r] unverified-node dispatch config dropped",
     '--preserve-paths --local-tree launch "${STEP2_RAMDISK_CONFIG[@]}"',   # [s50c] anchor follows the s43b flag
     "--preserve-paths --local-tree launch", k_rd_node_copy_fails),
    ("MS16 [s57f W-2] survivors hash not compared",
     "    if result.get('survivors_sha256') != survivors_want:\n", "    if False:\n", k_surv_mismatch),
    ("MS17 [s57f W-2] a result without survivors_sha256 accepted",
     "    if result.get('survivors_sha256') != survivors_want:\n",
     "    if result.get('survivors_sha256', survivors_want) != survivors_want:\n", k_surv_missing),
]
# [s43r] mutants of the REAL preload the K-RD cases load (one change each)
PRELOAD_MUTANTS = [
    ("MP1 [s43r] name-only 'already loaded' restored (content compare dropped)",
     '    [ -n "$want" ] && [ "$got" = "$want" ]', '    [ -n "$want" ] && [ -n "$got" ]',
     k_rd_remote_stale_reloaded),
]


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    print("VERIFICATION test_step2_launcher_c1 START", flush=True)
    print(f"  run_scorer_meta_optimizer.sh sha256 {sha(LAUNCHER)}")
    print(f"  utils/step2_input_check.py sha256 {sha(ROOT / 'utils' / 'step2_input_check.py')}")
    print(f"  fixture generation copied from {RUNH / ACC / os.readlink(RUNH / ACC / 'current')}")
    passed = 0
    for name, fn in CASES:
        try:
            print(f"[PASS] {name}: {fn()}", flush=True)
            passed += 1
        except Exception as exc:                                       # noqa: BLE001
            print(f"[FAIL] {name}: {type(exc).__name__}: {str(exc)[:400]}", flush=True)
    killed = 0
    for i, (name, old, new, case) in enumerate(MUTANTS):
        n = LAUNCHER_SRC.count(old)
        if n != 1:
            print(f"[FAIL] {name}: anchor found {n} times", flush=True)
            continue
        src = LAUNCHER_SRC.replace(old, new)
        saved = OUT
        globals()["OUT"] = saved / f"mutant_{i + 1}"
        try:
            case(src)
            caught, why = False, ""
        except Exception as exc:                                       # noqa: BLE001
            caught, why = True, f"{type(exc).__name__}: {str(exc)[:160]}"
        finally:
            globals()["OUT"] = saved
        print(f"[{'KILLED' if caught else 'SURVIVED'}] {name} (by {case.__name__}) {why}", flush=True)
        killed += caught
    for name, old, new, case in PRELOAD_MUTANTS:                    # [s43r]
        global REAL_PRELOAD_SRC
        n = REAL_PRELOAD_SRC.count(old)
        if n != 1:
            print(f"[FAIL] {name}: anchor found {n} times", flush=True)
            continue
        saved_src, saved = REAL_PRELOAD_SRC, OUT
        REAL_PRELOAD_SRC = saved_src.replace(old, new)
        globals()["OUT"] = saved / f"mutant_{name.split()[0]}"
        try:
            case()
            caught, why = False, ""
        except Exception as exc:                                       # noqa: BLE001
            caught, why = True, f"{type(exc).__name__}: {str(exc)[:160]}"
        finally:
            REAL_PRELOAD_SRC, globals()["OUT"] = saved_src, saved
        print(f"[{'KILLED' if caught else 'SURVIVED'}] {name} (by {case.__name__}) {why}", flush=True)
        killed += caught
    # the run-H tree the fixture copied from must be untouched
    assert os.readlink(RUNH / ALIAS) == f"{ACC}/current/{ALIAS}"
    total = len(CASES) + len(MUTANTS) + len(PRELOAD_MUTANTS)
    print(f"\n{passed}/{len(CASES)} cases PASS; {killed}/{len(MUTANTS) + len(PRELOAD_MUTANTS)} mutants KILLED")
    ok = passed + killed == total
    print("RESULT: PASS" if ok else "RESULT: FAIL")
    print("VERIFICATION test_step2_launcher_c1 COMPLETE", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
