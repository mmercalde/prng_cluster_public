"""B123 fix round s363a (owner 2026-12-14 08:13: F1, F3, L-J; attack s362a).

F1: a third process that resumes a checkpoint and publishes rows another run wrote seals NO retry
when the writer's lookup read a record naming the same (checkpoint id, row number) under another
run identity than the binding's (attack s362a F1; its red probe is carried here unchanged).
F3: check_skip_bounds' ceiling is 2^31-2; the CLI route without --config-file refuses 2^31-1 and
passes 2^31-2, measured in a subprocess with everything past the check stubbed (as s362a's
c2_cli_probe.py).
L-J: a resumed row refused only because an own run record cannot be read gets a reason that opens
with B123_OWN_RECORD_UNREADABLE, still with no retry.

No GPU, no network, no host. Nothing here measures hit rate.
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "attack_s332a"))
import test_step1_b123_published_trial_config as base   # noqa: E402
import test_s332a_attack as atk                          # noqa: E402

wo, wob = base.wo, base.wob
A, B, C = base.A, base.B, base.C
A2 = atk.A2
root = base.root
INT32_MAX = 2 ** 31 - 1
KERNEL_MAX = 2 ** 31 - 2


# ======================================================== F1: third-process writer (s362a probe)
def _a_dies_before_publish_c_publishes(root, stray_unreadable):
    """As s332a S1, but A crashes after its flush and before its publication (its rows are in
    `ck`; the binding of row 2 names B). A third process C resumes `ck` from A's study and
    publishes: row 2 is not C's own trial, so `_b123_own_clash` never sees A's record.
    (attack s362a, logs/s362a_probes/test_s362a_c1_probe.py, unchanged)"""
    # B160 and the owner's 2026-12-15 20:53 ruling refuse the modern
    # cross-study resume. The original interleaving below uses legacy data.
    base._check_modern_refusal_for_legacy_collision(root)
    ck_real = root.tmp / "ckpt"
    base._checkpoint_only(root, [(B, 3)], run_id="ck")                 # P0: row 1, study S0
    s0 = root.studies[-1]
    base._checkpoint_only(root, [(C, 2)], run_id="other")              # S1 for B
    s1 = root.studies[-1]
    ck_b = root.tmp / "ckpt_b"
    shutil.copytree(ck_real, ck_b, symlinks=True)
    with root.mp.context() as m:                                       # B, concurrent
        m.setenv("PRNG_CHECKPOINT_ROOT", str(ck_b))
        base._checkpoint_only(root, [(A2, 8, {"first_seed": 700})], run_id="ck",
                              resume=s1, resume_checkpoint="ck")
    b_binding = (atk._bind_dir(root, ck_b) / "2.json").read_bytes()
    b_id = json.loads(b_binding)["run_identity"]
    real_write = wob.write_row_run_binding
    a_ids = []

    def write_then_b_lands(checkpoint_dir, binding):
        real_write(checkpoint_dir, binding)
        if binding["record_trial_number"] == 2 and binding["checkpoint_run_id"] == "ck":
            a_ids.append(binding["run_identity"])
            (Path(checkpoint_dir) / wob.STEP1_ROW_RUNS_DIRNAME / "2.json").write_bytes(b_binding)
    with root.mp.context() as m:                                       # A, dies before publish
        m.setattr(wob, "write_row_run_binding", write_then_b_lands)
        base._checkpoint_only(root, [(A, 8, {"first_seed": 900})], run_id="ck",
                              resume=s0, resume_checkpoint="ck")
    assert a_ids and a_ids[0] != b_id
    if stray_unreadable:
        (atk._studies(root) / "stray.db").write_bytes(b"x")
    c = root.run([(B, 4, {"first_seed": 300})], resume=s0, resume_checkpoint="ck")   # C
    return s0, s1, b_id, a_ids[0], c


def _refusal_of(root, c, row):
    e = atk._by_row(c["published_trials"], row)
    data = json.loads(base._settings(root, e["generation_id"])[0].read_text())
    return e, [r for r in data["unavailable"] if r["row_trial_number"] == row][0]


def test_c1_third_process_writer_alone_reads_unavailable(root):
    """control (s362a): all studies readable -> A's record is a doubt -> unavailable, no retry."""
    s0, s1, b_id, a_id, c = _a_dies_before_publish_c_publishes(root, stray_unreadable=False)
    e, r = _refusal_of(root, c, 2)
    assert e["settings_source"] == "unavailable", atk._show(e)
    assert r["retry_checkpoint_run_id"] is None and r["retry_run_identity"] is None


def test_c1_third_process_writer_seals_retry_naming_other_run(root):
    """s362a F1 red probe, unchanged in its assertion. SHOULD: the settings file never names
    another run's identity in a retry for A's rows, and after A's study file is lost the rows read
    unavailable (owner 09:59)."""
    s0, s1, b_id, a_id, c = _a_dies_before_publish_c_publishes(root, stray_unreadable=True)
    e = atk._by_row(c["published_trials"], 2)
    gid = e["generation_id"]
    refusal = [r for r in json.loads(base._settings(root, gid)[0].read_text())["unavailable"]
               if r["row_trial_number"] == 2][0]
    sealed_b = refusal["retry_run_identity"] == b_id
    (atk._studies(root) / "stray.db").unlink()
    (atk._studies(root) / f"{s0}.db").unlink()             # A's (and C's) study file is lost
    later = atk._by_row(wob.describe_published_generation()["published_trials"], 2)
    assert not sealed_b and later["settings_source"] == "unavailable", (sealed_b, atk._show(later))


def test_c1_third_process_refusal_fields(root):
    """s363a F1: both retry fields null; the reason opens with B123_TWO_RUNS_BOUND_ROW and names
    A's run and the binding's run, and keeps the lookup's own reason after it."""
    s0, s1, b_id, a_id, c = _a_dies_before_publish_c_publishes(root, stray_unreadable=True)
    e, r = _refusal_of(root, c, 2)
    assert r["retry_checkpoint_run_id"] is None and r["retry_run_identity"] is None, r
    assert r["reason"].startswith(wob.B123_TWO_RUNS_BOUND_ROW + ":"), r["reason"]
    assert a_id in r["reason"] and b_id in r["reason"] and "stray.db unreadable" in r["reason"]
    assert e["settings_unavailable_reason"] == r["reason"]


def test_c1_unrelated_unreadable_still_seals_retry(root):
    """Control: a resumed row that no other run's record names, beside an unreadable study,
    still gets its retry (the F1 refusal is not wider than the clash)."""
    base._checkpoint_only(root, [(B, 3)], run_id="ck")
    s0 = root.studies[-1]
    (atk._studies(root) / "stray.db").write_bytes(b"x")
    c = root.run([(A, 5, {"first_seed": 900})], resume=s0, resume_checkpoint="ck")
    e, r = _refusal_of(root, c, 1)
    assert r["retry_checkpoint_run_id"] == "ck" and wob._b123_is_run_identity(
        r["retry_run_identity"]), r
    assert not r["reason"].startswith(wob.B123_TWO_RUNS_BOUND_ROW), r["reason"]


# ============================================================================ L-J wording
def test_lj_damaged_own_record_reason_says_own_record_unreadable(root):
    """s362a's L-J probe as a test: own record (row 2) damaged before the write, a study
    unreadable. Row 1 (resumed from P0, no clash) is refused with no retry; its reason opens with
    B123_OWN_RECORD_UNREADABLE, not with "two runs bound this row number"."""
    base._checkpoint_only(root, [(B, 3)], run_id="ck")
    s0 = root.studies[-1]
    (atk._studies(root) / "stray.db").write_bytes(b"x")
    real = wob.write_published_trials_record

    def damage(artifact, trials, nums, **kw):
        for t in trials:
            if t.number in set(nums) and wob.STEP1_RUN_RECORD_ATTR in (t.user_attrs or {}):
                t.user_attrs[wob.STEP1_RUN_RECORD_ATTR] = {
                    **t.user_attrs[wob.STEP1_RUN_RECORD_ATTR], "seed_count": 1}
        return real(artifact, trials, nums, **kw)
    with root.mp.context() as m:
        m.setattr(wob, "write_published_trials_record", damage)
        c = root.run([(A, 5, {"first_seed": 900})], resume=s0, resume_checkpoint="ck")
    e, r = _refusal_of(root, c, 1)
    assert e["settings_source"] == "unavailable"
    assert r["reason"].startswith(wob.B123_OWN_RECORD_UNREADABLE), r["reason"]
    assert not r["reason"].startswith(wob.B123_TWO_RUNS_BOUND_ROW)
    assert r["retry_checkpoint_run_id"] is None and r["retry_run_identity"] is None


# ============================================================ F3: CLI route, subprocess probe
_PROBE = Path(__file__).resolve().parent / "attack_s332a" / "b123_s363a_cli_probe.py"


@pytest.mark.parametrize("patch,rc,named", [
    ({}, 99, None),
    ({"skip_max": {"max": KERNEL_MAX}}, 99, None),
    ({"skip_max": {"min": KERNEL_MAX, "max": KERNEL_MAX}}, 99, None),
    ({"skip_max": {"max": INT32_MAX}}, 2, "max_skip_max=2147483647"),
    ({"skip_min": {"max": INT32_MAX}}, 2, "max_skip_min=2147483647"),
    ({"skip_max": {"max": 2 ** 31}}, 2, "max_skip_max=2147483648"),
    ({"skip_max": {"max": 2 ** 32 + 5}}, 2, "max_skip_max=4294967301"),
    ({"skip_min": {"min": -1}}, 2, "min_skip_min=-1"),
    ({"skip_min": {"max": True}}, 2, "max_skip_min=True"),
], ids=["tracked", "2^31-2", "2^31-2_both", "2^31-1", "skip_min_2^31-1", "2^31", "2^32+5",
        "neg", "bool"])
def test_f3_cli_without_config_file_route(tmp_path, patch, rc, named):
    """window_optimizer.py main() without --config-file, in a scratch cwd whose
    distributed_config.json has the given search bounds. Everything past the CLI check (execution
    set, dataset gate, coordinator, Optuna) is stubbed to exit 99, so nothing runs past it.
    rc 2 = parser.error naming the bound; rc 99 = passed on to the next gate."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("TFM_", "_RAMDISK_"))}
    env["CUDA_VISIBLE_DEVICES"] = ""
    p = subprocess.run([sys.executable, str(_PROBE), str(base.ROOT), str(tmp_path / "cwd"),
                        json.dumps(patch)], capture_output=True, text=True, env=env, timeout=300)
    out = p.stdout + p.stderr
    assert p.returncode == rc, out[-2000:]
    if named:
        assert named in out and str(KERNEL_MAX) in out, out[-2000:]
