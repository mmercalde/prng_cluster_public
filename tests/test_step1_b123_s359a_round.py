"""B123 fix round s359a (owner 2026-12-12 16:24 items 2a and 3).

C1: the settings-file writer refuses, with NO retry, rows whose checkpoint binding names another
run than the one this process's own record names for the same checkpoint id and row number, and
rows next to an own run record that cannot be read (attack s332a S1).
C2: the four sampler skip bounds (distributed_config.json search_bounds) are refused outside
0..2^31-1 by one check, SearchBounds.check_skip_bounds (attack s332a S2, as F5).
s363a (owner 2026-12-14 08:13): the ceiling is 2^31-2 (F3); a damaged own record alone opens its
refusal with B123_OWN_RECORD_UNREADABLE (L-J); see test_step1_b123_s363a_round.py for F1.

No GPU, no network, no host. Nothing here measures hit rate.
"""
import copy
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "attack_s332a"))
import test_step1_b123_published_trial_config as base   # noqa: E402
import test_s332a_attack as atk                          # noqa: E402

wo, wob, wif = base.wo, base.wob, base.wif
root = base.root
INT32_MAX = 2 ** 31 - 1
# s363a (owner 2026-12-14 08:13 F3): check_skip_bounds' ceiling is 2^31-2
KERNEL_MAX = 2 ** 31 - 2
FIELDS = ("min_skip_min", "max_skip_min", "min_skip_max", "max_skip_max")


# ================================================================== C1: writer refusal, no retry
def _refusal(root, e):
    data = json.loads(base._settings(root, e["generation_id"])[0].read_text())
    return [r for r in data["unavailable"] if r["row_trial_number"] == e["row_trial_number"]][0]


@pytest.mark.parametrize("stray_unreadable", [False, True], ids=["studies_readable", "stray_unreadable"])
def test_c1_two_runs_bound_one_row_refused_with_no_retry(root, stray_unreadable):
    """The concurrent-resume route of s332a S1: A's own record names (ck, 2) with A's identity,
    the binding names B. Refused with the fixed reason; neither retry field is set, also when a
    study was unreadable at write time (the case that used to seal B's identity)."""
    s0, s1, b_id, a_id, e = atk._two_processes_resume_one_checkpoint(root, stray_unreadable)
    assert e["settings_source"] == "unavailable"
    assert e["settings_unavailable_reason"].startswith(wob.B123_TWO_RUNS_BOUND_ROW)
    assert a_id in e["settings_unavailable_reason"] and b_id in e["settings_unavailable_reason"]
    r = _refusal(root, e)
    assert r["reason"].startswith(wob.B123_TWO_RUNS_BOUND_ROW)
    assert r["retry_checkpoint_run_id"] is None and r["retry_run_identity"] is None


def test_c1_damaged_own_record_refused_with_no_retry(root, monkeypatch):
    """Same route, a study unreadable at write time, and A's own run record damaged (a field
    changed without its sha256): which rows and run it names cannot be read. SHOULD: refused,
    no retry; never a look-up left to a reader."""
    real, seen = wob.write_published_trials_record, []

    def damage_own(artifact, trials, run_trial_numbers, **kw):
        out = []
        for t in trials:
            attrs = dict(t.user_attrs or {})
            if t.number in set(run_trial_numbers) and wob.STEP1_RUN_RECORD_ATTR in attrs:
                rec = dict(attrs[wob.STEP1_RUN_RECORD_ATTR])
                rec["seed_count"] = rec["seed_count"] + 1           # not resealed
                attrs[wob.STEP1_RUN_RECORD_ATTR] = rec
                t = copy.deepcopy(t)
                t.user_attrs = attrs
                seen.append(t.number)
            out.append(t)
        return real(artifact, out, run_trial_numbers, **kw)
    monkeypatch.setattr(wob, "write_published_trials_record", damage_own)
    s0, s1, b_id, a_id, e = atk._two_processes_resume_one_checkpoint(root, stray_unreadable=True)
    assert seen, "no own record was damaged"
    assert e["settings_source"] == "unavailable"
    assert e["settings_unavailable_reason"].startswith(
        wob.B123_OWN_RECORD_UNREADABLE), e["settings_unavailable_reason"]
    r = _refusal(root, e)
    assert r["retry_checkpoint_run_id"] is None and r["retry_run_identity"] is None


def _one_record(root):
    base._checkpoint_only(root, [(base.A, 3)], run_id="ck")
    trial = [t for t in wob.read_study_snapshot(
        root.tmp / "optuna_studies" / f"{root.studies[-1]}.db")[2] if t.number == 0][0]
    return trial, trial.user_attrs[wob.STEP1_RUN_RECORD_ATTR]


def test_c1_own_clash_unit_cases(root):
    """_b123_own_clash: own identity -> None; another identity -> refusal; another row number or
    checkpoint id -> None; damaged -> refusal; nothing of its own -> None."""
    trial, rec = _one_record(root)
    g = {"row_trial_number": rec["record_trial_number"]}
    me, other = rec["run_identity"], "0" * 32
    clash = wob._b123_own_clash
    assert clash([], g, "ck", other) is None
    assert clash([trial], g, "ck", me) is None
    why = clash([trial], g, "ck", other)
    assert why.startswith(wob.B123_TWO_RUNS_BOUND_ROW + ":") and other in why and me in why
    assert clash([trial], {"row_trial_number": rec["record_trial_number"] + 1}, "ck", other) is None
    assert clash([trial], g, "not-ck", other) is None

    class Damaged:
        number = trial.number
        user_attrs = {wob.STEP1_RUN_RECORD_ATTR: {**rec, "record_trial_number": 99}}
    for run in (me, other):
        assert clash([Damaged()], g, "ck", run).startswith(wob.B123_OWN_RECORD_UNREADABLE)
    # s363a (L-J): a readable clash is named even next to a damaged own record
    why = clash([Damaged(), trial], g, "ck", other)
    assert why.startswith(wob.B123_TWO_RUNS_BOUND_ROW + ":") and other in why


def test_c1_normal_resume_unchanged(root):
    """Control: a normal resume (one run per row number) still publishes earlier rows from the
    study; the refusal does not touch it."""
    atk.test_hold_normal_resume_twice_still_publishes_from_the_settings_file(root)


# ================================================================ C2: sampler skip bounds 0..2^31-1
def _sb(**over):
    return wo.SearchBounds(**{**dict(min_skip_min=0, max_skip_min=10, min_skip_max=10,
                                     max_skip_max=250), **over})


@pytest.mark.parametrize("field", FIELDS)
@pytest.mark.parametrize("value,ok", [(0, True), (KERNEL_MAX, True), (INT32_MAX, False),
                                      (2 ** 31, False), (2 ** 32 + 5, False), (-1, False),
                                      (True, False), (False, False), (10.0, False), ("10", False),
                                      (None, False)],
                         ids=["0", "2^31-2", "2^31-1", "2^31", "2^32+5", "neg", "bool_true",
                              "bool_false", "float", "str", "none"])
def test_c2_check_skip_bounds_edges(field, value, ok):
    b = _sb(**{field: value})
    if ok:
        assert b.check_skip_bounds() is b
    else:
        with pytest.raises(wo.SkipBoundsOutOfRangeError) as ex:
            b.check_skip_bounds("here")
        assert f"{field}={value!r}" in str(ex.value) and str(KERNEL_MAX) in str(ex.value)


def test_c2_check_names_every_bad_bound():
    with pytest.raises(wo.SkipBoundsOutOfRangeError) as ex:
        _sb(min_skip_min=-1, max_skip_max=2 ** 31).check_skip_bounds()
    assert "min_skip_min=-1" in str(ex.value) and f"max_skip_max={2 ** 31}" in str(ex.value)


def _config(tmp_path, skip_min=(0, 10), skip_max=(10, 250)):
    real = json.loads((base.ROOT / "distributed_config.json").read_text())
    real["search_bounds"]["skip_min"].update(min=skip_min[0], max=skip_min[1])
    real["search_bounds"]["skip_max"].update(min=skip_max[0], max=skip_max[1])
    p = tmp_path / "distributed_config.json"
    p.write_text(json.dumps(real))
    return p


def test_c2_tracked_config_passes():
    b = wo.SearchBounds.from_config(str(base.ROOT / "distributed_config.json"))
    assert (b.min_skip_min, b.max_skip_min, b.min_skip_max, b.max_skip_max) == (0, 10, 10, 250)


@pytest.mark.parametrize("skip_max,ok", [((10, KERNEL_MAX), True), ((10, INT32_MAX), False),
                                         ((10, 2 ** 31), False), ((10, 2 ** 32 + 5), False),
                                         ((-5, 250), False), ((10, True), False)],
                         ids=["2^31-2", "2^31-1", "2^31", "2^32+5", "neg", "bool"])
def test_c2_from_config_edges(tmp_path, skip_max, ok):
    p = _config(tmp_path, skip_max=skip_max)
    if ok:
        assert wo.SearchBounds.from_config(str(p)).max_skip_max == skip_max[1]
    else:
        with pytest.raises(wo.SkipBoundsOutOfRangeError) as ex:
            wo.SearchBounds.from_config(str(p))
        assert str(p) in str(ex.value)


def test_c2_edge_2_31_minus_2_is_dispatched(tmp_path, monkeypatch):
    """The largest legal bound (2^31-2, s363a F3) reaches the objective (the sieve) unchanged."""
    b = atk._bounds()
    b.min_skip_max = b.max_skip_max = KERNEL_MAX
    seen, err = atk._study_with(tmp_path, monkeypatch, b, None)
    assert err is None and seen and all(hi == KERNEL_MAX for _lo, hi in seen), (seen, err)


@pytest.mark.parametrize("over", [dict(min_skip_max=INT32_MAX, max_skip_max=INT32_MAX),
                                  dict(min_skip_max=2 ** 31, max_skip_max=2 ** 31),
                                  dict(max_skip_max=2 ** 32 + 5), dict(min_skip_min=-1),
                                  dict(max_skip_min=True)],
                         ids=["2^31-1", "2^31", "2^32+5", "neg", "bool"])
def test_c2_study_body_refuses_before_any_trial(tmp_path, monkeypatch, over):
    b = atk._bounds()
    for k, v in over.items():
        setattr(b, k, v)
    seen, err = atk._study_with(tmp_path, monkeypatch, b, None)
    assert seen == [] and err and err.startswith("SkipBoundsOutOfRangeError"), (seen, err)
    for db in (tmp_path / "optuna_studies").glob("*.db"):           # no trial was enqueued or run
        assert wob.read_study_snapshot(db)[2] == []


def test_c2_switch_off_preflight_refuses(tmp_path, monkeypatch):
    """Switch off (the default): the preflight loads the sampler bounds and refuses 2^31 with
    the child's preflight error; in range it returns None. Switch on: it reads nothing (the
    on-path check, _step1_skip_delivery_bounds_check, owns those bounds)."""
    monkeypatch.chdir(tmp_path)
    _config(tmp_path, skip_max=(10, 2 ** 31))
    with pytest.raises(wif.Step1SearchPreflightError) as ex:
        wif._step1_sampler_skip_bounds_int32_check(False)
    assert "max_skip_max=2147483648" in str(ex.value)
    assert wif._step1_sampler_skip_bounds_int32_check(True) is None
    _config(tmp_path, skip_max=(10, INT32_MAX))                       # s363a F3
    with pytest.raises(wif.Step1SearchPreflightError) as ex:
        wif._step1_sampler_skip_bounds_int32_check(False)
    assert "max_skip_max=2147483647" in str(ex.value)
    _config(tmp_path, skip_max=(10, KERNEL_MAX))
    assert wif._step1_sampler_skip_bounds_int32_check(False) is None


def test_c2_switch_on_bounds_check_keeps_its_error_class(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _config(tmp_path, skip_max=(10, 2 ** 31))
    with pytest.raises(wif.Step1SearchPreflightError):
        wif._step1_skip_delivery_bounds_check(True)


def test_c2_preflight_call_comes_before_any_study():
    """In optimize_window the switch-off check runs before the skip-delivery bounds check, the
    named-study check and any Optuna study."""
    src = Path(wif.__file__).read_text()
    at = src.index("        _step1_sampler_skip_bounds_int32_check(_s1_skip_delivery_on)\n")
    assert at < src.index("_s1_skip_bounds = _step1_skip_delivery_bounds_check(")
    assert at < src.index("bounds = _s1_skip_bounds if _s1_skip_bounds is not None else "
                          "SearchBounds.from_config()")
    body = src[src.index("    def optimize_window(self,"):]
    assert body.index("_step1_sampler_skip_bounds_int32_check(") < body.index("create_study")


def test_c2_main_check_comes_before_coordinator_and_dataset_gate():
    src = Path(wo.__file__).read_text()
    main = src[src.index("\ndef main():"):]
    at = main.index("            SearchBounds.from_config()\n        except SkipBoundsOutOfRangeError")
    assert at < main.index("_dsauth.run_start_dataset_gate(")
    assert at < main.index("results = run_bayesian_optimization(")
