"""s397a probe: the e170f9b (pre-round-6) bodies of the nine d3 tests round 6 rewrote,
run unchanged against the round 6 module and its default legacy-checkpoint fixture.
Purpose: show whether d3 behaviour on legacy (pre-B160) checkpoints is unchanged by round 6.
Expected: passes on e170f9b (these are its own bodies) and on the round 6 tree."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import test_step1_b123_published_trial_config as _d3  # noqa
globals().update({k: v for k, v in vars(_d3).items() if not k.startswith(('test_', '__'))})  # helpers and fixtures, not d3's tests
from test_step1_b123_published_trial_config import (_checkpoint_only, _lose_file, _entry, _set_trial,
    _delete_result, _counts_never_stored, _found, _settings, _rehash, _lose, _sha)  # noqa

@pytest.mark.parametrize("own_bidi", [0, 5])
def test_s397a_legacy_checkpointed_rows_are_not_given_to_the_resuming_studys_own_trial(root, own_bidi):
    """Nothing is lost. Study 1's checkpoint (A2) is finished while resuming study 2, whose own
    unpublished trial 0 has the same window, ordinal and seed range at other thresholds."""
    _checkpoint_only(root, [(A2, 8)])
    _checkpoint_only(root, [(A, own_bidi)], run_id="other")
    c = root.run([(C, 0)], resume=root.studies[-1], resume_checkpoint="crashed")
    describes(c["published_trials"][0], A2, study_name=root.studies[0], trial_number=0, score=8.0,
              settings_source="settings_file", **thresholds(A2))

def test_s397a_legacy_equal_counts_in_two_studies_are_told_apart_by_the_checkpoint(root):
    """As above, with equal counts: the run records name the checkpoint the rows went to. Without
    the settings file that is not known any more, and the two are not guessed at."""
    _checkpoint_only(root, [(A2, 8)])
    _checkpoint_only(root, [(A, 8)], run_id="other")
    c = root.run([(C, 0)], resume=root.studies[-1], resume_checkpoint="crashed")
    describes(c["published_trials"][0], A2, study_name=root.studies[0], trial_number=0,
              settings_source="settings_file", **thresholds(A2))
    _lose_file(root)
    t = _entry()
    assert (t["settings_source"], t["forward_threshold"]) == ("unavailable", None)
    assert NOT_SEARCHED in t["settings_unavailable_reason"]

def test_s397a_legacy_one_checkpoint_id_used_by_two_runs_is_not_guessed_at(root):
    """An operator can set the id by hand (PRNG_CHECKPOINT_RUN_ID)."""
    _checkpoint_only(root, [(A2, 8)])
    _checkpoint_only(root, [(A, 8)])
    c = root.run([(C, 0)], resume=root.studies[-1], resume_checkpoint="crashed")
    t = c["published_trials"][0]
    assert (t["settings_source"], t["forward_threshold"]) == ("unavailable", None)
    # s326a: the checkpoint binds the rows to the second run, so its trial is the only hit; the
    # first run's trial names the same id and row number: the id matches two runs (owner 08:25)
    assert _found(1) in t["settings_unavailable_reason"]
    assert MORE_THAN_ONE in t["settings_unavailable_reason"]

def test_s397a_legacy_writer_takes_no_unproven_trial_while_a_study_is_unreadable(root):
    _checkpoint_only(root, [(A2, 8)])
    (root.tmp / "optuna_studies" / f"{root.studies[0]}.db").write_bytes(b"not a database" * 99)
    _checkpoint_only(root, [(A, 8)], run_id="other")
    c = root.run([(C, 2)], resume=root.studies[-1], resume_checkpoint="crashed")
    own, recovered = c["published_trials"]
    describes(own, C, settings_source="settings_file", **thresholds(C))   # ran in this process
    assert recovered["settings_source"] == "unavailable"
    assert root.studies[0] in recovered["settings_unavailable_reason"]

def test_s397a_legacy_a_trial_killed_after_its_counts_were_stored_is_a_doubt_too(root):
    """Its counts fit, but the kill left it RUNNING, and another study's run finishes its
    checkpoint. The look-alike that did finish is not proven."""
    _checkpoint_only(root, [(A2, 8)], run_id="other")
    _checkpoint_only(root, [(A, 8)])
    killed = root.studies[-1]
    _set_trial(root, killed, 0, state="RUNNING", datetime_complete=None)
    _delete_result(root, killed)            # Optuna's own result comes after the counts
    t = root.run([(C, 0)], resume=root.studies[0], resume_checkpoint="crashed")["published_trials"][0]
    assert (t["settings_source"], t["forward_threshold"]) == ("unavailable", None)
    assert f"{killed} trial 0: {NAMES} names these rows but the trial had not finished" in (
        t["settings_unavailable_reason"])

@pytest.mark.parametrize("state", ["RUNNING", "FAIL"])
def test_s397a_legacy_the_state_a_kill_or_an_error_leaves_is_a_doubt(root, state):
    """Mutants Y1 and Y2 (s212a): a real kill leaves the trial RUNNING, an error leaves it FAIL."""
    _checkpoint_only(root, [(A2, 8)], run_id="other")
    _counts_never_stored(root, [(A, 8)])
    dead = root.studies[-1]
    _set_trial(root, dead, 0, state=state,
               **({"datetime_complete": None} if state == "RUNNING" else {}))
    _delete_result(root, dead)
    t = root.run([(C, 0)], resume=root.studies[0], resume_checkpoint="crashed")["published_trials"][0]
    assert (t["settings_source"], t["forward_threshold"]) == ("unavailable", None)
    assert f"{dead} trial 0: {NAMES} names these rows but has no stored" in t["settings_unavailable_reason"]

@pytest.mark.parametrize("ran, read", [(UTC, WEST), (WEST, UTC), (WEST, WEST)])
def test_s397a_legacy_a_killed_run_in_another_time_zone_is_still_a_doubt(root, zone, ran, read):
    """Break 8 (s212a): Optuna stores local times without a zone."""
    zone(read)
    _checkpoint_only(root, [(A2, 8)], run_id="other")
    zone(ran)
    _counts_never_stored(root, [(A, 8)])
    zone(read)
    t = root.run([(C, 0)], resume=root.studies[0], resume_checkpoint="crashed")["published_trials"][0]
    assert (t["settings_source"], t["forward_threshold"]) == ("unavailable", None)
    assert f"{root.studies[1]} trial 0: {NAMES} names these rows" in t["settings_unavailable_reason"]

def test_s397a_legacy_order_inside_a_generation_comes_from_the_rows(root):
    """Not from the Optuna number: it means nothing across studies, may be unknown, and comes
    from a side file."""
    _checkpoint_only(root, [(C, 0), (C, 0), (A, 8)])
    root.run([(C, 0)])
    c = root.run([(B, 3, {"first_seed": 500})], resume=root.studies[-1],
                 resume_checkpoint="crashed")
    assert [(t["window_size"], t["trial_number"]) for t in c["published_trials"]] == [
        (39, 1), (12, 2)]
    gid = c["published_generation_id"]
    j = json.loads(_settings(root, gid)[0].read_text())
    next(t for t in j["trials"] if t["window_size"] == 12)["trial_number"] = 41
    _rehash(root, gid, json.dumps(j).encode())
    c = root.run([(C, 0)])
    assert [(t["window_size"], t["trial_number"]) for t in c["published_trials"]] == [
        (39, 1), (12, 41)]
    describes(c, B)
    _lose(root, gid)                               # s285a: both unavailable, order kept
    assert [(t["window_size"], t["trial_number"]) for t in
            wob.describe_published_generation()["published_trials"]] == [(39, None), (12, None)]

def test_s397a_legacy_f2_the_study_digest_is_kept(root):
    studies = root.tmp / "optuna_studies"
    real, read = wob.read_study_snapshot, {}

    def snapshot(db, *a):
        out = real(db, *a)
        read[Path(db).stem] = (out[0], _sha(db))
        return out
    _checkpoint_only(root, [(A, 8)])
    _checkpoint_only(root, [(B, 0)], run_id="empty")
    with root.mp.context() as m:
        m.setattr(wob, "read_study_snapshot", snapshot)
        c = root.run([(C, 2)], resume=root.studies[-1], resume_checkpoint="crashed")
    own, recovered = c["published_trials"]
    for t, name in ((own, root.studies[1]), (recovered, root.studies[0])):
        assert (t["settings_source"], t["study_name"]) == ("settings_file", name)
        assert t["settings_study_file_sha256"] == read[name][0] == read[name][1]
    record = json.loads(_settings(root, c["published_generation_id"])[0].read_text())
    assert record["lookup_study_files_sha256"] == {f"{n}.db": _sha(studies / f"{n}.db")
                                                   for n in sorted(set(root.studies))}
    c = root.run([(B, 1, {"first_seed": 700})])
    record = json.loads(_settings(root, c["published_generation_id"])[0].read_text())
    assert record["lookup_study_files_sha256"] is None                  # nothing was looked up

