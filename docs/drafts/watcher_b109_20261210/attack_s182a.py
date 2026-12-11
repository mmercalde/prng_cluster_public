"""s182a attack on B109. Each test states the REQUIRED behaviour; a red test is a BREAK.
Run from the repo root: python3 -m pytest -q -p no:cacheprovider <this file>"""
import json, logging, re, subprocess, sys, types
from pathlib import Path
import numpy as np, pytest
REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO), str(REPO / "tests")]
import test_watcher_b109_loopback as T
from test_watcher_b109_loopback import Rig, on, WA, PARAMS, PINS


def base_module():
    src = subprocess.run(["git", "-C", str(REPO), "show", "dcbd478:agents/watcher_agent.py"],
                         capture_output=True, text=True, check=True).stdout
    assert "B109" not in src
    m = types.ModuleType("agents.watcher_agent_base")
    m.__file__, m.__package__ = str(REPO / "agents/watcher_agent.py"), "agents"
    sys.modules[m.__name__] = m
    exec(compile(src, m.__name__, "exec"), m.__dict__)
    return m


# ---------------- a. switch off = main
SCEN = {
    "pass_1_6ish": dict(own=[60], end=5, step5=(0,)),
    "zero_own": dict(own=[0], end=3),
    "step3_file_too_few": dict(own=[5], end=3, drop=200),
    "step5_rc1": dict(own=[60], end=5, step5=(1,)),
    "step5_rc2": dict(own=[60], end=5, step5=(2,)),
    "step5_rc3": dict(own=[60], end=5, step5=(3,)),
    "step5_sig9": dict(own=[60], end=5, step5=(-9,)),
    "unpinned": dict(own=[60], end=3, pins=None),
    "start2": dict(own=[], start=2, end=2),
    "halt_mid": dict(own=[0], end=3, halt=True),
}


def observe(W, d, mp, caplog, capsys, s, raw_policy):
    d = d / "run"          # same leaf name on both sides: texts quote it
    d.mkdir(parents=True)
    r = Rig(W, d, mp, own=s["own"], policy=None, step5=s.get("step5", (0,)),
            drop_scored=s.get("drop", 0), pins=s.get("pins", PINS))
    if raw_policy is not None:
        (d / "watcher_policies.json").write_text(raw_policy)
    if s.get("halt"):
        c = r.child
        r.child = lambda cmd, step: ((d / "halt").write_text("operator"), c(cmd, step))[1]
    caplog.clear(); capsys.readouterr()
    caplog.set_level(logging.DEBUG)
    r.run(start=s.get("start", 1), end=s["end"])
    scrub = lambda t: re.sub(r"\d{4}-\d\d-\d\d[T ][\d:.]+", "TS", re.sub(
        r"s5-\d{8}T\d{6}Z-[0-9a-f]{8}", "S5ID", t.replace(str(d), "TMP")))
    log = d / "watcher_decisions.jsonl"
    dec = [{k: v for k, v in json.loads(x).items() if k != "timestamp"}
           for x in log.read_text().splitlines()] if log.exists() else []
    out = dict(argv=scrub(str(r.argv)), dec=scrub(str(dec)), tg=scrub(str(r.texts)),
               halt=scrub((d / "halt").read_text()) if (d / "halt").exists() else None,
               retry=(r.agent.retry_counts, r.agent.total_retries, r.agent.current_step),
               search=r.ledger.search_state(r.first.search_id),
               logs=[scrub(x.getMessage()) for x in caplog.records if x.name == WA.logger.name
                     or "watcher" in x.name.lower()],
               files=sorted(str(p.relative_to(d)) for p in d.rglob("*") if p.is_file()
                            and ".s172" not in str(p)))
    out["stdout"] = scrub(capsys.readouterr().out)
    return out


OFF = {"absent": "{}", "off": json.dumps({"step1_loopback": on(mode="off")}),
       "shipped": (REPO / "watcher_policies.json").read_text(), "no_file": None}


@pytest.mark.parametrize("pol", OFF)
@pytest.mark.parametrize("name", SCEN)
def test_a_off_equals_main(name, pol, tmp_path, monkeypatch, caplog, capsys):
    b = observe(base_module(), tmp_path / "x", monkeypatch, caplog, capsys, SCEN[name], OFF[pol])
    n = observe(WA, tmp_path / "y", monkeypatch, caplog, capsys, SCEN[name], OFF[pol])
    assert b["logs"] and (name == "start2" or b["argv"] != "[]")
    import difflib
    for k in b:
        sm = difflib.SequenceMatcher(None, str(b[k]), str(n[k]), autojunk=False)
        assert b[k] == n[k], (k, [(str(b[k])[i1-40:i2+10], str(n[k])[j1-40:j2+10])
                                  for t, i1, i2, j1, j2 in sm.get_opcodes() if t != "equal"][:4])


def test_a_control_main_equals_main(tmp_path, monkeypatch, caplog, capsys):
    a, b = (observe(base_module(), tmp_path / x, monkeypatch, caplog, capsys, SCEN["pass_1_6ish"],
                    OFF["shipped"]) for x in "xy")
    assert a == b


def test_a_control_switch_on_is_seen(tmp_path, monkeypatch, caplog, capsys):
    """The comparison can go red: zero own survivors with the switch ON differs from main."""
    s = dict(own=[0, 60], end=3)
    b = observe(base_module(), tmp_path / "x", monkeypatch, caplog, capsys, s, json.dumps({"step1_loopback": on()}))
    n = observe(WA, tmp_path / "y", monkeypatch, caplog, capsys, s, json.dumps({"step1_loopback": on()}))
    assert {"argv", "dec", "tg", "search"} <= {k for k in b if b[k] != n[k]}


def test_a_unparseable_policy_same_as_main(tmp_path, monkeypatch, caplog, capsys):
    b = observe(base_module(), tmp_path / "x", monkeypatch, caplog, capsys, SCEN["zero_own"], "{bad")
    n = observe(WA, tmp_path / "y", monkeypatch, caplog, capsys, SCEN["zero_own"], "{bad")
    assert [k for k in b if b[k] != n[k]] == []


# ---------------- b. own count
def test_b_step3_overlapping_old_rows_not_charged(tmp_path, monkeypatch):
    """60 own survivors, ALL scored; 30 EARLIER rows inside the same interval are unscored.
    Own scored survivors are 60, so no loop-back."""
    r = Rig(WA, tmp_path, monkeypatch, own=[60, 60], policy=on())
    real = r.child

    def child(cmd, step):
        if step == 1:
            pub = r.publish
            def publish(own, start, prior_rows=200):
                a = np.arange
                orig = np.concatenate
                # earlier rows 0..199 replaced: 30 of them fall inside this run's interval
                monkeypatch.setattr(T.np, "concatenate", lambda xs: orig([start + 500 + a(30), a(170), xs[1]]))
                try:
                    pub(own, start, 200)
                finally:
                    monkeypatch.setattr(T.np, "concatenate", orig)
            r.publish = publish
            out = real(cmd, step)
            r.publish = pub
            return out
        if step == 3:
            rows = [int(x) for x in r.seeds if not 5500 <= x < 5530]
            Path("survivors_with_scores.json").write_text(json.dumps([{"seed": x} for x in rows]))
            r.argv.append((step, list(cmd)))
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return real(cmd, step)
    r.child = child
    r.run()
    assert not r.loops(), {k: r.loops()[0][k] for k in ("step", "own_survivors", "reasoning")}


def test_b_stale_step3_file_not_counted(tmp_path, monkeypatch):
    """Step 3 exits 0 without writing; a file from an earlier run holds the same seeds."""
    r = Rig(WA, tmp_path, monkeypatch, own=[60, 60], policy=on())
    (tmp_path / "survivors_with_scores.json").write_text(
        json.dumps([{"seed": x} for x in list(range(200)) + list(range(5000, 5060))]))
    real = r.child
    def child(cmd, step):
        if step == 3:
            r.argv.append((3, list(cmd)))
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return real(cmd, step)
    r.child = child
    r.run()
    assert r.halted or r.loops(), "stale scored file accepted as this run's"


def test_b_no_new_generation_refused(tmp_path, monkeypatch):
    r = Rig(WA, tmp_path, monkeypatch, own=[60], policy=on())
    r.publish(60, 5000)          # an earlier run's generation
    (tmp_path / "optimal_window_config.json").write_text(json.dumps({"window_size": 1, "offset": 2, "p": "x" * 60}))
    r.child = lambda cmd, step: (r.argv.append((step, cmd)), subprocess.CompletedProcess(cmd, 0, "", ""))[1]
    r.run()
    assert r.steps == [1] and r.halted and not r.loops()


def test_b_first_generation_zero_rows_loops(tmp_path, monkeypatch):
    r = Rig(WA, tmp_path, monkeypatch, own=[0, 60], policy=on())
    pub = r.publish
    r.publish = lambda own, start: pub(own, start, prior_rows=0 if own == 0 else 200)
    r.run()
    assert len(r.loops()) == 1 and r.loops()[0]["cumulative_rows"] == 0


def test_b_tampered_sidecar_refused(tmp_path, monkeypatch):
    r = Rig(WA, tmp_path, monkeypatch, own=[10], policy=on())
    real = r.child
    def child(cmd, step):
        out = real(cmd, step)
        p = next(Path(".s172_accumulator/current").resolve().glob("provenance.json"))
        p.write_text(p.read_text().replace('"l2_winner_count": 10', '"l2_winner_count": 99'))
        return out
    r.child = child
    r.run()
    assert r.halted and not r.loops()


def test_b_pass_decision_records_hashes(tmp_path, monkeypatch):
    """Rule 9: a window judged GOOD ENOUGH was decided by files too."""
    r = Rig(WA, tmp_path, monkeypatch, own=[60], policy=on()).run()
    sha = T.sha(Path(".s172_accumulator/current").resolve() / "provenance.json")
    assert sha in (tmp_path / "watcher_decisions.jsonl").read_text()


def test_b_step5_record_names_evidence(tmp_path, monkeypatch):
    r = Rig(WA, tmp_path, monkeypatch, own=[60, 60], policy=on(), step5=[3, 0]).run(end=5)
    assert r.loops()[0]["evidence"], "seed_start came from a sidecar the record does not name"


# ---------------- c. bound
def test_c_mixed_triggers_share_one_counter(tmp_path, monkeypatch):
    r = Rig(WA, tmp_path, monkeypatch, own=[0, 60, 60], policy=on(), step5=[3, 3]).run(end=5)
    assert r.steps == [1] + [1, 2, 3, 4, 5] * 2 and r.halted and len(r.loops()) == 2


def test_c_restart_does_not_reset(tmp_path, monkeypatch):
    """Killed after loop-back 2 of 2; the operator's or a supervisor's restart gets N more."""
    r = Rig(WA, tmp_path, monkeypatch, own=[0] * 9, policy=on(), pins=None)
    real = r.child
    class Die(BaseException): pass
    def child(cmd, step):
        if len(r.argv) == 2:
            raise Die
        return real(cmd, step)
    r.child = child
    with pytest.raises(Die):
        r.run()
    assert len(r.loops()) == 2
    r.child = real
    r.agent = WA.WatcherAgent(r.agent.config)
    r.run()
    assert len(r.loops()) <= 2, f"{len(r.loops())} loop-backs with max_loopbacks=2"


# ---------------- d. pins
def flags(argv):
    out, i = {}, 0
    a = argv[2:]
    while i < len(a):
        v = a[i + 1] if i + 1 < len(a) and not a[i + 1].startswith("--") else True
        out[a[i]] = v
        i += 1 if v is True else 2
    return out


def test_d_only_pins_and_search_id_differ(tmp_path, monkeypatch):
    r = Rig(WA, tmp_path, monkeypatch, own=[0, 60], policy=on()).run()
    a, b = flags(r.argv[0][1]), flags(r.argv[1][1])
    diff = {k for k in a.keys() | b.keys() if a.get(k) != b.get(k)}
    assert {k for k in diff if not k.startswith("--warm-start")} == {"--step1-search-id"}, diff
    assert len(diff) == 8


def test_d_failed_study_not_reused(tmp_path, monkeypatch):
    r = Rig(WA, tmp_path, monkeypatch, own=[0, 60], policy=on())
    r.agent.run_pipeline(1, 1, {**PARAMS, "study_name": "old", "resume_checkpoint": ""},
                         _operator_pin_params=PINS)
    a, b = flags(r.argv[0][1]), flags(r.argv[1][1])
    assert a["--study-name"] == "old" and "--study-name" not in b and "--resume-study" not in b


def test_d_step2_study_name_kept(tmp_path, monkeypatch):
    """study_name is declared by Step 2's manifest as well (scorer_meta.json:123)."""
    r = Rig(WA, tmp_path, monkeypatch, own=[60, 60], policy=on(), drop_scored=20)
    r.agent.run_pipeline(1, 3, {**PARAMS, "study_name": "old"}, _operator_pin_params=PINS)
    two = [a for s, a in r.argv if s == 2]
    assert len(two) == 2 and two[0] == two[1], (two[0], two[1])


# ---------------- e. who can start it
def test_e_facts_unpinned_agent_call_loops(tmp_path, monkeypatch):
    """Fact, not a defect: the approval route calls run_pipeline(a, b) with no params, no pins."""
    r = Rig(WA, tmp_path, monkeypatch, own=[0, 60], policy=on(), pins=None)
    r.ledger.close_search(r.first.search_id, "x")
    f = WA._step1_cli_final_params(r.agent, None, None)
    r.ledger.open_search(configuration=WA.step1_presented_configuration(f, None), range_start=5000,
        range_end_exclusive=9000, opened_reason="operator", opened_by_ref="t", repository_commit="t",
        dataset={"dataset_version_id": "v1", "dataset_sha256": "d" * 64,
                 "input_manifest_sha256": "m" * 64, "dataset_lineage_id": "lin"})
    r.agent.run_pipeline(1, 3)
    print(" ".join(r.argv[1][1]))
    assert r.steps == [1, 1, 2, 3]


# ---------------- f. halt and stop
@pytest.mark.parametrize("how", ["halt_file", "sigterm"])
def test_f_stop_during_failing_step_leaves_search_alone(how, tmp_path, monkeypatch):
    r = Rig(WA, tmp_path, monkeypatch, own=[0, 60], policy=on())
    real = r.child
    def child(cmd, step):
        out = real(cmd, step)
        if how == "halt_file":
            (tmp_path / "halt").write_text("operator stop")
        else:
            r.agent._pipeline_running = False      # what _graceful_shutdown does (:4216)
        return out
    r.child = child
    r.run()
    assert r.steps == [1], "a child was launched after the stop"
    assert r.ledger.search_state(r.first.search_id) == "open" and not r.loops(), \
        "no launch, but the operator's search was closed and a new one opened after the stop"


# ---------------- g. step 5 codes
@pytest.mark.parametrize("code,loops", [(1, 0), (2, 0), (3, 1), (-9, 0), (-15, 0), (-3, 0), (137, 0)])
def test_g_codes(code, loops, tmp_path, monkeypatch):
    r = Rig(WA, tmp_path, monkeypatch, own=[60, 60], policy=on(), step5=[code, 0]).run(end=5)
    assert len(r.loops()) == loops and r.halted == (not loops)


def test_g_timeout(tmp_path, monkeypatch):
    r = Rig(WA, tmp_path, monkeypatch, own=[60], policy=on())
    real = r.child
    def child(cmd, step):
        if step == 5:
            raise subprocess.TimeoutExpired(cmd, 1)
        return real(cmd, step)
    r.child = child
    r.run(end=5)
    assert r.halted and not r.loops()


def test_step1_nonzero_no_survivor_run_loops(tmp_path, monkeypatch):
    """Row B109: too few survivors at Step 1. Every trial pruned (forward 0) -> Step 1 exits 1."""
    r = Rig(WA, tmp_path, monkeypatch, own=[60], policy=on())
    n = []
    real = r.child
    def child(cmd, step):
        if not n:
            n.append(1); r.argv.append((1, list(cmd)))
            return subprocess.CompletedProcess(cmd, 1, stdout="Step1NoCreditError: S7 no credit", stderr="")
        return real(cmd, step)
    r.child = child
    r.run()
    assert r.loops() or not r.halted
