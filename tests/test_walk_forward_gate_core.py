#!/usr/bin/env python3
"""Gates of unit U2 (item 7 Lane 1, gate core): G08 e, G09, G10, G10b, G12, G14 b, G15, G19c,
G20, G26, G27 c, G30, G31, G35, the CLI contract (brief §2.4) and the config loader.

Run: python -m pytest tests/test_walk_forward_gate_core.py   (CPU, synthetic draws only)
Other units' modules are test doubles from tests/fixtures/wf_gate/u2/doubles/ (harness.py says
when the real one is used). Sandboxes live under <repo>/data/wf_gate_u2_selftest/ (never /tmp).
Each assertion carries a tag [G..] naming the gate it proves.
"""
import json
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "fixtures" / "wf_gate" / "u2"))
import harness  # noqa: E402

G, S = harness.load_gate()
REPO = harness.REPO


@pytest.fixture
def sb(request, monkeypatch):
    s = harness.Sandbox(request.node.name)
    harness.stand_in_committed(monkeypatch, s.cfg_path)        # [s104a owner F5]
    yield s
    if not os.environ.get("WF_GATE_U2_KEEP"):
        s.cleanup()


def ctx(sb):
    cfg = G.load_gate_config(sb.cfg_path)
    io = G._io()
    return cfg, io, io.gate_paths(cfg, REPO)


def jtypes(io, paths):
    return [r["type"] for r in io.journal_read(paths)]


def refused(fn, code):
    with pytest.raises(G.GateError) as e:
        fn()
    assert e.value.code == code or str(e.value).find(code) >= 0, str(e.value)
    return e.value


# ------------------------------------------------------------------------- config --------
def test_config_loader_refuses_unknown_key_and_value(sb):
    cfg, io, paths = ctx(sb)
    assert cfg["verdict_release"] == "continue_only"           # registered default [§4.1]
    sb.write_cfg(surprise=1)
    refused(lambda: G.load_gate_config(sb.cfg_path), "CONFIG_UNKNOWN_KEY")
    del sb.cfg_raw["surprise"]
    for key, val in [("pass_test", "normal"), ("verdict_release", "subtypes"),
                     ("horizon_source", "winner"), ("entitlement_due_rule", "primary"),
                     ("step2_search_space_mismatch", "ignore"), ("node_alpha", 0.05),
                     ("supermartingale_lambda", {"rule": "fixed", "value": 1.5}),
                     ("stop_file", "/tmp/gate_STOP"), ("fleet_route", "on")]:
        old = sb.cfg_raw[key]
        sb.write_cfg(**{key: val})
        refused(lambda: G.load_gate_config(sb.cfg_path), "CONFIG_BAD_VALUE")
        sb.write_cfg(**{key: old})
    G.load_gate_config(sb.cfg_path)


def test_committed_config_loads_and_defaults_are_off():
    cfg = G.load_gate_config(REPO / "configs" / "walk_forward_gate.json")
    assert cfg["apply"] == "off" and cfg["c13_requests"] == "off" and cfg["fleet_route"] == "off"
    # [s302a] owner 2026-12-11 20:52 and 23:14: cadence 300 (case R's block length: below)
    assert cfg["retrain_cadence_draws"] == 300 and cfg["promotion_requires_calibration"] is True
    assert cfg["slices"]["B"]["state"] == "sealed"
    # [s99f DRIVER-2] the committed wf.base_args carry the try geometry only (plan v3 :126,
    # --block-length 600; COMMON2: the DRIVER lane settles it). No dataset is named, so a try still
    # refuses WF_ARGS_INCOMPLETE until the owner names one (fail closed, as with []).
    assert cfg["wf"]["base_args"] == ["--block-length", "600"]
    # [s306a] owner 2026-12-12 01:11: "Case S stays at block length 600; case R uses 300."
    assert cfg["wf"]["retrain_block_length"] == 300
    assert G._wf_arg(cfg, "--dataset") is None and G._wf_arg(cfg, "--dataset-sha256") is None


# ---------------------------------------------------------------- G20 validation ---------
def test_G20_every_refusal_before_any_journal_line(sb):
    cfg, io, paths = ctx(sb)
    cases = [
        ("a_bad_type", sb.challenger({"step2_apply": "maybe"}), "BAD_TYPE"),
        ("allowlist", sb.challenger({"step3_trials": 5}), "ALLOWLIST_REFUSED"),
        ("d_no_op", sb.challenger({"step2_apply": "off"}), "NO_OP"),
        ("c_space", "SEARCH_SPACE_MISMATCH", "STEP2_SEARCH_SPACE_MISMATCH"),
        ("no_prov", "NO_PROVENANCE", "STEP2_NO_PROVENANCE"),
    ]
    for name, ch, code in cases:
        rr = harness.real_refusal(ch if isinstance(ch, str) else None)
        if isinstance(ch, str):
            ch = sb.challenger({"step2_apply": "on", "step2_config": sb.step2_files(refuse=ch)})
        with rr:
            e = refused(lambda: G.declare_try(paths, cfg, ch), "TRY_REFUSED"
                        if code != "ALLOWLIST_REFUSED" else code)
        assert code in str(e), f"[G20 {name}] {e}"
        assert jtypes(io, paths) == [], f"[G20 {name}] a journal line was written before refusal"
    # (b) the NPZ is checked: the live survivor generation is passed as expect_npz
    sb.cfg_raw["consumer"] = dict(sb.cfg_raw["consumer"], survivor_npz=None)
    sb.write_cfg()
    cfg, io, paths = ctx(sb)
    ch = sb.challenger({"step2_apply": "on", "step2_config": sb.step2_files()})
    e = refused(lambda: G.declare_try(paths, cfg, ch), "TRY_REFUSED")
    assert "EXPECT_NPZ_UNSET" in str(e), "[G20 b] Step 2 config accepted with no expect_npz"
    # (e) consumer not named
    sb.cfg_raw["consumer"] = dict(sb.cfg_raw["consumer"], survivor_npz=str(sb.npz), step5_manifest=None)
    sb.write_cfg()
    cfg, io, paths = ctx(sb)
    e = refused(lambda: G.declare_try(paths, cfg, sb.challenger()), "TRY_REFUSED")
    assert "CONSUMER_UNNAMED" in str(e), "[G20 e]"
    assert jtypes(io, paths) == [], "[G20] no line"
    assert G.status(paths, cfg)["slices"]["A"]["tries_used"] == 0, "[G20] try charged"


def test_G20_b_blob_store_and_expect_npz_passed(sb):
    cfg, io, paths = ctx(sb)
    prov = sys.modules["utils.step2_provenance"]
    files = sb.step2_files()
    decl = G.declare_try(paths, cfg, sb.challenger({"step2_apply": "on", "step2_config": files}))
    if getattr(prov, "DOUBLE", False):
        assert prov.CALLS[-1][2] == str(sb.npz), "[G20 b] expect_npz not the live survivor NPZ"
    blob = decl["effective_changes"]["step2_config"]["config_sha256"]
    pin = decl["effective_changes"]["step2_config"]["pin_sha256"]
    assert harness.sha_file(Path(paths.blobs) / blob) == blob, "[B.9 item 6] blob not content-addressed"
    assert decl["step2"]["blobs"]["config"] == blob and decl["step2"]["blobs"]["pin"] == pin
    # [s99f] U2's declaration carries every field U3's apply_pass reads (no DECLARATION_FIELD_MISSING)
    ap = sys.modules["agents.walk_forward_gate_apply"]
    if not getattr(ap, "DOUBLE", False):
        for path in ap.DECL.values():
            ap._dig(decl, path)
        ap.validate_settings(ap._dig(decl, ap.DECL["challenger_settings"]), cfg["allowlist"])
    assert decl["geometry"]["block_lengths"] == [600, 600], decl["geometry"]
    assert jtypes(io, paths) == ["TRY_DECLARED"]


# ------------------------------------------------------------ G14 b, G27 c, G31 ----------
def test_G14b_test_on_sealed_B_refused_without_line(sb):
    cfg, io, paths = ctx(sb)
    refused(lambda: G.declare_try(paths, cfg, sb.challenger(slice="B")), "SLICE_SEALED")
    assert jtypes(io, paths) == [], "[G14 b] line written for B"
    p = harness.cli(sb, "--test", _write(sb, "chB.json", sb.challenger(slice="B")))
    assert p.returncode == 2, f"[G14 b] CLI exit {p.returncode}: {p.stderr}"


def test_G27c_retrain_policy_try_refuses_with_cadence_null(sb):
    sb.write_cfg(retrain_cadence_draws=None)     # [s302a] shipped 300 since owner 12-11 23:14
    cfg, io, paths = ctx(sb)
    ch = {"schema": "tfm.gate.challenger.v1", "case": "R", "slice": "A", "changes": {}}
    refused(lambda: G.declare_try(paths, cfg, ch), "CADENCE_UNSET")
    assert jtypes(io, paths) == [], "[G27 c]"
    # [s284a] the cadence must equal the tested --block-length (600 in the sandbox), else
    # CADENCE_MISMATCH before any line (PLAN_s193c §6 item 2)
    sb.write_cfg(retrain_cadence_draws=10)
    cfg, io, paths = ctx(sb)
    refused(lambda: G.declare_try(paths, cfg, ch), "CADENCE_MISMATCH")
    assert jtypes(io, paths) == [], "[s284a] cadence 10 with --block-length 600"
    sb.write_cfg(retrain_cadence_draws=600)
    cfg, io, paths = ctx(sb)
    d = G.declare_try(paths, cfg, ch)
    assert jtypes(io, paths) == ["TRY_DECLARED"]
    assert d["retrain"]["cadence_draws"] == 600 and d["retrain"]["block_length"] == 600


def test_G31_forbidden_child_refused_before_line(sb):
    cfg, io, paths = ctx(sb)
    for tok in ("--run-pipeline", "ssh", "launch_fleet_manual.sh", "scp"):
        sb.set_mode("null", tok)
        cfg, io, paths = ctx(sb)
        refused(lambda: G.declare_try(paths, cfg, sb.challenger()), "CHILD_ARGV_REFUSED")
        assert jtypes(io, paths) == [], f"[G31] {tok}"
    refused(lambda: G._audit_argv(cfg, ["/usr/bin/python3", "agents/watcher_agent.py",
                                        "--run-pipeline"]), "CHILD_ARGV_REFUSED")


# ------------------------------------------------------------------ full try (CLI) -------
def _write(sb, name, obj):
    p = sb.root / name
    p.write_text(json.dumps(obj))
    return str(p)


def test_full_try_through_cli_pass_closes_slice_and_seals_detail(sb):
    sb.set_mode("lift")
    p = harness.cli(sb, "--test", _write(sb, "ch.json", sb.challenger()))
    assert p.returncode == 0, p.stderr
    out = json.loads(p.stdout)
    assert out["published"] == "PASS"
    # G19c (c): CLI stdout carries the published verdict only; child stdout stays sealed
    for word in ("p_chance", "p_paired", "headline", "hits", "fake wf stdout", "above_chance"):
        assert word not in p.stdout, f"[G19c c] {word!r} on CLI stdout"
    cfg, io, paths = ctx(sb)
    td = Path(paths.tries) / "A" / "1"
    assert "fake wf stdout" in (td / "wf.log").read_text(), "[G19c d] wf stdout not in sealed log"
    logs = list((td / "grade").glob("*/origin_*/grader.log"))
    assert len(logs) == 4, "[G19c c] grader logs not inside the sealed try folder"
    assert oct(os.stat(td).st_mode & 0o777) == "0o700", "[G19c a] try folder readable by others"
    # G09: declaration and TRY_DECLARED on disk before wf started; G12 a: OPEN exposure first
    ev = json.loads((Path(cfg["wf"]["out_root"]) / "A" / "try_1" / "EVIDENCE.json").read_bytes())
    assert ev["try_declared_before_wf"], "[G09] wf started before the try line"
    assert ev["exposure_open_before_wf"], "[G12 a] exposure written after wf started"
    # G10: two origins, different config IDs, graded per partition, one GATE_RESULT, recompute
    gr = json.loads((td / "gate_result.json").read_bytes())
    assert gr["verdict"] == "PASS" and len(gr["origins"]) == 2
    cids = {o["arms"]["challenger"]["config_id"] for o in gr["origins"]}
    assert len(cids) == 2, "[G10] origins not graded per partition"
    st = gr["statistics"]
    assert abs(st["recompute"]["p_chance"] - st["p_chance"]) <= 1e-12
    assert abs(st["recompute"]["p_paired"] - st["p_paired"]) <= 1e-12, "[G19] recompute"
    txt = (td / "gate_result.json").read_text()
    assert "above_chance" not in txt and "headline" not in txt, "[G10 d] copied grader verdict"
    # G31: every child audited and recorded
    assert len(gr["children"]) == 5 and all(c["argv_sha256"] for c in gr["children"])
    assert not any(t in c["argv"] for c in gr["children"] for t in cfg["forbidden_child_tokens"])
    # grader in counted mode, block without "mode", per-draw detail off (brief §2.5)
    for gb in (td / "grade").glob("*/origin_*/grade_block.json"):
        assert "mode" not in json.loads(gb.read_bytes()), "[R22] development block"
    for c in gr["children"][1:]:
        a = c["argv"]
        assert a[a.index("--mode") + 1] == "counted" and a[a.index("--per-draw-detail") + 1] == "off"
    # G12 c: the R13 list the grader got equals the outside ledger only
    led = [json.loads(l)["span"] for l in Path(paths.inspected).read_bytes().splitlines()]
    arms = json.loads(next((td / "grade").glob("challenger/origin_0/arms.json")).read_bytes())
    assert arms["arms"][0]["previously_inspected_blocks"] == [[0, 200]] == led[:1], "[G12 c]"
    # Finding 3 / G15 b: the PASS and the closure are one line
    recs = io.journal_read(paths)
    end = [r for r in recs if r["type"] == "TRY_ENDED"][0]
    assert end["verdict"] == "PASS" and end["slice_state"] == "CLOSED", "[G15 b] closure separate"
    # G12 d: closed slice's exposures moved to the outside ledger
    srcs = [json.loads(l)["source"] for l in Path(paths.inspected).read_bytes().splitlines()]
    assert "gate_slice_closed:A" in srcs, "[G12 d] exposures not moved at closure"
    # G15 b-e: no later A try, whatever U3 wrote, also after a restart (fresh load)
    for extra in ("PASS_STALE", "FAILED", None):
        if extra:
            with io.journal_lock(paths, timeout_s=5):
                io.journal_append(paths, {"type": extra, "reason": "fixture", "stage": "x"})
        cfg2, io2, paths2 = ctx(sb)
        refused(lambda: G.declare_try(paths2, cfg2, sb.challenger()), "SLICE_CLOSED")
    p2 = harness.cli(sb, "--test", _write(sb, "ch2.json", sb.challenger()))
    assert p2.returncode == 2 and "SLICE_CLOSED" in p2.stderr, "[G15 e] restart reopened A"
    # promotion refused without a calibration record (§4.1 promotion_requires_calibration)
    assert out["after"]["refused"] == "CALIBRATION_MISSING", "[G21 c / §4.1] promoted uncalibrated"
    # --status prints only the published view
    s = harness.cli(sb, "--status")
    assert s.returncode == 0 and "p_chance" not in s.stdout and '"PASS"' in s.stdout


def test_G10b_no_reader_route_into_gate_state():
    readers = (list(REPO.glob("chapter_13_*.py")) + [REPO / "prediction_generator.py",
               REPO / "pool_contract.py", REPO / "scripts" / "stage_release.py",
               REPO / "scripts" / "diagnostics" / "e2e_grader.py"] +
               list(REPO.glob("*kpi*.py")) + list(REPO.glob("agents/*kpi*.py")))
    hits = []
    for p in readers:
        if p.is_file():
            t = p.read_text(errors="replace")
            for needle in ("gate_state", "wf_gate", "gate_result.json", "tfm.gate_result",
                           "walk_forward_gate"):
                if needle in t:
                    hits.append(f"{p.name}:{needle}")
    assert readers and not hits, f"[G10b] reader route into gate output: {hits}"


# ------------------------------------------------------------------ error / crash --------
def test_error_spends_try_and_is_published_continue(sb):
    sb.set_mode("null", "--fail")
    cfg, io, paths = ctx(sb)
    res = G.test_once(paths, cfg, sb.challenger())
    assert res["published"] == "CONTINUE", "[Q1] ERROR subtype published under continue_only"
    end = [r for r in io.journal_read(paths) if r["type"] == "TRY_ENDED"][0]
    # [s99f D-RELEASE] brief §2.1 shape (default): the journal verdict is four-valued, the
    # released value is `published`
    assert end["verdict"] == "ERROR" and end["published"] == "CONTINUE", end
    ex = [json.loads(l) for l in Path(paths.exposures).read_bytes().splitlines()]
    assert [e["state"] for e in ex] == ["OPEN", "CLOSED"], "[G12 a]"
    p = harness.cli(sb, "--test", _write(sb, "c.json", sb.challenger()))
    assert p.returncode == 3, f"[§2.4] exit {p.returncode} for ERROR (brief shape): {p.stderr}"
    # U2's build shape stays reachable as a config value: the journal verdict is masked and exit
    # 3 needs a published ERROR (verdict_release full)
    sb.write_cfg(journal_verdict_shape="continue_only_masked")
    p = harness.cli(sb, "--test", _write(sb, "c.json", sb.challenger()))
    assert p.returncode == 0, f"[D2 masked] exit {p.returncode} under continue_only: {p.stderr}"
    assert [r for r in io.journal_read(paths) if r["type"] == "TRY_ENDED"][-1]["verdict"] == "CONTINUE"
    sb.write_cfg(verdict_release="full")
    p = harness.cli(sb, "--test", _write(sb, "c.json", sb.challenger()))
    assert p.returncode == 3, f"[§2.4] exit {p.returncode} for ERROR under full: {p.stderr}"


def test_G09_declaration_edited_while_wf_runs_is_error(sb):
    sb.set_mode("lift", "--edit-declaration")
    sb.write_cfg(verdict_release="full")
    cfg, io, paths = ctx(sb)
    res = G.test_once(paths, cfg, sb.challenger())
    gr = json.loads((Path(paths.tries) / "A" / "1" / "gate_result.json").read_bytes())
    assert res["published"] == "ERROR" and "G09" in gr["error"], f"[G09] {gr.get('error')}"


def test_G10b_origin_dropped_is_error(sb):
    sb.set_mode("lift", "--drop-origin", "1")
    sb.write_cfg(verdict_release="full")
    cfg, io, paths = ctx(sb)
    G.test_once(paths, cfg, sb.challenger())
    gr = json.loads((Path(paths.tries) / "A" / "1" / "gate_result.json").read_bytes())
    assert gr["verdict"] == "ERROR" and "WF_RESULT_INCOMPLETE" in gr["error"], "[G10 b]"
    sb.set_mode("lift", "--drop-field", "gate_declaration_sha256")
    cfg, io, paths = ctx(sb)
    G.test_once(paths, cfg, sb.challenger())
    gr = json.loads((Path(paths.tries) / "A" / "2" / "gate_result.json").read_bytes())
    assert "WF_RESULT_INCOMPLETE" in gr["error"], "[§2.2] missing field accepted"


def test_G15a_crash_keeps_its_line_and_index(sb):
    cfg, io, paths = ctx(sb)
    G.declare_try(paths, cfg, sb.challenger())        # crash: run_try never happens
    cfg, io, paths = ctx(sb)                          # restart
    with io.instance_lock(paths, role="test"):
        ended = G.reconcile_open_tries(paths, cfg)
    assert len(ended) == 1 and ended[0]["try_index"] == 1, "[G15 a] crash not ended"
    d2 = G.declare_try(paths, cfg, sb.challenger())
    assert d2["try_index"] == 2, "[G15 a] crashed try not counted"
    assert G.status(paths, cfg)["slices"]["A"]["tries_used"] == 2


def test_G15_budget_spent_refuses(sb):
    sb.set_mode("null", "--fail")
    sb.write_cfg(try_budget=2, node_alpha=0.025)
    cfg, io, paths = ctx(sb)
    for _ in range(2):
        G.test_once(paths, cfg, sb.challenger())
    n = len(io.journal_read(paths))
    refused(lambda: G.declare_try(paths, cfg, sb.challenger()), "SLICE_SPENT")
    assert len(io.journal_read(paths)) == n, "[G15] budget refusal wrote a line"


def test_stop_and_locks_cli(sb):
    cfg, io, paths = ctx(sb)
    with io.instance_lock(paths, role="serve"):
        p = harness.cli(sb, "--test", _write(sb, "c.json", sb.challenger()))
        assert p.returncode == 5, f"[§2.4] lock busy exit {p.returncode}"
        p = harness.cli(sb, "--stop", "--reason", "fixture", "--who", "test")
        assert p.returncode == 0, "[Q6] --stop waited on the instance lock"
        with io.journal_lock(paths, timeout_s=1):
            p = harness.cli(sb, "--stop", "--reason", "again", "--who", "test")
            assert p.returncode == 0, "[Q6] --stop waited on the journal lock"
    p = harness.cli(sb, "--test", _write(sb, "c.json", sb.challenger()))
    assert p.returncode == 4, f"[§2.4] STOP exit {p.returncode}"
    assert jtypes(io, paths) == [], "[q6] a try line under STOP"
    refused(lambda: G.declare_try(paths, cfg, sb.challenger()), "STOP_PRESENT")
    assert harness.cli(sb, "--status").returncode == 0


def test_G19c_e_owner_read_recorded_first_and_closes_slice(sb):
    sb.set_mode("null", "--fail")
    cfg, io, paths = ctx(sb)
    G.test_once(paths, cfg, sb.challenger())
    p = harness.cli(sb, "--read-sealed", "--slice", "A", "--reason", "owner look")
    assert p.returncode == 0
    recs = io.journal_read(paths)
    assert recs[-1]["type"] == "SLICE_EXPOSURE_READ", "[G19c e] read not recorded"
    assert "error" in p.stdout                       # the sealed detail is shown after the record
    refused(lambda: G.declare_try(paths, cfg, sb.challenger()), "SLICE_CLOSED")


@pytest.mark.parametrize("shape", ["brief", "continue_only_masked"])
def test_G19c_b_status_identical_for_every_non_pass(sb, shape, monkeypatch):
    """A chooser cannot branch on subtype: ERROR and FAIL publish the same view (published value,
    --status, journal line keys). [s99f D-RELEASE] Under the brief's shape (default) the journal
    verdict itself is four-valued (brief §2.1); under continue_only_masked it is masked too."""
    outs = []
    for mode in (["null", "--fail"], ["null"]):
        sb2 = harness.Sandbox(f"g19cb_{shape}_{mode[-1].strip('-')}")
        harness.stand_in_committed(monkeypatch, sb2.cfg_path)     # [s104a owner F5]
        sb2.set_mode(*mode)
        sb2.write_cfg(journal_verdict_shape=shape)
        cfg, io, paths = ctx(sb2)
        r = G.test_once(paths, cfg, sb2.challenger())
        st = G.status(paths, cfg)["slices"]["A"]["tries"][0]
        outs.append((r["published"], st["published"],
                     [k for k in io.journal_read(paths)[-1] if k not in ("time_utc", "prev_sha256",
                                                                          "gate_result_sha256")],
                     io.journal_read(paths)[-1]["verdict"]))
        verdict = json.loads((Path(paths.tries) / "A" / "1" / "gate_result.json").read_bytes())["verdict"]
        outs[-1] += (verdict,)
        sb2.cleanup()
    assert outs[0][4] == "ERROR" and outs[1][4] in ("FAIL", "INSUFFICIENT")
    assert outs[0][:3] == outs[1][:3], f"[G19c b] published views differ: {outs}"
    if shape == "continue_only_masked":
        assert outs[0][3] == outs[1][3] == "CONTINUE", f"[D2 masked] {outs}"
    else:
        assert [o[3] for o in outs] == [o[4] for o in outs], f"[brief §2.1] {outs}"


# --------------------------------------------------------------------- aggregation -------
def _grade_out(sb, role, origin, rows, *, above=False, cid=None):
    out = sb.root / "g" / role / f"o{origin}" / "out"
    out.mkdir(parents=True)
    pd = out / "per_draw.jsonl"
    pd.write_text("".join(json.dumps(r) + "\n" for r in rows))
    sm = {"schema": "tfm.e2e.grade_summary.v1", "mode": "COUNTED", "controls_ok": True,
          "above_chance": (["X: ABOVE CHANCE"] if above else []),
          "results": [{"headline": "ABOVE CHANCE" if above else "NULL", "above_chance": above}],
          "outputs": {"per_draw.jsonl": {"sha256": harness.sha_file(pd), "lines": len(rows)}}}
    (out / "summary.json").write_text(json.dumps(sm))
    return {"out_dir": str(out), "summary_sha256": harness.sha_file(out / "summary.json"),
            "per_draw_sha256": harness.sha_file(pd), "config_id": cid or f"cfg_{role}_o{origin}",
            "pools_sha256": "p" * 64}


def _agg_fixture(sb, hits_c, hits_i, *, k_c=100, k_i=100, drop=None, status_c="graded", above=False):
    decl = {"primary_k": 100, "pass_test": "per_draw_exact", "node_alpha": 0.005, "n_min": 1000,
            "draw_space": 1000, "supermartingale_lambda": {"rule": "fixed", "value": 0.5},
            "abstention": {"allow_abstention": False}}
    origins, gidx = [], {}
    n = len(hits_c)
    half = n // 2
    for j, (s, e) in enumerate([(0, half), (half, n)]):
        o = {"origin": j, "b_i": 1000 + s, "b_next": 1000 + e, "arms": []}
        for role, hits, k in (("challenger", hits_c, k_c), ("incumbent", hits_i, k_i)):
            cid = f"cfg_{role}_o{j}"
            rows = [{"arm_id": role, "config_id": cid, "combined_index": 1000 + t, "k": k,
                     "hit": hits[t], "status": status_c if role == "challenger" and t == s else "graded"}
                    for t in range(s, e) if not (drop and drop == (role, t))]
            gidx[(role, j)] = _grade_out(sb, role, j, rows, above=above)
            o["arms"].append({"arm_id": role, "role": role, "config_id": cid,
                              "pools_sha256": "p" * 64})
        origins.append(o)
    cfg = G.load_gate_config(sb.cfg_path)
    return cfg, decl, origins, gidx


def test_G08e_aggregation_refuses_each_case(sb):
    import random
    rng = random.Random(3)
    hc = [int(rng.random() < 0.1) for _ in range(1200)]
    hi = [int(rng.random() < 0.1) for _ in range(1200)]
    for name, kw, frag in [("a_unequal_k", {"k_c": 100, "k_i": 99}, "unequal distinct k"),
                           ("b_same_k_below_primary", {"k_c": 99, "k_i": 99}, "!= primary_k"),
                           ("c_target_missing", {"drop": ("incumbent", 5)}, "missing from one arm"),
                           ("d_undeclared_abstention", {"status_c": "abstained"}, "undeclared abstention")]:
        sbx = harness.Sandbox(f"g08_{name}")
        cfg, decl, origins, gidx = _agg_fixture(sbx, hc, hi, **kw)
        with pytest.raises(G.GateError) as e:
            G.aggregate(cfg, decl, origins, gidx)
        assert e.value.code == "AGGREGATE_REFUSED" and frag in str(e.value), f"[G08 e {name}] {e.value}"
        sbx.cleanup()
    cfg, decl, origins, gidx = _agg_fixture(sb, hc, hi)
    assert G.aggregate(cfg, decl, origins, gidx)["n_common"] == 1200


def test_G10_mutants_binding_row_removed_and_above_chance_ignored(sb):
    import random
    rng = random.Random(4)
    hc = [int(rng.random() < 0.1) for _ in range(1200)]
    hi = [int(rng.random() < 0.1) for _ in range(1200)]
    # (d) the summary says ABOVE CHANCE everywhere; the rows are null -> the gate follows rows
    cfg, decl, origins, gidx = _agg_fixture(sb, hc, hi, above=True)
    v = G.aggregate(cfg, decl, origins, gidx)
    assert v["verdict"] != "PASS", "[G10 d] verdict taken from above_chance"
    # (a) one origin's binding forged
    gidx2 = dict(gidx)
    gidx2[("challenger", 1)] = dict(gidx[("challenger", 1)], config_id="cfg_forged")
    with pytest.raises(G.GateError) as e:
        G.aggregate(cfg, decl, origins, gidx2)
    assert "binding forged" in str(e.value), "[G10 a]"
    # (c) one row removed after grading
    pd = Path(gidx[("incumbent", 0)]["out_dir"]) / "per_draw.jsonl"
    lines = pd.read_text().splitlines(True)
    pd.write_text("".join(lines[1:]))
    with pytest.raises(G.GateError) as e:
        G.aggregate(cfg, decl, origins, gidx)
    assert "changed after grading" in str(e.value), "[G10 c]"


# ------------------------------------------------------------------------- intake --------
def _cycle(sb, name, *, created=None, workspace=None, lineage="lineage_test",
           labels=("COUNTED_TEST",), trigger="n_draws", rid=None):
    d = sb.ws / "loop_runs" / name
    d.mkdir(parents=True)
    (d / "context.json").write_text(json.dumps({"workspace": workspace or str(sb.ws),
                                                "dataset": {"lineage_id": lineage}}))
    (d / "cycle.json").write_text(json.dumps({"labels": list(labels)}))
    created = created or datetime.now(timezone.utc)
    (d / "c13_request_audit_only.json").write_text(json.dumps({
        "schema": "tfm.c13.audit_only_request.v1", "request_id": rid or f"ch13_{name}",
        "created_at": created.isoformat(), "status": "audit_only",
        "evaluation": {"trigger_type": trigger}}))
    return d


def _intake_on(sb, **over):
    sb.write_cfg(c13_requests="on", intake_counted_labels=["COUNTED_TEST"], **over)
    cfg, io, paths = ctx(sb)
    G.set_intake_state(paths, cfg, "LIVE_INTAKE")
    return cfg, io, paths


def _classes(new):
    return {r["request_id"]: r["class"] for r in new}


def _declare_try1(io, paths):
    with io.journal_lock(paths, timeout_s=5):
        io.journal_append(paths, {"type": "TRY_DECLARED", "slice": "A", "try_index": 1,
                                  "declaration_sha256": "d" * 64, "reuse_node_id": "x",
                                  "node_alpha": 0.005, "request_id": None})


def test_G35_intake_classification(sb):
    cfg, io, paths = ctx(sb)
    old = datetime.now(timezone.utc) - timedelta(hours=1)
    time.sleep(0.01)
    cfg, io, paths = _intake_on(sb)
    _cycle(sb, "c_try1", rid="no_try1")                               # try 1 not declared yet
    c = _classes(G.intake_poll(paths, cfg, sb.ws / "loop_runs"))
    assert c == {"no_try1": "PRE_INTAKE"}, "[G35 try-1 slot]"
    _declare_try1(io, paths)                                          # every case below has try 1
    _cycle(sb, "c_pre", created=old, rid="pre")                       # before intake_epoch
    # STOP-epoch late discovery: STOP set, request made, STOP cleared, THEN read (b)
    io.write_stop(paths, reason="fixture", who="t")
    time.sleep(0.01)
    _cycle(sb, "c_stop", rid="stopped")
    time.sleep(0.01)
    io.clear_stop(paths, reason="fixture")
    _cycle(sb, "c_foreign", workspace="/elsewhere", rid="foreign")
    _cycle(sb, "c_lineage", lineage="other", rid="lineage")           # (d)
    _cycle(sb, "c_uncounted", labels=("DEVELOPMENT_DATA",), rid="uncounted")   # (e)
    _cycle(sb, "c_ok", rid="ok")                                      # control: admitted
    new = G.intake_poll(paths, cfg, sb.ws / "loop_runs")
    c = _classes(new)
    assert c["pre"] == "PRE_INTAKE", "[G35 a]"
    assert c["stopped"] == "STOPPED", "[G35 b] STOP-epoch late discovery"
    assert c["foreign"] == "FOREIGN_WORKSPACE", "[G35]"
    assert c["lineage"] == "REPLAY", "[G35 d]"
    assert c["uncounted"] == "REPLAY", "[G35 e]"
    assert c["ok"] == "ADMITTED", "[G35 control] a valid request was not admitted"
    assert len(c) == 6
    # (f) restart: nothing re-classified, nothing spends a try
    cfg, io, paths = ctx(sb)
    assert G.intake_poll(paths, cfg, sb.ws / "loop_runs") == [], "[G35 f / G26] re-read after restart"
    assert len([r for r in io.journal_read(paths) if r["type"] == "TRY_DECLARED"]) == 1, \
        "[G35] intake spent a try"
    # (c) same workspace, stale epoch: intake off then on again; a request from between
    G.set_intake_state(paths, cfg, "SETUP")
    between = datetime.now(timezone.utc)
    time.sleep(0.01)
    G.set_intake_state(paths, cfg, "LIVE_INTAKE")
    _cycle(sb, "c_stale", created=between, rid="stale")
    assert _classes(G.intake_poll(paths, cfg, sb.ws / "loop_runs"))["stale"] == "PRE_INTAKE", "[G35 c]"


def test_G26_G30_binding_duplicates_rate_limit_entitlement(sb):
    cfg, io, paths = _intake_on(sb, retrain_cadence_draws=10)
    with io.journal_lock(paths, timeout_s=5):                          # try 1 declared (owner)
        io.journal_append(paths, {"type": "TRY_DECLARED", "slice": "A", "try_index": 1,
                                  "declaration_sha256": "d" * 64, "reuse_node_id": "x",
                                  "node_alpha": 0.005, "request_id": None})
        io.journal_append(paths, {"type": "TRY_ENDED", "slice": "A", "try_index": 1,
                                  "verdict": "CONTINUE", "gate_result_sha256": None,
                                  "published": "CONTINUE", "slice_state": "OPEN"})
    _cycle(sb, "c1", rid="r1")
    _cycle(sb, "c2", rid="r2")
    _cycle(sb, "c3", trigger="regime_shift", rid="r3")
    c = _classes(G.intake_poll(paths, cfg, sb.ws / "loop_runs"))
    assert c == {"r1": "ADMITTED", "r2": "DUPLICATE", "r3": "REGIME_ROUTE_OFF"}, f"[G26] {c}"
    # same request bytes again -> no new line (bound by sha256)
    assert G.intake_poll(paths, cfg, sb.ws / "loop_runs") == [], "[G26] same request twice"
    # r1 consumed by its try -> a new request inside the interval is RATE_LIMITED (G30)
    with io.journal_lock(paths, timeout_s=5):
        io.journal_append(paths, {"type": "TRY_DECLARED", "slice": "A", "try_index": 2,
                                  "declaration_sha256": "e" * 64, "reuse_node_id": "x",
                                  "node_alpha": 0.005, "request_id": "r1"})
    _cycle(sb, "c4", rid="r4")
    c = _classes(G.intake_poll(paths, cfg, sb.ws / "loop_runs"))
    assert c["r4"] == "DUPLICATE", "[G26] request admitted while a try runs"
    with io.journal_lock(paths, timeout_s=5):
        io.journal_append(paths, {"type": "TRY_ENDED", "slice": "A", "try_index": 2,
                                  "verdict": "CONTINUE", "gate_result_sha256": None,
                                  "published": "CONTINUE", "slice_state": "OPEN"})
    _cycle(sb, "c5", rid="r5")
    assert _classes(G.intake_poll(paths, cfg, sb.ws / "loop_runs"))["r5"] == "RATE_LIMITED", "[G30]"
    # entitlement: off -> NOT_ENTITLED; standing -> ADMITTED without a try
    apply = sys.modules["agents.walk_forward_gate_apply"]
    apply.record_entitlement(paths, cfg, cadence_draws=10, trigger_policy="counter",
                             due_rule="counter", checkpoint_lineage="lineage_test", state="off")
    _cycle(sb, "c6", rid="r6")
    assert _classes(G.intake_poll(paths, cfg, sb.ws / "loop_runs"))["r6"] == "NOT_ENTITLED"
    apply.record_entitlement(paths, cfg, cadence_draws=10, trigger_policy="counter",
                             due_rule="counter", checkpoint_lineage="lineage_test", state="standing")
    _cycle(sb, "c7", rid="r7")
    assert _classes(G.intake_poll(paths, cfg, sb.ws / "loop_runs"))["r7"] == "ADMITTED"


def test_G15f_serve_never_opens_B_and_stop_blocks_dequeue(sb):
    cfg, io, paths = _intake_on(sb, retrain_cadence_draws=10)
    with io.journal_lock(paths, timeout_s=5):                          # A closed by a PASS
        io.journal_append(paths, {"type": "TRY_DECLARED", "slice": "A", "try_index": 1,
                                  "declaration_sha256": "d" * 64, "reuse_node_id": "x",
                                  "node_alpha": 0.005, "request_id": None})
        io.journal_append(paths, {"type": "TRY_ENDED", "slice": "A", "try_index": 1,
                                  "verdict": "PASS", "gate_result_sha256": None,
                                  "published": "PASS", "slice_state": "CLOSED"})
    _cycle(sb, "c1", rid="r1")
    assert G.serve(paths, cfg, poll_seconds=0, max_cycles=1) == 0
    st = G.status(paths, cfg)
    assert st["slices"]["B"]["tries_used"] == 0 and st["slices"]["B"]["state"] == "SEALED", "[G15 f]"
    assert st["slices"]["A"]["tries_used"] == 1


def test_serve_holds_instance_lock_and_reconciles(sb):
    cfg, io, paths = ctx(sb)
    apply = sys.modules["agents.walk_forward_gate_apply"]
    n0 = sum(1 for c in getattr(apply, "CALLS", []) if c[0] == "reconcile")
    with io.instance_lock(paths, role="test"):
        # [s99f D-LOCK] the same process re-entering: U3's more specific LOCK_REENTRY governs
        refused(lambda: G.serve(paths, cfg, poll_seconds=0, max_cycles=1), "LOCK_REENTRY")
    G.serve(paths, cfg, poll_seconds=0, max_cycles=1)
    if getattr(apply, "DOUBLE", False):
        assert sum(1 for c in apply.CALLS if c[0] == "reconcile") == n0 + 1, "[B.12] no reconcile"
    assert Path(paths.inspected).is_file(), "[B.7a] outside ledger not seeded"


def test_module_missing_refuses_named(sb, monkeypatch):
    monkeypatch.setitem(sys.modules, "utils.search_horizon", None)
    cfg, io, paths = ctx(sb)
    e = refused(lambda: G.declare_try(paths, cfg, sb.challenger()), "MODULE_MISSING")
    assert "utils.search_horizon" in str(e), "absent module did not refuse by name"


# ------------------------------------------------------- s99f: wf hooks, geometry, B-2 ----
def test_s99f_wf_hook_aliases(sb, monkeypatch):
    """[s99f D-ALIAS, attack R-6] check_reservation / search_input_horizon (U1's signatures) are
    thin aliases over U4, run under the config and gate try the gate hands its wf child."""
    # [s99f4 X1-3] a hook-named config must carry the committed reservation; in this sandbox the
    # sandbox config stands in for the committed one (real units read default_config_path()).
    monkeypatch.setattr(sys.modules["utils.gate_reservation"], "default_config_path",
                        lambda: Path(sb.cfg_path), raising=False)
    monkeypatch.setenv(G.HOOK_CONTEXT_ENV, json.dumps({"config_path": str(sb.cfg_path)}))
    h = G.search_input_horizon(str(sb.npz), harness.sha_file(sb.npz), sb.ds_sha)
    assert isinstance(h, int) and h <= 1200, h
    with pytest.raises(G.GateError):
        G.search_input_horizon(str(sb.dataset), harness.sha_file(sb.dataset), sb.ds_sha)
    before_a = [{"origin": 0, "train": [0, 500], "labels": [500, 1000], "grade": [1000, 1200]}]
    out = G.check_reservation(str(sb.dataset), sb.ds_sha, before_a, "wf_frame")
    assert len(out["checked"]) == 3
    inside_a = [{"origin": 1, "train": [0, 500], "labels": [500, 1200], "grade": [1200, 1800]}]
    with pytest.raises(Exception) as e:                     # no gate try: the active slice refuses
        G.check_reservation(str(sb.dataset), sb.ds_sha, inside_a, "wf_frame")
    assert "ACTIVE_SLICE" in str(e.value) or "GATE_TRY" in str(e.value), e.value


def test_s99f_geometry_declared_and_impossible_pass_refused(sb):
    """[s99f attack ST-2, L-5] the try's geometry is declared; a geometry with no possible PASS,
    an undeclared one, or a slice edge inside a date refuses before any journal line."""
    sb.write_cfg(pass_test="block_signflip")
    cfg, io, paths = ctx(sb)
    refused(lambda: G.declare_try(paths, cfg, sb.challenger()), "NO_POSSIBLE_PASS")   # 2 blocks
    sb.write_cfg(pass_test="per_draw_exact")
    sb.cfg_raw["wf"]["base_args"] = [a for a in sb.cfg_raw["wf"]["base_args"]
                                     if a not in ("--block-length", "600")]
    sb.write_cfg()
    cfg, io, paths = ctx(sb)
    refused(lambda: G.declare_try(paths, cfg, sb.challenger()), "GEOMETRY_REFUSED")
    sb.set_mode("null")
    sb.write_cfg(slices={"A": {"start": 1201, "end": 2401, "state": "active"},
                         "B": {"start": 2401, "end": 3000, "state": "sealed"}})
    cfg, io, paths = ctx(sb)
    e = refused(lambda: G.declare_try(paths, cfg, sb.challenger()), "GEOMETRY_REFUSED")
    assert "splits the date" in str(e)
    assert jtypes(io, paths) == [], "[ST-2/L-5] a refused geometry charged a try"


def test_s99f_slice_rename_and_budget_change_refused(sb):
    """[s99f attack B-2a/b/c] budget and name are fixed at a span's first TRY_DECLARED."""
    cfg, io, paths = ctx(sb)
    G.declare_try(paths, cfg, sb.challenger())
    sl = dict(sb.cfg_raw["slices"])
    sl["A2"] = sl.pop("A")
    sb.write_cfg(slices=sl)
    cfg2, io, paths = ctx(sb)
    refused(lambda: G.declare_try(paths, cfg2, sb.challenger(slice="A2")), "SLICE_RENAMED")
    sl["A"] = sl.pop("A2")
    sb.write_cfg(slices=sl, try_budget=20, node_alpha=0.0025)
    cfg3, io, paths = ctx(sb)
    refused(lambda: G.declare_try(paths, cfg3, sb.challenger()), "BUDGET_CHANGED")
    assert [r["try_index"] for r in io.journal_read(paths) if r["type"] == "TRY_DECLARED"] == [1]
