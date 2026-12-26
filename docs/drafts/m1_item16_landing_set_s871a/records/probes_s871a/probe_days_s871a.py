"""s871a: three kinds of day of item 16's loop with item 24 switched on (made-up stream, made-up clock).
`plug/i24_on.py` puts the committed configs/release_wait.json into the made-up repository. FIX plants the smallest
correction in memory only (three more texts in LoopRunner._release_version); no program file is changed."""
import inspect, json, shutil, textwrap
from pathlib import Path
import pytest
from test_loop_real_cycle import WL, PC, sr, stream, dump          # noqa: F401

OLD = '''if "no grade line made against" in str(w) or "grade state not settled against" in str(w):'''
NEW = '''if any(x in str(w) for x in ("no grade line made against", "grade state not settled against",
                                 "grade still waiting for", "seal needs grading first", "checked final grade exists")):'''


def fix(mp):
    src = textwrap.dedent(inspect.getsource(WL.LoopRunner._release_version))
    assert src.count(OLD) == 1
    space = {}
    exec(src.replace(OLD, NEW), WL.__dict__, space)
    mp.setattr(WL.LoopRunner, "_release_version", space["_release_version"])


def look(s, when, capsys):
    s.at(when)
    capsys.readouterr()
    args = ["--loop", "--loop-primary-k", "20", "--loop-seal-k", "20", "--loop-max-cycles", "1"]
    import argparse
    s.mp.chdir(s.ws)
    ap = argparse.ArgumentParser(); WL.add_arguments(ap)
    rc = WL.main_entry(s.watcher, ap.parse_args(args), cwd=str(s.ws))
    out = [x[:150] for x in capsys.readouterr().out.splitlines() if x.startswith("[LOOP]") and "notice {" not in x]
    last = s.world.lines()[-1] if s.world.lines() else {}
    return dict(at=when, exit=rc, cycle=s.last().get("state") if (s.cycles()[-1] / "cycle.json").exists() else "open",
                released=s.released() == s.cand["sha256"], codes=s.codes(), grade_starts=s.order.count("grade"),
                release_starts=s.order.count("release"),
                not_counted=[(x["date"], x["session"], x["state"]) for x in last.get("not_counted", [])], out=out[-2:])


def show(rows, capsys, name):
    with capsys.disabled():
        print("\n##", name)
        for r in rows:
            print("  ", json.dumps(r))


@pytest.fixture
def day(stream, monkeypatch):
    stream.go()
    stream.cand = stream.stage("2026-01-03")
    stream.order, child = [], WL.LoopRunner._run_child
    monkeypatch.setattr(WL.LoopRunner, "_run_child", lambda self, f, kind, s, *a: (
        stream.order.append(s), child(self, f, kind, s, *a))[1])
    assert stream.cand["notes"].get("release_wait") is True
    return stream


TIMES = ("2026-01-04T03:01", "2026-01-04T03:10", "2026-01-05T03:30", "2026-01-06T03:30")


def test_ordinary(day, capsys):
    r = [look(day, t, capsys) for t in TIMES[:2]]
    show(r, capsys, "an ordinary day")
    assert r[0]["released"] and r[0]["grade_starts"] == 1


@pytest.mark.parametrize("fixed", [False, True])
def test_no_grade(day, capsys, monkeypatch, fixed):
    """The first grade ends well but leaves the sealed draw without a grade line (the producer's version was not found)."""
    if fixed:
        fix(monkeypatch)
    with open(day.ws / "pool_contract.py", "a") as f:
        f.write(f"""

RUN = Path({str(day.tmp / "fault_was_there")!r})
_grades = sys.argv[0].endswith("chapter_13_orchestrator.py") and not RUN.exists()
_find, _calls = find_dataset_by_sha256, []
if _grades:
    RUN.touch()


def find_dataset_by_sha256(sha, dirs):
    _calls.append(sha)
    return None if _grades and len(_calls) > 1 else _find(sha, dirs)
""")
    r = [look(day, t, capsys) for t in TIMES]
    show(r, capsys, f"a day without a grade, {'with the correction planted' if fixed else 'as it is'}")
    show([{"grades of this version": [(k, st) for k, st, sha in day.grades() if sha == day.cand["sha256"]]}], capsys, "")


def test_grader_fails(day, capsys):
    """Chapter 13 gives an error at each start."""
    block = day.ws / "diagnostics_history"
    shutil.rmtree(block); block.write_text("in the way")
    r = [look(day, t, capsys) for t in TIMES]
    show(r, capsys, "a day with a failed grader")


def test_log_shut(day, capsys, monkeypatch):
    """The outcome-known log cannot be read from the grade on, and can be read again after the first look."""
    log, child = day.root / "predictions/outcome_known.jsonl", WL.LoopRunner._run_child

    def shut(self, folder, kind, step, *a):
        if step == "grade" and day.order.count("grade") == 0:
            log.chmod(0)
        return child(self, folder, kind, step, *a)
    monkeypatch.setattr(WL.LoopRunner, "_run_child", shut)
    r = [look(day, TIMES[0], capsys)]
    log.chmod(0o644)
    r += [look(day, t, capsys) for t in ("2026-01-04T03:10", "2026-01-04T03:20")]
    show(r, capsys, "the outcome-known log is shut during one look")


def test_attribution_stays_out(day, capsys):
    """The attribution setting is `practice` in this workspace's settings; a finished real cycle starts no report."""
    assert json.loads((day.ws / "watcher_policies.json").read_text())["loop_attribution"]["mode"] == "practice"
    capsys.readouterr()
    day.at(TIMES[0]); day.go()
    out = capsys.readouterr().out
    assert day.last()["reason"] == "sealed" and "attribution" not in out
    assert not [p for c in day.cycles() for p in c.glob("attribution*")]
