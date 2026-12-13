#!/usr/bin/env python3
"""tests/attack_s299a/test_s299a_attacks_retargeted_s300a.py -- s300a: s299a's attack file with two
changes only, so its B3 cases check the reply as it is now. (1) REPLY: the reply in this tree, not the
absolute path of s297a's worktree (that copy is not changed by a fix round). (2) REPLY_CLAIMS: the line
numbers the reply now cites for each claim; the words checked are s299a's except two: Finding 3 (the
function _r3_drop_old_result is gone; the reply now cites the EXIT trap) and Q9 (the reply's range starts
at the rule's comment, which names "this run's directory"). Every other line is s299a's. The unchanged file stays beside this one.

s299a header: narrow re-attack of the one-dataset package
(s287a + s295a + s297a) on main 5aea377. Each test is a break; red = the break is there.

No GPU, no rig, no ssh, no job. Synthetic files only. Nothing here measures hit rate.

    python3 -B -m pytest -q tests/attack_s299a/test_s299a_attacks.py --basetemp logs/s299a/bt_attack
"""
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
SCRIPT = "run_step3_full_scoring.sh"
MERGED = "survivors_with_scores.json"
EARLIER = '[{"seed": 1, "EARLIER": 1}]'
REPLY = REPO / "docs/exchange/to_beta/X-ONE-DATASET_R2_ALPHA_REPLY_history_builder_and_step3_guard.md"   # [s300a]


def _lines():
    return (REPO / SCRIPT).read_text().splitlines()


# --- B1 -------------------------------------------------------------------------------------------
def test_b1_watcher_set_id_refusal_keeps_the_earlier_aggregate(tmp_path):
    """run_step3_full_scoring.sh:73-77 refuses (exit 2) TFM_RIG_PROFILE=config with WATCHER's
    TFM_RIG_SET_ID. That exit comes before the EXIT trap (:142), so an earlier
    survivors_with_scores.json stays, against the package's rule (:127-131: "a Step 3 that ends with a
    non-zero exit code, whatever stopped it ..., leaves no survivors_with_scores.json")."""
    run = tmp_path / "run"
    run.mkdir()
    shutil.copy(REPO / SCRIPT, run / SCRIPT)
    (run / MERGED).write_text(EARLIER)
    env = dict(os.environ, TFM_RIG_PROFILE="config", TFM_RIG_SET_ID="set-under-watcher")
    p = subprocess.run(["bash", SCRIPT, "--survivors", "survivors_input.json"], cwd=run,
                       capture_output=True, text=True, timeout=60, env=env)
    assert p.returncode == 2, (p.returncode, p.stdout[-400:], p.stderr[-400:])
    assert "TFM_RIG_SET_ID" in p.stdout + p.stderr
    assert not (run / MERGED).exists(), \
        "a refused, non-dry Step 3 (exit 2) kept the earlier survivors_with_scores.json"


# --- B2 -------------------------------------------------------------------------------------------
def test_b2_written_folder_stop_keeps_what_to_do_inside_600_characters_with_the_new_names():
    """The 'no new results folder' stop (:894) names every older folder whose manifest was written,
    before its "What to do" sentence. WATCHER keeps 600 characters of a line
    (agents/watcher_agent.py:163). With s297a's longer names (+9 characters each), two such folders
    push the end of the sentence past 600; with the old names it fitted (585)."""
    from scripts_coordinator import new_run_id
    line = next(x for x in _lines() if "no new results folder was made; the results folder" in x)
    text = line.strip()[len('echo "'):-1]
    names = " ".join(f"full_scoring_results/{new_run_id('full_scoring_results')}" for _ in range(2))
    msg = text.replace("$_S3_WRITTEN", names)
    end = msg.find(". Details", msg.find("What to do")) + 1
    assert end <= 600, f"'What to do' ends at character {end} of WATCHER's 600"


# --- B3 -------------------------------------------------------------------------------------------
# The reply's file:line claims for run_step3_full_scoring.sh, each with words that line must hold.
REPLY_CLAIMS = [
    # [s300a] the lines the reply now cites (s299a's were s287a's: 975, 1024, 1028, 1005, 1045, 191, 844)
    ("Q5 ready_gone text", 1033, "the ready mark of the history copies"),     # reply :1033-1035
    ("Q6 put-back keys", 1059, "history_inputs.train.sha256 and history_inputs.holdout.sha256"),
    ("Q6 no manifest", 1063, "compare the manifest path"),
    ("Q6 silent rig", 1040, "WATCHER's preflight blocks Step 3"),
    ("Q10 record never true", 1080, "the merge has not read the train history yet"),
    ("Finding 3 EXIT trap", 118, "Beta R1 finding 3"),                        # reply :118-136 (the function is gone)
    ("Q9 folder rule start", 873, "this run's directory"),                   # reply :873-903
]


@pytest.mark.skipif(not REPLY.exists(), reason="the s297a reply draft is not on this machine")
@pytest.mark.parametrize("what,line,words", REPLY_CLAIMS, ids=[c[0] for c in REPLY_CLAIMS])
def test_b3_reply_line_reference_points_at_the_code_it_names(what, line, words):
    """The reply cites these lines of run_step3_full_scoring.sh (file sha256 2503afde...)."""
    reply = REPLY.read_text()
    assert f":{line}" in reply, f"the reply no longer cites :{line} for {what}"
    lines = _lines()
    at = lines[line - 1]
    where = [i + 1 for i, x in enumerate(lines) if words in x]
    assert words in at, f"{what}: reply says :{line}, which reads {at.strip()[:80]!r}; the words are at {where}"


@pytest.mark.skipif(not REPLY.exists(), reason="the s297a reply draft is not on this machine")
def test_b3_reply_q9_describes_the_folder_rule_the_code_has():
    """Reply Q9 still says the coordinator is not changed and that this run's folder may be one 'whose
    manifest was written since'. The code (:893-896) refuses such a folder (exit 1), and s297a changes
    the coordinator."""
    q9 = REPLY.read_text().split("**Q9 (LIVE).", 1)[1].split("**Q10", 1)[0]
    assert "The coordinator is not changed" not in q9
    assert "or whose manifest was written since" not in q9


@pytest.mark.skipif(not REPLY.exists(), reason="the s297a reply draft is not on this machine")
def test_b3_reply_finding3_does_not_say_other_stops_keep_the_aggregate():
    """Reply 'Finding 3' says main's other pre-dispatch stops are unchanged (they keep the earlier
    aggregate) and names a function that no longer exists; since s295a the EXIT trap (:127-145)
    covers them."""
    f3 = REPLY.read_text().split("**Finding 3.", 1)[1].split("## Evidence", 1)[0]
    assert "are unchanged" not in f3
    assert not re.search(r"called at `:163`", f3)
