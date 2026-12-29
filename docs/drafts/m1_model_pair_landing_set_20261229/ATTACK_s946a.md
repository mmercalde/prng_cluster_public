**BREAK 0 · GAP 2 · NIT 3. The package can go on.** I recommend GAP 1's three-line correction (`proposed_s946a.diff`). GAP 2 is for the owner to rule on. Neither one loses a model or a draw.

# ATTACK s946a: short read of the second round of the model pair (item 26, X-M1-MODEL-PAIR R2)

Base: `8313723` (first command printed `8313723`). Inputs: `sha256sum -c --quiet SHA256SUMS_lead` in `~/s946a_inputs` printed nothing and exited 0, so all files match. The package is `package_item26_pair.diff`, sum `9897b80e8eb5c185…`. It applied cleanly to a `git archive` of HEAD.
Scratch: `/tmp/s946a_trees.tjoc`, removed at the end, plus pytest's own folders under `/tmp/pytest-of-michael/`. Nothing in `~/distributed_prng_analysis` was touched, and my worktree's `git status` stayed clean.

## Prior record

Searches run in this worktree on 8313723:
- `grep -n "B235\|B241\|refit_on_all_draws\|MODEL-PAIR\|judged_reference" docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md`: only the "brought current" lines of item 26 and B235. The pair is not landed and is not on the list.
- `ls docs/exchange/from_beta/ | grep -i pair`: only `X-REGISTRY-REPAIR` and `X-STEP0-TRSE-REPAIR`. Beta's MODEL-PAIR R1 review is not in the repository; I read it from `~/s946a_inputs/in/`.
- `grep -rln "Step 6 refuses the live folder" docs/`: the item 26 landing set and Gemini drafts (the diffs only). `grep -rn fsync docs/drafts/m1_item26_landing_set_s851a/ --include=*.md`: nothing. No record covers a failed fsync after a successful rename.
- Read: Beta's R1 review, `READY_s943a.md`, `delta_since_r1.diff`, `s924a_body.md`, `gitenv15.sh`. I also read this code in the package tree: `retrain_check.py` (`_finish`, `_put_back`, `_copy_beside`, `_remove_clone`, `_reference`, `run`), `watcher_dispatch.py:464-560`, `watcher_loop.py` (`read_json`, `load_workspace`, `is_practice_workspace`, `load_checkpoint`, `checkpoint_from_step5`, `_promotion_to_copy`, `_adopt_live_model`), `watcher_trigger_approval.py:351-357,695-712`, `chapter_13_orchestrator.py:700-725`, `retrain_swap.py:150-170`, `meta_prediction_optimizer_anti_overfit.py:2360-2369,4585-4590`, `training_health_check.py:1815-1820`.

Labels:
- GAP 1 (a false notice after a failed fsync that follows a successful rename): **NEW**. It is in the base code too; the package carries it over to the pair.
- GAP 2 (the setting-off path is not the same as main): **NEW**. It contradicts READY s943a's "not changed: the setting-off path" (point 6) and the order's "Off: … byte for byte" (s924a, point 1). It **CHANGES A RULING** only if the owner holds the byte-for-byte words for texts that are now truer.
- NIT 1 to NIT 3: **NEW**.
- Q5 limit "dispatch's own look can fail to not practice" and the pre-existing `rmtree(..., ignore_errors=True)` before the first training: **ALREADY RECORDED** (READY s943a, Limits).
- Turning the setting off with a pair still standing: **ALREADY RECORDED** (READY_ADD, cited in READY s943a).

Not searched: the host, ser8 archives, the private repository, project files outside the repository, and `logs/e2e_session/` (in the main tree, which this job may not touch).

## Findings

### GAP 1: a promotion that is in fact whole is reported as "Step 6 refuses the live folder" (Q4)
- **Where:** `agents/retrain_check.py:262-271` (package), the `Unfinished` words in `_finish`.
- **Inputs:** `_promote` renames the last file, the operational record, and then `fsync_dir` fails. Putting back also fails, because the first file of the list cannot be put back (with the setting on, that is the unlink of a new judged file).
- **What happens:** every operational file is now the new one, and the live record names the live model. The words still say "Step 6 refuses the live folder". The next look finds every file at its new sum, writes PROMOTED and starts Step 6. So the notice is false until then. The words are false with the setting on (refit live) and off (new single model live), and also at a first deployment with the setting on. The first-deployment branch rightly does not fire there, because the record is present, but it falls through to the same false sentence.
- **Shown by a run:** `probe_test_probe_s946a.py::test_probe_fsync_after_record_and_put_back_fails`, logs `pkg_probe2.log` and `base_probe2.log`. Package, refit on, old model: "9 of 9 live files are new … Step 6 refuses the live folder", with `live_record_names_live_model: True`. Package, refit on, empty start: the same words. Base 8313723, setting off: "4 of 4 … Step 6 refuses the live folder", also with a whole new model. So the defect predates the package.
- **Smallest correction (`proposed_s946a.diff`, +3 −1 program lines):** when every operational file stands at its new sum, say "The new model stands whole in the live folder; its Step 6 starts when going live is finished". Tried: my probes give those words in the three whole cases and keep "Step 6 refuses" where the model was removed (`fix_probe.log`). `test_retrain_histories -k test_refit`: 37 passed (`fix_histories_refit.log`).
- **Planted fault 2 belongs here.** I loosened the package's first-deployment condition to `old[record] is None`, which drops "and no live record now". The package's tests let it through: 37 passed (`plant_p2.log`). My probe shows it saying "no operational model is available" while a whole refit stands (`plant_p2_probe.log`). Adding the probe's empty-start case as a test would catch it.

### GAP 2: with the setting off, two texts and one look differ from main (question 5)
- **Where:** `agents/retrain_check.py:265-273` and `agents/watcher_dispatch.py:556`.
- **Run (`base_probe3.log` against `pkg_probe2.log`), setting off, empty start, rename of the record fails:**
  - When putting back works, main says "…; the live model stays" and the package says "…; no model goes live".
  - When putting back fails, main says "Step 6 refuses the live folder" and the package says "The promotion is unfinished and no operational model is available".
  - Both new texts are truer. But they are differences besides the loop's digest check, the REFUSED journal row's `reason` changes with them, and READY s943a says the setting-off path is unchanged.
- **By reading:** `_replay_or_unknown()` also runs with the setting off, as one more marker read on every request the dispatch did not find to be practice. On Python 3.10, `Path.is_file()` raises on errors such as EIO and EACCES; it returns False only for ENOENT, ENOTDIR, EBADF and ELOOP. That turns into a refusal through `_retrain_refusals`, where main would go on. See NIT 1.
- **Correction:** none needed in code. The owner either accepts the truer texts with the setting off or rules them out. READY's point 6 should name them.

### NIT 1: the new marker look can refuse a retrain with the setting off
`agents/watcher_dispatch.py:508-513,556`. A stat error on `loop_workspace.json` now raises `OSError` before `run`, and that is a retrain refusal ("nothing trained"). Shown by reading only. The smallest correction is to look only when it matters: in `run`, evaluate `practice` lazily, or in dispatch pass `practice or (refit setting on and _replay_or_unknown())`. It is rare and fails closed, so no model or draw is lost.

### NIT 2: on real draws, a marker read error with a pair standing refuses the retrain without naming the cause
By reading `retrain_check.py:638-642`. If the marker read fails, `refit` is False, so `ref` is the live refit model. That model has seen the held-back draws, so `_live_seen` refuses. The record gives the "has seen" reason, not the read error. This is fail-closed and nothing is lost. Real-draw activation is held. Not run.

### NIT 3: the new texts are not tested with the setting off
Neither "no model goes live" nor the first-deployment sentence has a setting-off test. The probe `test_probe_setting_off_empty_start_words` would serve as one.

## The questions

**Q5, practice and an unknown workspace kind.** A refit needs all three of these (`retrain_check.py:638-639`): the setting `is True`, `practice is False`, and `provenance == "accepted"`.
- `loop_trigger`, the only practice provenance the approver takes, can never refit.
- With an accepted request in a replay workspace, `_replay_or_unknown` returns True if the marker reads as replay. It also returns True if the marker cannot be read: `read_json` turns an `OSError` from `read_bytes` into "malformed". If the stat itself fails, the result is a refusal.
- So one read error at any marker read gives either one fit or a refusal, never a pair. No marker read happens between `run` and the promotion that could turn the answer.
- The other way round, by reading: mode `real` gives `is_practice_workspace` False (mode check) and `_replay_or_unknown` False, so an accepted request refits. A folder with no marker gives LoopRefusal, so False, and "missing", so False, and the request refits. Both still get their pair.
- Run: `test_refit_on_in_practice_is_as_today` (4 cases) and `test_refit_setting_in_practice_with_a_marker_read_error`, all passed.
- **Planted fault 1:** treat "malformed" as known, `unread is None`. Caught by `[accepted, the marker cannot be read]` (`plant_p1.log`).
- Found right.

**Q2, the loop's take-over.**
- `_adopt_live_model` (`watcher_loop.py:3674-3685`) drops every `judged_reference/` entry, reads and hashes each remaining file, and compares the record's `step5_identity.checkpoint_sha256` with `files[0]` before it writes anything. `_names` keeps the order model, binding, scored, sidecar, so `files[0]` and `files[-2]` are the model and the scored rows.
- Promotion journals written before this package hold model, binding, scored and record, with no judged entries, so the filter changes nothing for them.
- **A record without a digest cannot come from a Step 5 of ours through a retrain.** Step 5 can write one: `step5_identity` is set only when `w3_req` is set, and a W3 failure is non-fatal (`meta_prediction_optimizer_anti_overfit.py:2360-2369`). But `swap.verify_bundle` (`retrain_swap.py:161`), called by `verify_step6_bundle` on every model before PROMOTING since item 26 landed (`80747a8`), refuses such a sidecar. So no PROMOTED row exists whose record lacks the digest, and the loop's new stop cannot be met by today's journals.
- Run: `test_loop_takes_the_operational_model_of_a_pair`, 3 cases, passed (`pkg_practice_pair.log`).
- Found right.

**Q3, `.diagnostics_outputs.judged`.**
- Only `retrain_check.py:755` names it. Chapter 14's readers and `_finish` read `clone/diagnostics_outputs` and the live folder. The only recursive walker is `training_health_check.py:1817`, which runs over the paths it is given, never a clone.
- It lives inside the clone, so it goes with `_remove_clone`'s `shutil.rmtree(clone)` after success, after a refusal (the `finally`), and after a kill (`recover`).
- A leftover from an earlier try cannot be there. The clone path is per approval, `run` refuses an existing clone, and the clone is built by `make_loop_workspace create`, which copies only tracked files. If one were there, `os.replace` onto a non-empty folder fails and the retrain is refused, with nothing live touched.
- Run: the three `test_refit_live_reports_are_not_the_judged_trainings` cases passed.
- Found right.

**Q4, the notices.** I went through every combination of failed going-live and failed put-back, with and without an old model and an old judged one. When the failure comes before the record's rename, every sentence is true:
- The first-deployment sentence fires only with no old record and no live record.
- "the old one, whole" fires only when every operational file is at its old sum.
- "Step 6 refuses" fires when the record is old and the model or rows are new, or when the record is new and the model has been removed.

The one false case is GAP 1. "the judged reference beside it is not whole" is also true when there was no judged folder before, because partial new judged files stand there.

**The setting off.** It is not the same as main beyond the loop's digest check: see GAP 2 and NIT 1. Nothing else differs. With the setting off, `refit` is False, `ref` is root, and the CHECK keys, the vote and the files list are unchanged. The Q3 rename sits inside `if refit:`.

**Planted faults.** P1 (Q5) was caught by the package's tests. P2 (Q4) was not caught by them, but my probe catches it. Both are described above.

## What I tried and found right
Q5 in both directions, the Q2 filter, digest check and old journals, the Q3 folder's readers and its removal on every road, every Q4 sentence except GAP 1, and the three-condition refit gate.

## What I did not try
- Whole test files: the order sends them to VM101.
- A kill during the loop's adoption with a pair.
- `observation_console`.
- Real Steps 3/5/6, real training, a card, real draws, Beta, Gemini.
- Nothing here measures hit rate.

## Runs (one test process at a time, each with `env -u TFM_WATCHER_HALT_PATH -u TFM_WATCHER_HALT_LEGACY CUDA_VISIBLE_DEVICES= PYTHONPATH=.:tests`)

Before running, I grepped the test files for absolute paths and real dataset, pointer, ledger and seal paths. There were no absolute paths. `daily3.json` appears only in a made-up manifest under `tmp_path`, and the ledgers are the fixtures'. Every file ran.

| Run | Result | Peak |
|---|---|---|
| package, `test_retrain_histories -k test_refit` | 37 passed | 0.58 GB |
| package, `test_practice_loop_item54 -k "refit_setting_in_practice or operational_model_of_a_pair"` (private git index and objects, as `gitenv15.sh` shows) | 4 passed | 0.57 GB |
| package, probes (6) | 6 passed, words printed | 0.19 GB |
| base 8313723, probes with the setting off (4) | words printed (the refit probe cannot run on base: no `refit_on`) | 0.19 GB |
| P1 | 1 failed (caught), 36 passed | 0.58 GB |
| P2 | 37 passed (escaped); probe shows the false words | 0.58 GB |
| proposed diff: probes, then `-k test_refit` | 6 passed; 37 passed | — |

A first probe run imported the whole test module and ran 300 cases in one process (299 passed, and 1 failed because of a bug in my probe). That run is not counted; the counted runs are above.

Logs are in `logs/`, trimmed of the Pydantic warnings, with pytest's temporary paths written as `<pytest-tmp>`.

## Files
`ATTACK_s946a.md`, `proposed_s946a.diff` (on the package; it passes `git apply --check` on package+8313723), `probe_test_probe_s946a.py`, `logs/*.log`, `SHA256SUMS`.
