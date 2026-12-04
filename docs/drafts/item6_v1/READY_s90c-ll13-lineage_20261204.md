# READY: LL-13 lineage fields on main (s90c-ll13-lineage, 2026-12-04)

Build agent, Team Alpha. Base `f66b534`. Nothing committed, pushed or launched. No GPU, no rig, no
draw history: synthetic candidate records only. Nothing here measures hit rate; no gate judges a seed.

## Prior record

Searches run (worktree at `f66b534`):

- `/bin/grep -rln "LL-13\|promote_lineage" docs/ logs/` -> 16 files; the governing ones read below.
- `/bin/grep -n "LL-13\|promote_lineage\|lineage" docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/PROJECT_FILE_CATALOG.md`
  -> TODO `:46`, `:63`, `:86`, `:215`; nothing on LL-13 in BACKLOG, LEADS or the catalog.
- `git log -S"promote_lineage" --oneline --all` -> only docs commits on main (`f66b534`, `5f31fe2`,
  `673bfad`, `883f39d`, `2eb65de`, `12751d0`, `5c0e8d2`, `76234eb`) and the branch snapshot `1338194`.
- `git diff 41ad509 1338194 -- chapter_13_acceptance.py` (the branch change); `git log 41ad509..HEAD -- chapter_13_acceptance.py`
  -> empty: the file is unchanged on main since the branch point.
- `git grep -n "learned_policy_active\|parent_policy_id\|learned_policy_candidate" -- '*.py'` (readers).
- `docs/TB_RULING_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`: covered by the first grep;
  no hit outside the files listed here.

What already decides the subject:

| Record | What it says | Label |
|---|---|---|
| `docs/drafts/item6_v1/RECONCILIATION_SELFPLAY_20261203.md` section 12, Q4 table (LL-13 row) | Port as optional fields, old promotion behaviour the default; after-commit review while inert | ALREADY RECORDED (this task implements it) |
| `docs/exchange/from_beta/X-SELFPLAY-DESIGN_R2_BETA_REVIEW.md:53` (Q4, LL-13) | Optional fields and backward-compatible parsing first; legacy default; the transform-only fingerprint accepts omission; before-commit once a counted path trusts it | ALREADY RECORDED |
| `logs/e2e_session/OWNER_RULING_defaults_20261123.txt` item 4 + CONDITION (main tree, git-ignored) | `promote_lineage = keep` as default, but each default flips only when landed AND with the owner's yes then | ALREADY RECORDED; default left at `drop` |
| `docs/TODO_CONSOLIDATED.md:215` | Promotion seam: `SelfplayCandidate` has no `transforms`; still OPEN | ALREADY RECORDED; this build adds the field, the seam to Steps 1-6 stays open |
| `docs/TODO_CONSOLIDATED.md:63`, `:86` | Lane 3 branch-built, unlanded; LL-13 branch-built | ALREADY RECORDED (status) |
| `docs/drafts/item6_v1/PLAN_ITEM6_v4_20261130.md:788-791` | Lane 3 gets its own plan; item 6 closes only when lane 3 lands | ALREADY RECORDED; this is one lane 3 piece, item 6 not closed by it |
| `docs/drafts/loop_v1/SWITCH_CHECK_20261123.md:237` | `promote_lineage`: "none: not a WATCHER step script" | ALREADY RECORDED; registry not touched |
| `1338194:docs/drafts/loop_v1/READY_LOOP_SELFPLAY_20261123.md:56`, `:337` | Branch kept `drop` as default; Q1 (flip to keep) with the owner | ALREADY RECORDED |

New in this document: the verification of the "parser drops the lineage" line (below), the shape
refusal (task item 3), and the open points at the end.

Not searched: the host, ser8 archives, the private repository, project files outside the repository.
Owner ruling files under `logs/` were read from the main tree (`~/distributed_prng_analysis/logs/`),
since `logs/` is git-ignored.

## The UNVERIFIED line, checked

Reconciliation section 12: "The manual promotion parser drops the transforms, parent and fingerprint."
**Confirmed at pristine HEAD `f66b534`:**

- `chapter_13_acceptance.py:224-236` (HEAD): `SelfplayCandidate` has 12 fields, none of them lineage.
- `chapter_13_acceptance.py:240-255` (HEAD): `from_dict` reads exactly those 12 keys with `data.get`;
  `transforms`, `parent_policy_id`, `fingerprint`, `fitness_delta` in the candidate JSON are ignored.
- `chapter_13_acceptance.py:830-845` (HEAD): `promote_candidate` writes a fixed 14-key dict; no lineage.
- `chapter_13_acceptance.py:997-1007` (HEAD): `--promote` = `from_file` -> validate -> `promote_candidate`.
- The orchestrator does write all four (`selfplay_orchestrator.py:506-510`, set at `:1636-1680`).

So a promoted `learned_policy_active.json` today carries no transforms, and the selfplay loader
(`policy_conditioned_episode.py:140-170`) conditions the next episode on none. Mutant ML03 restores
exactly this drop and is killed by gate L2 [LIN-KEEP].

## What changed

One code file, `chapter_13_acceptance.py` (+159 / -16; the 16 are re-written signature lines and
whitespace-only lines, no logic removed):

- `:68-85` constants: `PROMOTE_LINEAGE_MODES = ("drop", "keep")`, `PROMOTE_LINEAGE_DEFAULT = "drop"`,
  `LINEAGE_FIELDS`, `LINEAGE_TRANSFORM_SECTIONS`, with the owner-ruling note.
- `:255-261` four optional fields on `SelfplayCandidate` (default `None`), names as the branch and the
  orchestrator define them: `transforms`, `parent_policy_id`, `fingerprint`, `fitness_delta`.
- `:265`, `:279` `from_dict` passes them through only when present, uncoerced.
- `:290-297` `to_dict` leaves out a lineage key whose value is `None`, so a candidate without lineage
  gives the same dict as before.
- `:746-756` `resolve_promote_lineage`: argument, else `watcher_policies.json` `selfplay.promote_lineage`,
  else `drop`; any other value is a `ValueError` naming the allowed values. (`watcher_policies.json:94-101`
  has no such key, so the live default is `drop`.)
- `:758-813` `lineage_violations`. Both modes, present fields only: `transforms` must be an object and
  each of filter/weight/mask/window present an object; `parent_policy_id` string or null; `fingerprint`
  16 lowercase hex or null; `fitness_delta` finite number, not bool, or null. Under `keep` only:
  no unknown transform section, `policy_transform.validate_policy_schema` passes (the loader would
  otherwise fall back to an empty baseline without telling anyone, `policy_conditioned_episode.py:161-165`),
  and a declared fingerprint equals the fingerprint of the declared transforms (the branch's check).
  Every message starts `lineage: ` and names the field.
- `:815-842`, `:872-873` `validate_selfplay_candidate` gets keyword-only `promote_lineage`; check 7 appends
  the lineage violations after checks 1-6 (REJECT, logged to `acceptance_decisions.jsonl`).
- `:927-952`, `:969-978` `promote_candidate` gets keyword-only `promote_lineage`; refuses (returns False,
  logs the reasons, writes nothing) on any lineage violation; under `keep` adds `transforms` (`{}` when
  absent), `parent_policy_id`, `fingerprint` (recomputed from the transforms), `fitness_delta`,
  `promote_lineage: "keep"` (as the branch, `1338194:chapter_13_acceptance.py:958-966`).
- `:1091-1095` CLI `--promote-lineage {drop,keep}` (unset = policies, else drop); `:1106-1107`, `:1137-1150`
  passed to validate and promote; on a refused `--promote` the `lineage: ` violations are printed
  (other violations still print nothing there, as before).

Not ported from the branch (LL-12, out of scope): `validation_mode`, `hit_rate_shadow`, `--hit-evidence`,
`hit_evidence_violations`, the `hit_validation` block, `--active-file`. Not touched: the proposer (LL-14),
the hit validator (LL-12), the trend record (CD-17), the orchestrator, the registry, manifests.

One test file: `tests/test_c13_lineage_ll13.py` (588 lines), style of `tests/test_c13_audit_result_g.py`
(in-memory mutants, hit counter, tag-credited kills; outputs under git-ignored `logs/`).

## Inert

- No other tracked `.py` names `promote_lineage` (gate L4 [INERT-READERS]).
- The only code naming `learned_policy_active.json` besides Chapter 13 is the selfplay side:
  `policy_conditioned_episode.py:53,140-170` (loader) and `selfplay_orchestrator.py:686-705` (calls it).
  Selfplay reports and changes no main code (CLAUDE.md, learning loop item 7). No Step 1-6 script,
  WATCHER apply path or verifier reads the active file or the lineage (L4 pins this file list; a new
  reader turns L4 red and asks for this re-check).
- `agents/watcher_dispatch.py:215-217` reads the candidate file (not the active file) and hands it to the
  advisory LLM only; this build does not change the candidate file.
- Under the default `drop`, nothing new is written anywhere (L1).

## Tests

Run on VM 101, venv `~/venvs/torch`, CPU only, 2026-12-04:

| Run | Result |
|---|---|
| gates, current code | **4/4 PASS** (L1 24.7 s, L2 0.15 s, L3 0.39 s, L4 0.07 s) |
| mutants (21, 8 in parallel) | **21/21 KILLED**, each on its credited gate's tag, hit counter > 0, wall 29 s |
| red-on-old (`L_CODE_ROOT` = `git archive HEAD`) | L1 PASS, L4 PASS, **L2 and L3 FAIL** (`validate_selfplay_candidate() got an unexpected keyword argument 'promote_lineage'`), as expected |

Gate list: L1 [DEF-ABSENT] [DEF-PRESENT] [DEF-API]; L2 [LIN-KEEP] [LIN-LOADER] [LIN-OLD] [LIN-POLICY]
[LIN-CLI] [LIN-MODE]; L3 [MAL-REFUSE] [MAL-CLI] [MAL-KEEP-ONLY]; L4 [INERT-READERS]. Mutants ML01-ML21
are in the test file with one-line descriptions (default flipped, parser drop restored, keep not written,
fingerprint copied not recomputed, policies setting ignored, unknown mode accepted, CLI flag not passed to
promote, each shape check removed, refusal not printed, mismatch accepted, keep-only checks run under
drop, unknown section accepted, schema not checked). Kill credit is by gate tag family (DEF-/LIN-/MAL-),
not by the single tag; the failing tag of every kill is printed in the run output.

Suites touched: only the new file. `tests/test_selfplay_nn.py` ARM-READER calls
`SelfplayCandidate.from_file` (`tests/test_selfplay_nn.py:2508`); `from_file` still never raises and returns
the same field values, but that suite was NOT re-run here (it needs the NN fixture run; not in scope).

## Proof the default path is unchanged

Gate L1 runs the real `main()` of two sources in child processes, the clock frozen and `os.getpid` pinned
in both: the pristine file (blob of `chapter_13_acceptance.py` at `cd6804a`, the last commit touching it,
sha256 `e908476c...f581a3`, pinned and equal to HEAD `f66b534`'s blob) and the code root. Every other
import is the same tree. For each case it runs `--validate-selfplay`, `--validate-selfplay --json`,
`--promote`, `--history --json`, then compares rc, stdout, stderr (log time prefix stripped only) and
every file in the run folder byte for byte.

- Lineage absent: 6 records (accept, low fitness, low R2 plus low survivors, escalate, wrong source and
  status, sparse) x 3 policies (min_survivor 100, empty, a copy of the tracked `watcher_policies.json`)
  = 18 cases, all identical.
- Lineage present and well formed, default `drop`: 7 records (orchestrator-shaped with `{}`, with a
  filter, first episode with nulls, a rejected one, and three that only `keep` refuses: fingerprint
  mismatch, schema-invalid, unknown section) = all identical to pristine.
- Files compared: `learned_policy_active.json`, `acceptance_decisions.jsonl`,
  `telemetry/learning_health.jsonl`, `telemetry/learning_health_latest.json`, and the inputs.
- `SelfplayCandidate.to_dict()` without lineage equals the pristine one; the old positional call
  `validate_selfplay_candidate(candidate, policies)` still works.

## Open points

1. **Malformed lineage is refused in both modes (task item 3).** This is the one place the default path
   differs from pristine: a candidate whose lineage fields are present and of the wrong type (e.g.
   `transforms` a list, `fitness_delta` a string) was promoted before (fields ignored) and is now
   REJECTed. The orchestrator never writes such a record (`selfplay_orchestrator.py:1636-1680`). If the
   owner wants pristine behaviour even for such records under `drop`, move the shape checks below the
   `promote_lineage != "keep"` return at `:797`; mutant ML19's gate would then need its expectation changed.
2. **Flipping the default to `keep`** needs the owner's yes at the time (ruling 2026-11-23 CONDITION).
   Under `keep` the selfplay loader conditions the next selfplay episode on the promoted transforms
   (the intended effect, L2 [LIN-LOADER]); still no counted path reads them.
3. **Before a counted promotion trusts lineage**, Beta Q4 asks for a handoff that binds effective settings,
   origin, model and sealed evidence; that is LL-12 / item 7 work and before-commit review. Not built here.
4. **Attack agent:** CLAUDE.md asks for an attack agent that did not write the code before any Beta round.
   Not run by this build agent; the lead's call.
5. **Registry / WATCHER:** `--promote-lineage` is not in `parameter_registry.py` or any manifest
   (consistent with `SWITCH_CHECK_20261123.md:237`, "not a WATCHER step script"). A switch-check run would
   list it as a lead-owned code setting.
6. `chapter_13_acceptance.py` is not named in `scripts/owner_land.py` or `scripts/gate12_parity_gate.py`
   (`grep -n chapter_13_acceptance` on both: no hit), so it is not owner-by-hand or governed.

## Landing file list

```
$ git status --short
 M chapter_13_acceptance.py
?? docs/drafts/item6_v1/READY_s90c-ll13-lineage_20261204.md
?? tests/test_c13_lineage_ll13.py

$ git diff --stat
 chapter_13_acceptance.py | 222 +++++++++++++++++++++++++++++++++++++++++++----
 1 file changed, 206 insertions(+), 16 deletions(-)
```

(Updated after fix pass 1; the file set is unchanged: one modified code file, two new files.
The pre-fix figure was +159/-16.)

Test outputs (git-ignored): `logs/c13_lineage_ll13_selftest/run_20261203T212345/` (gates),
`run_20261203T212418/` (mutants), `red_on_old/`. Fix pass 1 outputs: see "Fix pass 1" below.

Reproduce: `python3 -u tests/test_c13_lineage_ll13.py` then `python3 -u tests/test_c13_lineage_ll13.py --mutants`.

## Fix pass 1 (s90cf-fix, 2026-12-04; from attack s90cx)

Source: `ATTACK_s90cx-attack_20261204.md` (attack worktree 20261203-215034-s90cx-attack, read only).
Lead decision applied: under `drop` (the default), lineage fields are ignored exactly as f66b534
ignores them, whatever their type or size; no lineage check runs under `drop`. This **supersedes
open point 1 above** (malformed lineage is no longer refused under `drop`). Brief item 3 ("refused
with a clear message") now holds under `keep` only, by lead decision.
Nothing committed, pushed or launched; no GPU, rig, relay or draw history.

### Per finding

| # | Fix (file:line) | Gate |
|---|---|---|
| F2, F6 | `chapter_13_acceptance.py:779-780`: `lineage_violations` returns `[]` at once unless the mode is `keep`; the type, NaN and size checks all sit below it. The huge-int `math.isfinite` call no longer runs under drop. | L1 [DEF-MALFORMED-DROP] (`tests/test_c13_lineage_ll13.py:432-440`): every MALFORMED record plus 15 TYPE_CASES (`:354-374`: wrongly typed sections, NaN and -inf in transforms, inf and 10**400 fitness_delta, 17-char fingerprint, list/dict parent, schema-invalid with null fingerprint), under the default and under explicit `--promote-lineage drop`: same rc, stdout, stderr, and byte-identical files as the pristine f66b534 blob. L3 [MAL-DROP-IGNORED] (in process, includes 10**5000). Mutant ML19 (checks run under drop) killed. |
| F1 | `:836-857`: under keep, `validate_policy_schema` and `compute_policy_fingerprint` are wrapped; an exception becomes `lineage: transforms invalid: ...`. The fingerprint is now always computed at validation under keep (before, only when one was declared), so the `mask.exclude_features: 5` case is refused before ACCEPT is logged and promotion never reaches the crashing call. | L3 [MAL-KEEP-TYPES] (`:546-566`, all four attack shapes, in process; any exception is a tagged failure via `safe`, `:538`); L3 [MAL-CLI] (`:573-592`, `--promote-lineage keep` on mask_int, minsurv_str and others: rc 1, no "Traceback" on stderr, no `accept` entry in the decision log, no active file). Mutants ML27, ML28, ML29 killed. |
| F8 | `:803-813`: walk of the whole transforms value (dicts and lists); any float NaN or infinity is refused with its path. `fitness_delta` is refused if not finite or not in float range (`:824-832`, OverflowError caught). Parent and fingerprint are strings by check, so they cannot hold NaN. | L3 [MAL-KEEP-TYPES] cases nan_window, inf_nested, delta_inf, delta_huge, delta_past_str_limit; [MAL-CLI] nan_window. Mutants ML30, ML31 killed; ML32 covers the message helper `show` (`:783-788`), which can no longer crash on an int past Python's str-digits limit. |
| F7 | `:747-760`: `resolve_promote_lineage(promote_lineage)` reads the argument, else the engine's own policies file, else `drop`. Both `validate_selfplay_candidate` (`:880`) and `promote_candidate` (`:993`) call it the same way. The `policies` argument of validate now sets thresholds only (docstring `:872-876`). | L2 [LIN-ONE-MODE] (`:515-527`): engine file keep + policies arg without the key -> keep (fp mismatch refused); engine file drop + policies arg saying keep -> drop (accepted, promoted without transforms). Mutant ML33 (validate reads its policies arg) killed by LIN-ONE-MODE. |
| F3 | Gates for the five survivors: X1 -> TYPE_CASES section_weight_list / section_mask_str / section_window_int; X2 -> fp_long, with the gate now requiring the format text "16 lowercase hex" (`:343-345`, `:372`; a mismatch message also names "fingerprint", which is why ML12 first survived under keep); X4 -> bad_schema_nofp (schema-invalid, fingerprint null); X5 -> [MAL-CLI] two_fields record, both reasons must be printed and logged; X6 -> parent_list, parent_dict. | Mutants ML22 (X1), ML23 (X2), ML24 (X4), ML25 (X5), ML26 (X6) killed, all in L3. |
| F5 | Test run folder is `run_<time>_<pid>_<8 hex random>` (`tests/test_c13_lineage_ll13.py:73-77`). New `--print-work` mode prints it. | L5 [HARNESS-UNIQUE] (`:625`): four runs started together must print four distinct folders. Red on the old harness is the attack's own reproduction (6 runs via `xargs -P 6` -> FileExistsError); the old file has no `--print-work`, so L5 was not executed against it. |

Existing-mutant anchors that the fix moved were updated to the new text with the same meaning:
ML13, ML14, ML18, ML19, ML21. MALFORMED is now checked under keep only (L3 [MAL-KEEP-TYPES]); under
drop the same records must be ignored (L3 [MAL-DROP-IGNORED], L1 [DEF-MALFORMED-DROP]).

### Counts (final, run side by side on this tree)

- Gates: **5/5 PASS** (L1 52.6 s with 25 new parity records, L2, L3, L4, L5); rc 0.
  `logs/s90cf_fix1/gates.txt` sha256 `631c10dd...12cb`. After that run, only L3's fixture strings
  (fingerprint "16 lowercase hex") and the ML25/ML33 mutant texts changed, so L3 was run once more on
  the final file: PASS, `logs/s90cf_fix1/gates_L3_final.txt` sha256 `33e449c1...5f33`.
- Mutants: **33/33 killed** (21 old + 12 new), rc 0. `logs/s90cf_fix1/mutants.txt` sha256
  `9c9a79b3...8e8aaa`. The first mutant run stopped on an ML25 anchor that matched more than once
  (rc 2). The second run had 31/33, with ML12 and ML23 surviving: under keep, a wrongly sized
  fingerprint is also refused as a mismatch. The gate was then tightened, and the third run gave 33/33.
- Red on the pre-fix build (`L_CODE_ROOT=logs/s90cf_fix1/prefix_tree`, the build file as attacked,
  sha256 `419f7320...95b8`): L1 FAIL [DEF-MALFORMED-DROP], L2 FAIL [LIN-ONE-MODE], L3 FAIL
  [MAL-KEEP-TYPES] (TypeError), L4 and L5 PASS (they test code the fix did not change).
  `logs/s90cf_fix1/red_on_prefix.txt` sha256 `92f60e45...e8aaa`.
- Final file hashes: `chapter_13_acceptance.py` `22e1d889...587e`, `tests/test_c13_lineage_ll13.py`
  `a65e8c69...0ba7`.
- Other suites: only `tests/test_c13_lineage_ll13.py` exercises the changed code (`git grep` over tests:
  `test_switch_check.py:200` uses a synthetic stub string, not this file). `test_selfplay_nn.py` is F9, below.
- `logs/` is git-ignored. These outputs back this report's counts and are not landing evidence; the lead's
  fresh-copy proof reruns them.

### Not fixed (lead: not now), open points

- **F4** L4 [INERT-READERS] does not see a reader that calls `load_active_policy()` or imports
  `LEARNED_POLICY_ACTIVE_FILE` / `SELFPLAY_ACTIVE_FILE`, and it does not look at untracked files. Still open; attack's one-line fix stands.
- **F9** `tests/test_selfplay_nn.py` ARM-READER (`:2506-2509`, `SelfplayCandidate.from_file`) still not
  re-run. Fix pass 1 did not touch `from_dict`/`from_file`/`to_dict`.
- `SelfplayCandidate.to_dict()` (`:291-298`) still returns lineage fields that are present (whatever the
  mode; the mode is an engine setting, the candidate does not know it). It is written to no file in this
  module (`grep -n "to_dict()"`: only `decision.to_dict()` at `:660`, `:1157`, `:1257` and the policy
  dataclass at `:192`), so no CLI output differs, and [DEF-MALFORMED-DROP] confirms that. An API caller that compares
  `to_dict()` of a candidate with lineage present would see more keys than in f66b534. UNVERIFIED that no
  caller outside this file does so (attack F10: no outside callers of the engine methods; `to_dict` not checked).
- Brief item 3 now holds under keep only (lead decision). The owner should know the default path
  accepts malformed lineage silently, as main does today.
