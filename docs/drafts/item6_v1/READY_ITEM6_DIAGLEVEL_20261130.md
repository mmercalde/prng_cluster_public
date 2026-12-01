# READY: item 6 add-on, Step 5 diagnostics_level (2026-11-30 night, Team Alpha build agent s26a)

## Prior record

**Searches run** (worktree at main `2eb65de` plus the item 6 landing files, copied and sha256-checked against
`/home/michael/tfm_worktrees/_land_item6_v1/`, 0 mismatches):
- `/bin/grep -rln "diagnostics.level|diagnostics_level" docs/ --include=*.md` (20 files: `docs/drafts/loop_v1`, `docs/drafts/unit_w`,
  `docs/drafts/selfplay_nn_v2`, `docs/exchange/to_beta`, `docs/exchange/from_beta`, read but not edited).
- `/bin/grep -rn "full training diagnostics|diagnostics by default"` over `docs/`, `CLAUDE.md`, `AGENTS.md`.
- `/bin/grep -n -i diagnost` over `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/PROJECT_FILE_CATALOG.md`.
- Owner ruling files read: `logs/e2e_session/OWNER_RULING_defaults_20261123.txt`, `..._evening_diagnostics_frontier_20261130.txt` (main tree).
- Code: `meta_prediction_optimizer_anti_overfit.py`, `agent_manifests/reinforcement.json`, `agents/watcher_agent.py` run_step,
  `agents/watcher_loop.py`, `agents/registry/parameter_registry.py`, `agents/watcher_applied_types.py`, `scripts/make_loop_workspace.py`.
- Not searched: `docs/TB_RULING_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md` by name (the docs/ grep covered them by
  content: no hit outside the 20 files); the host, ser8 archives, the private repository, project files outside the repository.

**Facts verified**
- `--diagnostics-level` exists, choices `legacy|full`, default `legacy`: `meta_prediction_optimizer_anti_overfit.py:3374-3378`. It acts
  only with `--enable-diagnostics` (`:398`, `:2889-2891`).
- `agent_manifests/reinforcement.json:179` sets `enable_diagnostics: true`; no `diagnostics_level` anywhere in the file; no `args_map`;
  `parameter_bounds` used for other params (`:78-81` enable_diagnostics).
- WATCHER drops undeclared keys: `agents/watcher_agent.py:2207-2216`; skips None: `:2634-2636`; underscore-to-hyphen fallback `:2619`.
- Item 6 fragments: `docs/drafts/item6_v1/manifest_fragments/{README.md, reinforcement.default_params.json}` and `OWNER_BY_HAND.txt`
  in the item 6 landing folder: present as described.
- **`config_manifests/parameter_registry.json` does not exist** (only `feature_registry.json`, `survivor_volume.cap`). The parameter
  registry is `agents/registry/parameter_registry.py` (switch_check.py:8-12 names it the KNOW source). **`enable_diagnostics` is not in
  it.** Its only registry entry is the WATCHER applied-record allowlist, `agents/watcher_applied_types.py:128` (Step 5, bool). I
  registered `diagnostics_level` in both (see Files).

**Why the 2026-11-23 flip never happened** (ALREADY RECORDED, each):
- `OWNER_RULING_defaults_20261123.txt` item 3: "Full diagnostics on by default (--diagnostics-level full) once the manifest entry
  exists", with the condition "each default flips only when that piece of work is landed, which still needs his yes".
- Manifest entry proposed with value `null` (byte-identical argv), not `full`: `docs/drafts/loop_v1/READY_LOOP_DIAG_2_20261123.md:66-107`.
- Listed as an owner item "not built": `docs/drafts/loop_v1/READY_LAND_CH14_DIAG_20261125.md:345-347`.
- Still open as a question to the owner: `docs/drafts/unit_w/READY_W3_20261127.md:344` ("his 2026-11-23 yes waits on it").
- No TODO row found for it in `docs/TODO_CONSOLIDATED.md` (grep above).
- So: no manifest entry was ever built, and the CLI default stayed `legacy`; nothing flipped.

**Labels:** registry entries, fragment value, loop pass-through, gates: NEW, under the 2026-11-30 evening ruling item 1 (which closes
2026-11-23 item 3). CLI default kept `legacy`: ALREADY RECORDED (`READY_LOOP_DIAG_2` registry draft `default="legacy"`; the
2026-11-30 ruling names only the manifest, the registry and the loop). Nothing here CHANGES A RULING.

## Choice: CLI default stays legacy
The ruling asks for the manifest key, the registry and the loop; it does not name the CLI. Manual runs stay as they are; every WATCHER
Step 5 run gets `full` from the manifest once the owner lands it, and the loop passes `full` itself so it does not depend on the manifest.

## Files changed (vs the item 6 landing; same relative paths here)
| File | Lines | What |
|---|---|---|
| `agents/watcher_loop.py` | 61-65, 1347-1348 | `LOOP_DIAGNOSTICS_LEVEL = "full"`; `_params` adds `diagnostics_level` (all steps get it; WATCHER drops it where undeclared) |
| `agents/registry/parameter_registry.py` | 428-440 (vs main) | Step 5 `ParameterSpec` CHOICE `legacy,full`, default `legacy`, flag `--diagnostics-level` |
| `agents/watcher_applied_types.py` | 128 | Step 5 allowlist `"diagnostics_level": _e("legacy", "full")` (needed by `test_registry_covers_manifest_defaults` once the manifest lands) |
| `scripts/make_loop_workspace.py` | 246-254 | fragment form also applies `add_keys_value` (replay workspaces get the owner's value) |
| `docs/drafts/item6_v1/manifest_fragments/reinforcement.default_params.json` | 8-21, 28-29, 32 | `add_keys_value`, `add_parameter_bounds`, flag doc, argv-change note |
| `docs/drafts/item6_v1/manifest_fragments/README.md` | 10, 17-32 | table row; apply steps; why this key changes argv on purpose |
| `tests/test_watcher_loop_lane_a.py` | 176-182, 1285-1374, 1381 | mutants MA40, MA41; gate G40 |
| `tests/test_registry_diaglevel.py` | new, 214 lines | gates R01-R03, mutants MR01-MR03 |

## Owner-by-hand change (Michael)
In `agent_manifests/reinforcement.json`: add `"diagnostics_level": "full"` to `default_params`, and to `parameter_bounds`
`"diagnostics_level": {"type": "categorical", "values": ["legacy", "full"], "default": "legacy"}` (description in the fragment).
The fragment file is git-ignored (`.gitignore:41` `*.json`): `git add -f`. Listed in `OWNER_BY_HAND.txt` here. After this, every
WATCHER Step 5 argv carries `--diagnostics-level full` next to `--enable-diagnostics`; training is identical, report content grows.

## Suites run (once each, 6 parallel lanes, CPU only; logs in /home/michael/agent_lanes_20261130/s26a_diaglevel/out/, sha256 prefix)
| Suite | Result | Log |
|---|---|---|
| `tests/test_watcher_loop_lane_a.py` | 23/23 PASS (22 old + G40) | A.txt `9b986b925312` |
| `... --mutants MA40,MA41` | 2/2 KILLED | Amut.txt `10a53881c953` |
| `tests/test_registry_diaglevel.py` | 3/3 PASS | rd.txt `7a2999433cbb` |
| `... --mutants` | 3/3 KILLED | rdmut.txt `2013dff10f25` |
| `tests/test_watcher_applied_record.py` (pytest) | 44/44 passed | N.txt `696aa18fa547` |
| `tests/test_loop_wiring.py` | 9/9 PASS | Dwiring.txt `0adeff34d6cf` |
| `tests/test_loop_entry_replay.py` | 8/10 PASS, E09 and E28 NOT_BUILT (item 7), rc 1: same as the item 6 proof `final_p1_Dentry.txt` | Dentry.txt `552f20c713c7` |
| `tests/test_why_report_flags.py` (pytest) | 32/32 passed | why.txt `014287a16bf2` |
| `tests/test_registry_repair.py` / `test_registry_ll_register.py` | 5/5, 9/9 | reg.txt `1f04b358f21b`, regll.txt `619e227cc0a8` |
| `tests/test_switch_check.py` / `_units.py` | 15/15, 5/5 | sc.txt `ea6bdf5dec17`, scu.txt `730b9c62e898` |
Replay check: the E41 workspace's `agent_manifests/reinforcement.json` holds `diagnostics_level: "full"` (make_loop_workspace applied it).
No replay cycle in these suites reached Step 5, so G40 is the Step 5 argv evidence.

## Mutants (each applied in memory, hit counter > 0, gate red on its own tag)
- MA40 (G40): pass-through removed from `_params` → `[G40] (a) loop Step 5 argv level None`. KILLED.
- MA41 (G40): loop passes `legacy` → `[G40] (a) ... level legacy`. KILLED.
- MR01 (R01): the whole `ParameterSpec` block dropped → `[R01] diagnostics_level listed 0 times`. KILLED.
- MR02 (R02) / MR03 (R03): allowlist entry dropped → `[R02] not allowlisted` / `[R03] ... ('diagnostics_level', 'unlisted')`. KILLED.
G40 (a) uses a manifest with the key declared `null`, so it isolates the loop's value from the manifest's; (b) applies the real fragment;
(c) Step 6 drops the key. The value is checked against the Step 5 parser's choices read by ast (`:3374`).

## Open points
1. The tracked TODO line for this ruling (CLAUDE.md rule 8) is to be added with the 4c landing, per the ruling file; not done here.
2. `diagnostics_level: full` acts only while `enable_diagnostics` is true (manifest `:179`). The loop does not force `enable_diagnostics`;
   G40 asserts `--enable-diagnostics` is on the argv. Owner: should the loop also pass `enable_diagnostics: true`? Not done (not in the ruling).
3. `parameter_bounds` style: reinforcement.json uses `categorical`/`values` (`model_type`); `agents/step_runner/command_builder.py:151+`
   checks `choice`. I followed the manifest's own style. Whether the step_runner path reads this manifest: UNVERIFIED.
4. `scripts/make_loop_workspace.py` does not apply `add_parameter_bounds` (run_step does not read bounds); stated in the code comment.
5. Memory: `free -g` showed 0 in the "free" column and 12-13 GB "available" (buff/cache) before each run; I read "available".
6. `tests/test_switch_check.py` wrote its default work dir `/home/michael/tfm_test_fixtures/switch_check/sc_run_20261130T213349`
   (outside my write area). I removed that one dir (my run, 1.2 MB); older dirs there untouched.
7. Piece 3 (Optuna trial-run diagnostics, `:2033-2034`) not touched, per the ruling.
No commit, push, pipeline, WATCHER, relay, GPU or ssh. Nothing written to the main tree or another worktree.
