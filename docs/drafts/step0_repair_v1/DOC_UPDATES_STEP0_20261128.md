# Doc edits for the Step 0 (TRSE) repair landing

Team Alpha build agent, 2026-11-28. A list of edits, not made. The owner (or the landing session)
applies them in the same landing as the code. Line numbers are at worktree HEAD `5c0e8d2`.

## Prior record

- Searches: `/bin/grep -rIln "confirmed_windows" docs --include=*.md` (outside `drafts/`, `exchange/`);
  `/bin/grep -n "window_size\|stride\|trse_context" docs/TRSE_INTEGRATION_PLAN_S121.md`;
  `grep -n "trse.json\|Step 0" docs/PROJECT_FILE_CATALOG.md`; `grep -n "TRSE\|trse" docs/TODO_CONSOLIDATED.md`;
  reads of `docs/PIPELINE_BEHAVIOUR_MODEL.md:196-210`, `docs/TRSE_STEP0_AUDIT_v1.md:241`, `:260`. The build
  report `READY_STEP0_CODE_20261128.md` holds the full search list.
- Documents found: design section 3.8 (the edit list this note completes); Beta F1 supplement
  (main tree `logs/e2e_session/BETA_POSITION_step0_F1_supplement_20261128.txt:3-4`, condition "document the
  retirement of the two analytical controls (listed in the S121 integration plan)").
- Labels: items 1-5 ALREADY RECORDED (design 3.8). Item 6 (retirement of `window_size`, `stride`) ALREADY
  RECORDED as a Beta condition (supplement `:4`), left out of the design; listed here. Items 7-9 NEW (doc
  lines that will read wrong after landing, found by the search above). No item CHANGES A RULING.
- Not searched: the host outside the two trees, ser8, the private repository, project files outside the
  repo (including `claude/TFM_LEARNING_LOOP_OWNER_INTENT_20261124.md`).

## The edits

### From design section 3.8

1. **`docs/TODO_CONSOLIDATED.md:70`** (`- [f] TRSE \`except\` handler calls \`logger\`, not defined at module
   level — Ch1 §17.3`): mark closed, e.g. append `— CLOSED 2026-11-28, Step 0 repair: the handler prints
   (window_optimizer.py write-back)`. Drift: the design cited `:70` and `:209`; the table row is now at
   **`:211`** (its last cell still cites `window_optimizer.py:1084`, a stale line; the handler was at `:1237` at
   `5c0e8d2`). Close the row at `:211` the same way.
2. **`docs/TODO_CONSOLIDATED.md:132`** (the item 6 Step 0 repair row, added at `18e4347`): status cell from
   `NONE (design running; owner lands the manifest)` to landed, with the commit, and cite this folder and
   the landing refresh evidence `logs/e2e_session/step0_landing_refresh_20261128/`. `:133` (the two switches)
   is unchanged: not in this piece.
3. **`docs/TODO_CONSOLIDATED.md:219`** (`TRSE confirmed_windows accumulation analysis`): add that the entries
   now live in `trse_context_confirmed_windows.json` (schema `trse_confirmed_windows.v1`), labelled as Step 1
   sieve-search configurations, not predictive success. Status stays OWNER. Drift: the design cited `:217`.
4. **`docs/PROJECT_FILE_CATALOG.md:259`** (`TEAM_ALPHA_TRSE_FIX_PROPOSAL.md` … **AWAITING RULING**): to ruled
   and landed: F1 option (a) (manifest), F2 separate artifact plus identity freshness, F3 separate history
   file with a one-time carry; staleness by identity, not age; F4, F6 not done.
5. **`docs/PIPELINE_BEHAVIOUR_MODEL.md:199-203`** (F1 and F2 bullets, both **AWAITING RULING**): to landed.
   F1: three keys removed from `agent_manifests/trse.json`. F2: Step 1 writes its history to
   `trse_context_confirmed_windows.json` and never writes `trse_context.json`; WATCHER and `trse_step0.py`
   decide Step 0 freshness by the context's `context_identity` (dataset sha256, record count, cut-off,
   params), not mtime. Drift: design cited `:199-201`; F2 runs to `:203`.
6. **The session handoff** (`TFM_SESSION_HANDOFF_20261128.md`, project documents): the landing, the refresh
   evidence, and the owner rulings of 2026-11-28 verbatim in `logs/e2e_session/OWNER_RULING_*.txt`
   (CLAUDE.md §1 rule 8).

### Left out of the design: retirement of `window_size` and `stride` from Step 0's manifest

7. **Where they were named.** `docs/TRSE_INTEGRATION_PLAN_S121.md` §2.B "Create
   `agent_manifests/trse.json`" (`:47-73`), `default_params` at **`:66`** (`"window_size": 400,`) and
   **`:67`** (`"stride": 50,`). `trse_context` was not in the plan; it was added to the live manifest later
   (`agent_manifests/trse.json:21` at `5c0e8d2`). The audit already calls the two keys stale leftovers of
   v1.1: `docs/TRSE_STEP0_AUDIT_v1.md:260` (S4: "v1.15 replaced single-scale with fixed W200/W400/W800
   (`SPEC:154-158`)") and `:241` (D3). The multi-scale sizes and strides the script really uses are
   `trse_step0.py:110-114` (`SCALES`), confirmed by Beta (supplement `:3`).

   **Edit:** add a dated note under the plan's §2.B block (do not rewrite the 2026-03 plan):
   > **Retired 2026-11-28 (Step 0 repair, F1; Beta NO OBJECTION 2026-11-28; owner ruling 2026-11-28).**
   > `window_size` and `stride` are removed from `agent_manifests/trse.json` `default_params`. `trse_step0.py`
   > never accepted them (`parse_args`, strict); since v1.15 the windows and strides are the fixed
   > `SCALES` W200/S50, W400/S50, W800/S100 (`trse_step0.py:110-114`). Making them operator settings would
   > be new work, not a repair. `trse_context` is also removed from Step 0's manifest; Step 1 keeps its own
   > `trse_context` (`agent_manifests/window_optimizer.json:262`).

   Also at the same plan, `:14` ("freshness check — skips if `trse_context.json` newer than `daily3.json`"):
   add "superseded 2026-11-28: freshness is by `context_identity`, not mtime".

### Doc lines that will read wrong after landing (found by the search)

8. **`docs/PROJECT_FILE_CATALOG.md:860`** (step 0 row, `default_params` count **7**): becomes **4**
   (`lottery_data`, `output`, `k_clusters`, `recommended_window_size`).
9. **Docs that say Step 1 writes `confirmed_windows` into `trse_context.json`:**
   `docs/CHAPTER_10_AUTONOMOUS_AGENT_FRAMEWORK_v3.md:846-849`, `docs/CHAPTER_1_WINDOW_OPTIMIZER.md:1093`,
   `docs/COMPLETE_OPERATING_GUIDE_v2_0.md:142`. Each gets one line: since 2026-11-28 the entries go to
   `trse_context_confirmed_windows.json` beside the context (path from `trse_context_io.history_path_for`),
   same 50-entry cap, labelled as sieve-search configurations, nothing reads them. Session changelogs and
   audits (`SESSION_CHANGELOG_*`, `*_AUDIT*`) are history; leave them.
