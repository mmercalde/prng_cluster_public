## Prior record
- Searches: `/bin/grep -n -E 'Run 3|U-38|B10 |B32 |B77 |B109|B110|B111|B116|B118|B121|progress JSON|Brought current'` and `/bin/grep -n -o -i -E '.{90}(step1_trial_history|boot-proxmox|eleven|preserv).{90}'` on `docs/TODO_CONSOLIDATED.md` at `04e43ba`; `/bin/grep -l -E -i` for `step1_trial_history`, `forward_survivors`, `U-38`, `seed_end_exclusive`, `not empty`, `preserv`, `eleven`, `tree_count`, `boot-proxmox`, `root key`, `expanded vision` over `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md` and `docs/exchange/`; `/bin/grep -rn 'U-38' docs`; the 2026-12-08 ruling files `OWNER_RULING_run3_series_20261208.txt`, `OWNER_RULING_step5_experiments_preservation_20261208.txt`, `OWNER_RULING_gdrive_backup_b77_20261208.txt` and `TODO_ROWS_PENDING_20261208.md` in `logs/e2e_session/` (main checkout), read whole; line 8 of `OWNER_RULING_owner_questions_batch2_20261207.txt`.
- Found: §0 rows "Step 0-6 test pass" and "Run 3 (Step 1 progress JSON)"; B10, B32, B77, B109, B110, B111, B116, B118, B121; U-38 only as a runbook unknown (`docs/drafts/item7_v1/RUNBOOK_STEP0_6_THREE_RUNS_20261203.md:1531`, `RUN3_RUNBOOK_20261208.md:315,488,727`); no row for trial-history counts, the P10 range, the staging folder rule, the preservation, or the stale boot/root text.
- Labels: B122-B127 `NEW`; every note `ALREADY RECORDED` (the row it is on); B77 note `ALREADY RECORDED` (pending note and its ruling file). Nothing `CHANGES A RULING`; the exemption of the eleven from routine cleanup is the owner's own 14:32 ruling.
- Not searched: the Proxmox hosts, ser8 archives, the private repository, project files not in the repository.

Task s153a, documents only, base `04e43ba` (`git log -1` checked). Nothing committed, pushed or launched. No GPU, rigs, ssh or network used.

## Files (8) - sha256, source
| Path | sha256 | Source |
|---|---|---|
| docs/TODO_CONSOLIDATED.md | `2d43535ccdf1…6908` | main `04e43ba` (`6c270807…221c`) edited here |
| docs/RUNBOOK_NETCONSOLE_REARM.md | `6e47a9737b60…5bc6` | main `04e43ba` (`f4574329…858b`) edited here (`:24`, `:57-61`) |
| docs/RIG_POWER_CONTROL_TUYA_REFERENCE.md | `e2cb031051aa…d39e` | main `04e43ba` (`d5891299…422a`) edited here (rule 5, `:74`) |
| docs/drafts/run3_v1/RUN3_SERIES_RESULT_20261208.md | `090afb15530a…b8ec` | written here |
| docs/drafts/step5_replicates_20261208/STEP5_REPLICATES_RESULT_20261208.md | `b0705a118ded…0cba` | written here; its `summary.txt` block `cmp`-identical to `/mnt/scratch/step5_replicates_20261208/logs/summary.txt` (`5c8962df…3c5d`) |
| docs/research/console/BETA_NOTE_CONSOLE_VISION_AND_STEP5_FOLLOWUP_20261208.md | `e3e83a9904ef…6577` | byte copy, `~/tfm_inbox/land10_inputs_20261208/` (`cmp` equal; hash = the owner's attachment per the lead) |
| docs/research/console/BETA_NOTE_STEP5_REPLICATE_FINDINGS_20261208.md | `9a51ff340b7a…3bce` | byte copy, same folder (`cmp` equal) |
| docs/drafts/land10_20261208/LAND10_STAGE.md | (this file) | written here |

Privacy check (grep of the new files and of the added diff lines for keys, tokens, secrets, passwords, client ids, private-key headers, URLs, e-mail domains, `/Users/`, `/root/`, and IPv4 addresses other than 192.168/127, then the hits read): no keys, tokens, secrets or public addresses. One hit: the B77 row's existing words "picks the password" (no password in it). The B77 note does not carry the OAuth client name. Found: `/home/michael/...` TFM paths (run folders `run06r3_*`, `run06r2c_*`, launch scripts, `/mnt/scratch/step5_*`, the inbox folder) and LAN addresses `192.168.3.x`, as in Land 9. Nothing left out for privacy.

## To-do changes (row by row)
- Currency line "Brought current 2026-12-08 (Land 10) at `04e43ba`" added above the Land 9 one.
- Notes (columns unchanged): §0 Step 0-6 (Run 3 series ran; closing is the owner's call); §0 Run 3 progress JSON (as run: `study_completed_trials` has its own field); B10 (replicates done; same-split comparison belongs here per Beta; not authorized); B32 (D1-D7 now due back to the owner); B77 (pending note: set up, upload running; lead-reported pass 3); B109 (0 candidates in runs 2-3 but the cumulative generation kept 12,424, no halt); B110 (O1 s150a/s151a status, lead-reported); B111 (Beta vision extends it, row B126); B116 (37 constant re-verified; CatBoost as built); B118 (Run 3 done, (c) can be placed); B121 (Run 3 XGBoost sidecar also lacks `final_fit_settings`).
- New rows: B122 Step 1 trial-history counts 0 on the miner path (NONE); B123 U-38 measured, open reading "do Steps 2-6 read the window fields" (NONE); B124 runbook corrections: P10 seed range, one empty staging folder per run, stale root text in the three-run runbook P03 and readiness row 10 (NONE); B125 preservation of the eleven Step 5 experiments, NOT DONE (NONE); B126 Beta console vision recorded, no build-order change (NONE); B127 stale text in `CLAUDE.md` §3 and the fact file §6/`:965`, owner item (HAND).
- Pending notes of `TODO_ROWS_PENDING_20261208.md`: all but two were applied in Land 9 (checked by grep: B118-B121, B110, B112/B113 `pvestatd`, B115, B10, Run 3 rows, hashes). Applied now: B77 note; the stale-text item as B124 (drafts), B127 (owner documents) and the two doc corrections below.
- Stale lines corrected with a dated note naming the measurement: `docs/RUNBOOK_NETCONSOLE_REARM.md` `:24` (root key auth works, 14:14), `:57-61` (no `boot-proxmox`; root ssh from VM101); `docs/RIG_POWER_CONTROL_TUYA_REFERENCE.md` rule 5. Rule 3 there still says "`sudo -n poweroff` on the Ubuntu address"; not touched (owner question 3).

| Section | Old | New |
|---|---|---|
| 0 | NONE 23, DONE 27, rows 58 | unchanged |
| 0b (B) | HAND 4, NONE 57, rows 122 | HAND 5, NONE 62, rows 128 |
| Total | Open 289 (HAND 16, NONE 123), PARKED 10, DONE 97, rows 410 | Open 295 (HAND 17, NONE 128), PARKED 10, DONE 97, rows 416 |
Delta recount from the Land 9 table, not a re-audit; table rows of §0, 0b(A), 0b(B), 0b(C) recounted by script: 58, 25, 128, 79.

## Checks
`python3 scripts/todo_landing_check.py` → "todo landing check: pass against base HEAD", rc 0.
`git status --short`: ` M docs/RIG_POWER_CONTROL_TUYA_REFERENCE.md`, ` M docs/RUNBOOK_NETCONSOLE_REARM.md`, ` M docs/TODO_CONSOLIDATED.md`; `??` the two result drafts, the two `docs/research/console/BETA_NOTE_*` copies, and `docs/drafts/land10_20261208/`.

## Owner: the land (one commit, both remotes)
Stage name first: `ln -s /home/michael/.local/state/api-agents/worktrees/20261208-154226-s153a /home/michael/tfm_worktrees/land10stage`
```
ssh -t michael@192.168.3.177 'cd /home/michael/distributed_prng_analysis && python3 scripts/owner_land.py --worktree land10stage \
  docs/TODO_CONSOLIDATED.md docs/RUNBOOK_NETCONSOLE_REARM.md docs/RIG_POWER_CONTROL_TUYA_REFERENCE.md \
  docs/drafts/run3_v1/RUN3_SERIES_RESULT_20261208.md \
  docs/drafts/step5_replicates_20261208/STEP5_REPLICATES_RESULT_20261208.md \
  docs/research/console/BETA_NOTE_CONSOLE_VISION_AND_STEP5_FOLLOWUP_20261208.md \
  docs/research/console/BETA_NOTE_STEP5_REPLICATE_FINDINGS_20261208.md \
  docs/drafts/land10_20261208/LAND10_STAGE.md \
  -m "Land 10: documents - Run 3 series result, Step 5 replicate result, Beta console notes, master to-do (B122-B127, Run 3 notes), netconsole and rig-power runbook corrections"'
```
8 paths, `git add -- <path>` each. If it exits 6 (committed, a push failed): `git push origin main && git push public main`.

## Owner questions
1. Does the Run 3 series close the §0 row "Step 0-6 test pass under WATCHER on real data" (PIPELINE COMPLETE, one frozen pass, not gradeable on this cut)? Left open.
2. B109: should the "too few survivors" check count a run's own new candidates (0 in runs 2 and 3) or the cumulative generation (12,424)?
3. `docs/RIG_POWER_CONTROL_TUYA_REFERENCE.md` rule 3 and `CLAUDE.md` §3 still describe Ubuntu addresses as the default; B127 holds the owner documents. Correct rule 3 in the next landing too?
4. The owner's 2026-11-28 words on "rigs boot Proxmox" have no ruling file found (`/bin/grep -i proxmox` over `logs/e2e_session/OWNER_RULING_*2026112*`); cited as lead-reported. Record them?

## Lead addendum, 2026-12-08 16:00 PST: Observation Console O1 added to this landing

Owner 15:46, verbatim: 'The console code needs to be in this land also.' The agent s153a had already been launched without it, so the lead added it to this stage by hand.

- Source: worktree `20261208-111413-s151a` (s150a fixes plus s151a proof repoints), copied with `cp -a`; `__pycache__` removed.
- 51 files copied, 21 left out because the repository ignores them (`git check-ignore`: the `*.log` files in `docs/drafts/console_v1/`). 30 files land. The SYNTHETIC fixtures are tracked on purpose (`observation_console/fixtures/.gitignore`: `!*.json`).
- Check, once, on the staged bytes: `python3 -m unittest tests.test_observation_console_o1` -> Ran 57 tests, OK, rc 0; `python3 tests/test_observation_console_o1.py` -> Ran 57 tests, OK, rc 0 (logs `/tmp/land10_console_suite_module.log`, `_script.log`). No full-list proof (owner 10:27 rule: do not repeat finished tests).
- Review class: dashboard and tools are reviewed by Beta after commit (owner ruling 2, 2026-11-11); the courtesy Beta look is owed after this commit.
- To-do: the B110 note now says the O1 code is in this commit; counts unchanged. `docs/TODO_CONSOLIDATED.md` sha256 after this edit: `f8fb2238308c0aa6224955e3d9cc026bc53e53772387fde389a4e46a85bed44d` (replaces the value in the table above).

| Console path | sha256 |
|---|---|
| docs/drafts/console_v1/O0_RECONCILIATION_20261130.md | `1f48692611ea96bbc72a041b1564af2262fa81bc342350b35c9884db3187b39c` |
| docs/drafts/console_v1/O1_ATTACK_s140a_20261208.md | `86001d4add5a023e7d7536b5d56d7f123b9f293f926d461ea548b7fa25f54442` |
| docs/drafts/console_v1/O1_ATTACK_s148x_20261208.md | `79bb63fe8eba43578470d24d3d10d532b0fad1df07c585e86c529134b788d4f3` |
| docs/drafts/console_v1/O1_BUILD_REPORT_20261208.md | `8037edc2e02533272ab2383f173032a4b3b11598b2c7da4f6220027a934150f5` |
| docs/drafts/console_v1/s141a_red_green.py | `9b66b7d7eea9de931c7a7f10b62781d40849287d71ac623ae5cd5b9116048e71` |
| docs/drafts/console_v1/s144a_red_green.py | `64bcaa48735876be76cfb996a5db11b583288a311b74de12b79863cba58569b3` |
| docs/drafts/console_v1/s145a_q1_dark.png | `a80b1eabbc33b19553b2bfc6a9e10c810dd2df81a291400a85c77f23984ea10f` |
| docs/drafts/console_v1/s145a_q1_light.png | `b75902c3b3013bd905b6c2e0121c03c29de15da7c17c400d1acfde4d24b3875e` |
| docs/drafts/console_v1/s145a_red_green.py | `0dd9e0fc5d8124f2c66a06131ecc85821c730b0552c75ef4790ad74e009a88b3` |
| docs/drafts/console_v1/s148x_attack.py | `abb080f1153a216384a7fe7c32f76e857a8f3539e441229fc918893159862e51` |
| docs/drafts/console_v1/s148x_contrast.py | `a8007ef3d380fba85f84d0724174d3c0e2c4a11aca5a3e3f3f52a80890591f2f` |
| docs/drafts/console_v1/s148x_mutations.py | `69957f6d28a8c6c7967a1941a5c55be3c874a14b67fea74f44c49a2bd51e6cb0` |
| docs/drafts/console_v1/s150a_red_green.py | `525e36e21b2d907e72ea11386bfda2bc946acf8110a9278df402d7341e7943f2` |
| observation_console/fixtures/.gitignore | `bbabc130593b2712304ba8b1705f457e91f4b8f091bebd52ad67a0297aeea71a` |
| observation_console/fixtures/SYNTHETIC_chapter13_cycle_history.jsonl | `d4e3bb2ce3af27405ecc1a2b2dfe3f8b275818e2ca1d0eb78a01f5a9b28ba4f3` |
| observation_console/fixtures/SYNTHETIC_copy_manifest.json | `7cf7d26541dc0b9a7a05f7ffbafb38ef0ae416c235c3695bf1427555a9e9a3a3` |
| observation_console/fixtures/SYNTHETIC_event_timeline.jsonl | `e5341a78303ebaf6de5e9c6fd05ee440247fdaa8f189308a82e091df8a88bdec` |
| observation_console/fixtures/SYNTHETIC_q1_pool_aggregates.json | `bde3df08324ae39ac4964fb3df108113bc6d4381384b64d71ecf13a400f35605` |
| observation_console/fixtures/SYNTHETIC_q2_model_diagnostics.json | `b6e649224c2ee196bbde103076bade6a784b51162f5440160a53d38083288047` |
| observation_console/fixtures/SYNTHETIC_q3_selfplay_episodes.json | `defc1806f315db5dc8ddc55f6624710f8d8798fcad36129b0d3e421535c616f1` |
| observation_console/fixtures/SYNTHETIC_q4_walkforward.json | `fb0aae9d9abb69870bfe925b9dd635562c0430c014e603d7af363b65fa0191ee` |
| observation_console/fixtures/SYNTHETIC_rig_gpu_recorder.jsonl | `206d212816dc0c2c249f59282fffe31005e83d10565999cde90680d7b29aa1ef` |
| observation_console/make_fixtures.py | `e51546cdbff6b89ba67caddd4e33200876b0fd13ab6c21e57753e8755b17ac7b` |
| observation_console/serve.py | `114ef14d09e523004739b3bc6c64779bb513d9500e8eef4dad033687d5eae999` |
| observation_console/static/app.js | `52ba1ccefcc37134c80504215117b32224bbf9f71b5e6dbbbac67207f20fdc06` |
| observation_console/static/index.html | `5f9eb4983bda57bd27519a1d09b16623ffead2dbb61575385c95895fa4af1fea` |
| observation_console/static/style.css | `53ed2a33a6d6ad534b57275ab6e6d406f0ac6c6e7cd0a61c0f3817243439ccbb` |
| observation_console/static/training.html | `8cc6e04477cf85d699a030096ff7b5f4f0fa5b946ca45710461bb0d3d8674b34` |
| tests/__init__.py | `1a698d13ba4d55e50342e0da339f9b47736668415b0d9e2e26fe33afd54179d7` |
| tests/test_observation_console_o1.py | `d7abf8ba3a76ce29a8446a0ad485257a6466474cb928f75cf1643afb6cdb2f94` |

The land command above is replaced by `/home/michael/tfm_inbox/land10_command.sh` (the same 8 paths plus these 30; message: "Land 10: Observation Console O1 (code, tests, proofs) and documents - Run 3 series result, Step 5 replicate result, Beta console notes, master to-do (B122-B127, Run 3 notes), netconsole and rig-power runbook corrections").

Correction 16:07: `owner_land.py` refused the first attempt (UNCHANGED: `docs/drafts/console_v1/O0_RECONCILIATION_20261130.md` is already on main with the same bytes). That path is removed from the command file: 29 console files and 37 files in all land. The B110 note says 29. `docs/TODO_CONSOLIDATED.md` sha256 after this edit: `68225dc4ac591268d71390c4fd66c5046542b40da030b5643173bad03445e737`.
