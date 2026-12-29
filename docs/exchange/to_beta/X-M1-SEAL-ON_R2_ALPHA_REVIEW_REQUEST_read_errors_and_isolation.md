# X-M1-SEAL-ON R2: Alpha review request. CODE review before commit: a temporary read failure no longer makes a final wrong grade; linked folders refused; the setup record names both settings files (M1 items 52 and 53, ON)

## Prior record
**Searches by the lead** on main `e305c19`, 2026-12-28, scope `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/WATCHER_POLICIES_REFERENCE.md docs/exchange`, `grep -rlE`: the list of R1 (`grade_draw_time`; `create --real`; `samefile`; `STREAM_SETTINGS|stream_settings`; `made.up stream|_made_up_stream`). The builder's and the reader's own lists stand in their pages.

| Where | What | Label |
|---|---|---|
| `docs/exchange/from_beta/X-M1-SEAL-ON_R1_BETA_REVIEW.md` | Q3 LIVE (one failed folder lookup makes a final wrong refusal on a replay), Q2 THEORETICAL (a linked `configs`), finding 2 (the setup record), Q2's sentence on "a refusal writes nothing", Q4 SUGGESTION | ALREADY RECORDED; all but Q4 worked in |
| The owner, 2026-12-28, 9:17 PM | "Yes, approve the additional seal-time ON correction round, limited to Beta's identified defects. A temporary read failure must not produce an irreversible incorrect grading decision. Reuse existing recovery mechanisms and preserve the intended distinction between practice, replay and real streams. Complete the correction, independent read and appropriate verification overnight if resources permit. Do not expand the scope." | the order for this round |
| The owner, 2026-12-28, 6:33 PM | "Prepare the landing with the seal-time integrity switch ON." | the order for the package |
| `chapter_13_storage.py` `storage()`; `scripts/stage_release.py` `_isolated_file` | the way storage errors travel; item 6's rule for a file's place | ALREADY RECORDED; the first is used as it is, of the second the link half |

Nothing CHANGES A RULING. **Not searched:** other hosts, the private repository.

## Request
- **Review class: BEFORE COMMIT.** Base `9691f25ce190afaf4a60a8361cef4758ec5ded0d`; main has documents only behind it.
- **Under review:** `package_item52_53_on.diff`, sha256 `bf9a2d42d2b27bd9e8f467b577fa174e7b8c2b6725da3b85459b9b1ec8c5072a`. New since R1, about 23 program lines: `chapter_13_diagnostics.py` (`_made_up_stream`, `_same_folder`), `scripts/make_loop_workspace.py` (`stream_settings`, one line of `create`, the head's sentence), two test files. The switch, the check in `pool_contract.py` and the copy are as you read them.
- **Review clone:** `/mnt/scratch/beta_copies/item52-r5-20261228` (tree `4a435eadbe63d785c2fb90674b7ebd92052ab651`); the package beside it, `.diff`; your R1 form, `/mnt/scratch/beta_copies/item52-r4-20261228`; what is new alone, `/home/michael/tfm_inbox/vm/lead_20261224/s969_seal/delta_since_r1.diff`; logs, `/home/michael/tfm_inbox/vm/lead_20261224/s969_seal/logs/`.
- **Boundary:** main is for READING only (the owner's permanent rule, 2026-12-28, 7:56 PM): no program, test or probe is imported or run from main's folder or with main on the program path. For a comparison take the base commit in a scratch copy. Write nothing but your review file. Start every test with `env -u TFM_WATCHER_HALT_PATH -u TFM_WATCHER_HALT_LEGACY`. Made-up draws and folders only; no `create --real` against a real `configs/real_stream.json`, no `--loop` on a real folder, no training, no pipeline step, no card, no rig. `tests/test_hash_fields_b7_b9_b10_b11.py` only with `--only <gate>`.
- **Who did what, all Claude:** s968a built the round, `/home/michael/tfm_inbox/kr/s968a/docs/drafts/m1_seal_on_r2_s968a/`; s969a read it without having written it: BREAK 0, GAP 3, NIT 4, `/home/michael/tfm_inbox/kr/s969a/docs/drafts/m1_seal_on_r2_read_s969a/ATTACK_s969a.md`. The lead laid in its two-line correction and its two tests as it had tried them.

## What changed since R1
1. **Your Q3.** Each of the two folder lookups goes through `_same_folder`: a missing part, or a part that is no folder, frees nothing, as before; **any other error of the operating system goes up through the existing storage path**, before the grader. Nothing is written, nothing is freed, a later look grades. KE12 now has eight more cases: replay and nested practice, workspace and ledger folder, EIO and a refused permission; each stops, writes no line, and is then graded once.
2. **Your Q2.** A link in the place of `configs`, of either file, or something that is no plain file there, is refused by name (`STREAM_ISOLATION`) before anything is compared or written. s969a's correction: a second NAME of the same file (a hard link) is no fault here. Item 6's own rule refuses it, and one failed `unlink` after a good write would have stopped every later `create --real` until a person removed a `.part`. Nothing is ever written over a file there.
3. **Your finding 2.** The setup record names both files by path and sha256, beside `real` and `stream`, copied or found the same. In the source checkout itself nothing is copied or compared, and the record says how the two files stand there, an absent one as absent.
4. **Your sentence on Q2.** The head of the program says that the two files stay when a later step refuses.

## Questions
- **Q1.** Is there still an error of the operating system, at any place between the marker and the grade, that makes a final wrong decision, or that frees a real stream?
- **Q2.** Does a healthy practice, replay or real stream meet a new stop?
- **Q3.** Can `create --real` still write outside the stream's folder in a set-up that we would really have, or refuse an honest one?
- **Q4, the owner's question.** Does this package bring in a temporary limitation, a duplicate function or an unnecessary performance restriction?

## Limits
1. **Your Q4 is not in this round:** `create --real` still compares the whole policy file. The owner limited the round to the defects; your suggestion gets a row of its own in `docs/TODO_CONSOLIDATED.md`.
2. **A road that s969a found and that is left:** a practice stream whose path runs through a link that a person made inside the workspace is not told by its own marker as practice, and its late hit gets the final `ERROR_NOT_FROZEN`. Our programs make no such link. It was so in R1 too; it goes on the list beside the point above.
3. A loop of links or a name that is too long in the marker now stops the grading by an error at every look, until a person puts it right. Before, it freed nothing and graded by the check.
4. The two files are not laid down as one: a failure at the second leaves the first, whole, and the next try goes on.
5. The limits 1 and 3 to 6 of R1 hold. The landing starts nothing on real draws: `loop_real_mode` is off and `configs/real_stream.json` does not exist.

## Tests on exactly this package (processor only, made-up files; `h7_*` on VM101, the others on the Kamrui)
| File | Result |
|---|---|
| `h7_B10_ALL8ROLES` | 1 of 1 pass |
| `h7_B11` | 1 of 1 pass |
| `h7_B7` | 1 of 1 pass |
| `h7_B9` | 1 of 1 pass |
| `h7_B9_PATHS` | 1 of 1 pass |
| `h7_B9_SOURCE_KINDS` | 1 of 1 pass |
| `h7_ENC` | 1 of 1 pass |
| `test_b136_step5_all_families_failed` | 210 passed |
| `test_b161_sealed_write_back` | 52 passed |
| `test_b179_no_final_before_target` | 13 passed |
| `test_chapter13_storage_errors` | 180 passed |
| `test_create_real_stream_settings_s950a` | 16 passed |
| `test_loop_attribution` | 1 passed |
| `test_loop_real_cycle` | 178 passed |
| `test_loop_real_mode` | 83 passed |
| `test_practice_loop_item54` | 74 passed |
| `test_practice_random_control` | 34 passed |
| `test_practice_streams` | 33 of 33 pass |
| `test_proof_select` | 287 passed |
| `test_retrain_histories` | 257 passed |
| `test_stage_release_k3` | 18 of 18 pass (exit 1); its control KX0 is red on the base too |
| `test_stage_release_u3` | 335 passed |
| `test_watcher_loop_lane_a` | 41 of 41 gates pass |
| `test_watcher_trigger_approval` | 248 passed |

Red before, on your R1 form: the first of the eight KE12 cases (the gate stops at its first fault, so the other seven were not reached there) and the three setup tests (s968a's logs); the cut write on s968a's form (s969a's page). `h7_*`: `test_hash_fields_b7_b9_b10_b11`, one gate at a time.

## Logs, sha256
- `h7_B10_ALL8ROLES.log` `1f80aa730979df64195d10ce1d984d1f93739070c263f05c9f573456942b8b50`
- `h7_B11.log` `68052b64c6a7722f70cf345e3d0acb61992a80d5f520f0b893cfb103c5e03080`
- `h7_B7.log` `36bba2b8ee25e7a0097c05d16cc40f6613502c6d66ecd381b73f72454cc65158`
- `h7_B9.log` `56af91f5fe8ca10e0a3590b2ac0c09f2e2fc8b88d5c57b48ab73de6b8ead489d`
- `h7_B9_PATHS.log` `15533a3663dd371bbfea015780a838948bd1fbc2103a9b434f2105db7b451d40`
- `h7_B9_SOURCE_KINDS.log` `cdddb450afada50d083e4799299b1460adae333cb85607f8a2efe4ae283f1fe0`
- `h7_ENC.log` `70a665736c88eaccae398df2d3e868195347422caf9680fccbfcdda299474ab4`
- `test_b136_step5_all_families_failed.log` `df40c65b1159f67d5e20f31233411860e21648bdbcead5e9f328e9ffd1a02400`
- `test_b161_sealed_write_back.log` `fc1dd094bcfa9e874b71baa842e3a062a2b48f56522aaccf9d28eb73b0c6b77d`
- `test_b179_no_final_before_target.log` `e851debc8b543beaf9ac6316e74ff2aef3b6ff4cef100132edd3a7d3e85330d0`
- `test_chapter13_storage_errors.log` `c5a5967ff7d5cfab317c83d13260984a3241b3bd82ee6f446200b1121e15dbd6`
- `test_create_real_stream_settings_s950a.log` `cce6020453c3c9e6733e91b4c0678a2f82c0233b754a579ca4d7c3ecd6aa9d2b`
- `test_loop_attribution.log` `05fa141be9e43e5e5d86d7660700ec194dc4c8550ba862f8def081be835f8888`
- `test_loop_real_cycle.log` `5671cbfb611dc07478d3deffd50bc0623ae914b89414e5a00687b1482eeb6905`
- `test_loop_real_mode.log` `6a0dd2b0aa12202c8098724231b492302ab5c77646892476e8db2c9e2b2bc4f1`
- `test_practice_loop_item54.log` `678b607e4f07ed280511766d6b5a6d7cf1e1965bee29b33acc7efee24bd4d3a1`
- `test_practice_random_control.log` `ce9f6c64d154ae4910cf7d16803494fc75d83888b18c29d102fe56168834bf5e`
- `test_practice_streams.log` `ada96098702841e7d000b626003357bfaeb66a271f2bcec777e48a0083ea6b42`
- `test_proof_select.log` `97c215b58cbad41781bb1c36d2893ef2c379eb3be97954ec46d97355ae5c006d`
- `test_retrain_histories.log` `682d277b341b9463c16041d27d43e619c7ce05b0f6675b17f6766b2833049c32`
- `test_stage_release_k3.log` `d833bd3ea9b6adf6936f38ddf64d944a81fe11da56b47c0da97bb88e6c3159a4`
- `test_stage_release_u3.log` `b9f128f770fc195140957517af10bf15a92ec39ad74722c59029cd3e60b65906`
- `test_watcher_loop_lane_a.log` `a3c13e982f0a5027625ead1bce844e4b82355f0fd230b77bcdcb14ad011bf9ad`
- `test_watcher_trigger_approval.log` `bbfb472d8c4097542d759cc4913c8d6ec2968802ad66f7799d9bcc32bb9d43b4`

This package measures no hit rate.
