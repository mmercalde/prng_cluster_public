# B143 + B144: landing record

Lead (Team Alpha), 2026-12-22. Rows B143 and B144. Class: no Beta (owner 2026-12-19 8:27 AM), Claude attacks s451a, s467a, s478a, s488a. List `eb1505d4` and runner `6059c386` approved by the owner 2026-12-22 (10:05 AM block, B3 and B4). Nothing here measures hit rate.

**What ran.** NEW only, one local commit `9f21c2c` on main `2ae040c`: the 14 code and test paths of `package_s527a.diff`, the to-do edit, and one test row added in the staging (owner 10:06 AM: a child that exits 5, 200 or 254 keeps its code; three mutants killed). VM101: 81 of 81 files ended. Kamrui: the 12 files that start a Step 3 worker or a daemon, 12 of 12 ended. No GPU, no rig, no network.

**Every red was run again alone, in NEW and in plain `2ae040c`:**

| File | Alone, NEW | Alone, main | Meaning |
|---|---|---|---|
| `test_registry_ll_register` | 1 red | same 1 | red on main |
| `attack_s293a` | 1 red | same 1 | red on main |
| `attack_s299a` (old form) | 7 red | same 7 | red on main; the retargeted form is green |
| `test_grading_link` | G61 red | same | red on main |
| `test_loop_entry_replay` | 2 red | same 2 | red on main; a third red in the full run came from files running beside it |
| `test_pwc_backup_stage3` | 21 red | same 21 | red on main |
| `test_s172_d6_2_checkpoint_reconciliation` | 2 red | same 2 | red on main |
| `test_s172_admission_binding` | 9 red | same 9 | red on main |
| `test_s172_run4_routing_patch` | 25 of 26 | same | red on main |
| `test_seed_domain_cursor_amendment` | 1 red | same 1 | red on main |
| `test_step0_trse_repair` | green | green | red in the full run only (load) |
| `test_c13_audit_result_g` | green | green | needs `G_BASE_ROOT` (an archive of `2eb65de`); the runner line does not set it. Lead's miss: the next list sets it |
| `test_item4_step2_reach` (Kamrui) | 2 red | same 2 | red on main |
| `test_item4c_history_binding` (Kamrui) | 3 red in the proof clone, **2 red in a fresh clone of the same commit** | same 2 | red on main (`G0.step5_off_identical`, `G2.compare_children_get_step3_binding`); the third was the "no .py file under data" check, as in item 4b below |
| `test_item4b_input_binding` (Kamrui) | 1 red in the proof clone, **green in a fresh clone of the same commit (34 of 34)** | green | its check "no .py file under data" found 1,113 files that `test_why_report_auto` had written there during the proof. Not the package |

**No red belongs to the package.** Main moved to `f74f1af` during the proof; only files under `docs/exchange/` changed.

**Lands by hand:** `agents/watcher_agent.py` is on the hand-landed list (`scripts/owner_land.py:86`), so the whole package is one hand commit.

**Limits by name:** G2, A1, L1, L2, F6, F7 (READY_s527a, "Limits"). After this landing: B119 is refitted on it, then B137.

Removed at landing, after the byte check: `~/tfm_worktrees/{b143-land-20261222,ppproof-b143-20261222}`, `~/ppproof-b143-20261222` on the Kamrui, `~/s527a_scratch`, the inbox copies of s527a and of the B143 rounds.
