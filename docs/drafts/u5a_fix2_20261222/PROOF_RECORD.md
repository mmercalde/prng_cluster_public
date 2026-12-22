# U5a (verifier's fixed output): landing proof record (lead, 2026-12-22)

Nothing here measures hit rate.

**Package:** `package_s537a.diff` (Gemini build g908a; Claude attacks s520a; fix rounds s522a, s537a; Beta R1 on thread X-U5A-VERIFIER-OUTPUT, one LIVE in a test, fixed in s537a, tests and text only; verifier unchanged since Beta read it, `4ad750fc`).

**Proof, approved by the owner 2026-12-22 11:42 AM (11:50 AM block; machine rule changed by the 1:40 PM block):** list `PROOF_LIST_U5a.md` (`a1f6c8e8`), runner `run_u5a_proof.sh` (`836019b0`), unchanged. VM101, fresh clone, NEW only, 1:35 to 1:56 PM (paused 1:41 to 1:50 PM for the K3 landing), base `83751cb`, NEW `09c478b3fee3`: 26 of 26 lines ended, 2 not zero.

| Not zero | In NEW | Alone in both trees |
|---|---|---|
| `tests/test_registry_ll_register.py` | 1 failed, 8 passed | NEW 1 failed, main 5de7056 1 failed, same name (tests/test_registry_ll_register.py::test_ll_argv_behaviour) |
| `scripts/todo_landing_check.py` | C2 on lines 395, 396 (rows B143, B144 said "this commit" on `83751cb`) | fixed on main by the K3 + B189 landing `5de7056`; run again in the landing staging: todo landing check: pass against base HEAD (after the lead filled 5de7056 into rows B189 and B198, which main still showed as 'this commit') |

Main moved `83751cb` to `5de7056` (K3 + B189: `scripts/stage_release.py`, four test files, the to-do file) after the proof started. No file of the U5a list names a path K3 changed except the to-do check, which was run again. The three code and test files in the staging are byte-equal to the proved tree.

**Limits:** as in `READY_U5a.md` (same folder). Proof folder `~/tfm_worktrees/ppproof-u5a-20261222` and this staging are removed after the landing's byte check.
