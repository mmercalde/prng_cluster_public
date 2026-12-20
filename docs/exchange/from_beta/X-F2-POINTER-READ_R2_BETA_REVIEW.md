# X-F2-POINTER-READ · R2 · Beta before-commit review · 2026-12-19

## Prior record

I ran `rg -n -i 'lists no searches|searches the author ran|X-F2-POINTER-READ' docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/` and checked the intake rules and R1 references.

- **ALREADY RECORDED** — `AGENTS.md:58–65` and `CLAUDE.md:95–114` govern intake. The same rule applied to an R2 citing earlier records in `docs/exchange/from_beta/X-DISCOVERY-BOUNDARY_R2_BETA_REVIEW.md:48`.
- **NEW** — R2 intake result below. **CHANGES A RULING** — none.

I did not search other hosts, SER8 archives, the private repository or live data. I checked local records, Git state and file hashes. I did not review the code or run tests.

## Read state

Review clone `/home/michael/tfm_worktrees/f2-beta-r2-20261219` at base `8c9d9176441dad1de945a2ac3bce0d0266f045af`, initial `git status --porcelain`

```text
 M miner/dataset_authority.py
?? docs/drafts/f2_pointer_read_20261219/
?? tests/attack_s433a/
?? tests/attack_s440a/
?? tests/test_f2_pointer_read_once.py
?? tests/test_f2_r1_beside_pointer.py
?? tests/test_f2_r2_check_error.py
?? tests/test_f2_r3_lookup.py
```

Main at `b8a6dd4e7520ac2e87a2aa65045ba6b0d33afdeb`, initial `git status --porcelain`

```text
?? docs/exchange/to_beta/X-F2-POINTER-READ_R2_ALPHA_REVIEW_REQUEST_round3_fixes.md
```

## Positions

| Question | Position | Severity |
|---|---|---|
| Q1 · Named-file lookup | NEEDS EVIDENCE | — |
| Q2 · Beside-pointer lookup | NEEDS EVIDENCE | — |
| Q3 · Absence and lookup errors | NEEDS EVIDENCE | — |
| Q4 · Case 1 exception class | NEEDS EVIDENCE | — |
| Q5 · Byte identity, gate (e) and open count | NEEDS EVIDENCE | — |
| Q6 · Strict containment scope | NEEDS EVIDENCE | — |
| Q7 · Case 1 certifying path | NEEDS EVIDENCE | — |

**Q1–Q7.** The [R2 prior record](../to_beta/X-F2-POINTER-READ_R2_ALPHA_REVIEW_REQUEST_round3_fixes.md#L3-L14) lists sources and exclusions but omits Alpha’s search commands and scope, so `AGENTS.md:64–65` requires stopping before substantive review.
