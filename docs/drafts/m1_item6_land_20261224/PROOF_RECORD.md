# M1 item 6: proof record (finisher, 2026-12-24)

**Package:** `scripts/stage_release.py` (sha256 `bd5c1ace...`) and the new `tests/test_stage_release_u3.py` (`02b24cf6...`), the bytes the non-author read (l054a). `READY_lh06.md` names `c7f34e3` as its base; the two files and those they import did not change on main between that and this landing.

**What it gives:** a Python caller can ask whether the real published version is sound and whether a staged candidate waits. Nothing is written. Real `--stage` and `--release` stay refused in every form tried. The practice writers are main's text.

**Tests:**
- **SER8 (launcher),** 2026-12-24, 9:56 to 10:10 AM, main `6f70b93` + M1 item 20 + this package (tree `07bae766618b9464c2e91c13cf5ec7955365304e`; the two share no file), 66 files, one at a time, 6 GB cap: every file that names `stage_release` or `outcome_known_backfill` (which imports it), the new test and the core list. All green but `test_registry_ll_register` (the same text on main) and `test_s172_phase4_coordinator` (Gate 22 alone, the uncommitted files). Three files needed an argument or a second clone and were green then. Two relay tests on that list belong to item 20 and were not run.
- **VM101,** on B137's landing `16b1e35` + both packages (tree `7e3e464c13ab8867f497fccda8052124a5415b3a`): `test_step23_auto_proof` 21 passed, `test_ll6_inference_bundle` 16 of 16, `test_grading_link` one failure (G61), the message word for word as on main.
- **Kamrui (reader l054a):** `tests/test_stage_release_u3.py` 41 passed, `tests/test_stage_release_k3.py` 13 passed, 541 of 541 `--real` calls answered as before the cut.

**Stated limits, in the reader's words (`ATTACK_l054a.md`):**
1. The refusal of a binding without `--real` works in every run made, but no test in the suite holds it.
2. The suite also does not hold the real record count check, the hard-link and link refusals, the scan of other version files, the catch-all for odd errors, and two details of the practice reader.
3. Practice runs have no protection against links into a real root, exactly as on main today.
4. A backup made by hard links, or a leftover second link to a version file, makes status refuse a sound version.
5. A refusal says that something is wrong, not what or where.
6. Status cannot tell a draw left out by mistake from a cancelled draw.
7. The answer describes the moment of reading, and a remade or swapped folder is not always noticed.
8. Status can only be asked from Python, and no program asks yet.
9. The older `candidate_status` function still returns the full name of an unreleased candidate.

The probes and outputs the two reports name, and `delta_since_lg06.diff`, are not in this folder: they were not landed.
