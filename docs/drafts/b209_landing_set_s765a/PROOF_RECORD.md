# B209: proof record (finisher, 2026-12-24)

**Package:** `package_b209_land.diff` in this folder (sha256 `2158f3d3111a0a49cb3c91c736ebebafb8cd051f6d54fdbd8057f11d6a6b446e`; the set's READY gives a wrong ending, c56985, in its short form: that is the ending of the module's own sum), five files, the bytes the second attack (l062a) read. `landing_paths.txt` names `16b1e35` as its base; nothing that landed since touches these five paths. The to-do edit was carried to main's head by row (B205, B206, B209 and the top line, in the set's words); the hash filled in for earlier rows is the finisher's.

**What it does:** `append_owner_notice` and `read_owner_notices` report memory and stack errors as the one fixed write failure, and a failed append leaves a notice in the file at most once. No program calls the module yet. U4, which lands later, is the first caller.

**The limit asked for by name:** if a caller sets its own time limit and that raises a `RuntimeError` or `TypeError` while the module looks at a path or makes a folder, the caller sees `NOTICE_WRITE_FAILED` and not its own error. No notice is lost or doubled. All other limits: `READY_b209_land.md`, "Stated limits".

**Tests:** VM101, 2026-12-24, 10:44 to 10:58 AM, main `36c0a3b` with this package and the to-do edit, one file at a time, 8 GB cap, no GPU, `ssh` and `scp` refused: the 27 files of `PROOF_LIST_b209.md`. 26 green, among them the four of the module (23 passed; 18 passed and 1 expected failure; 19 passed and 2 expected failures; 11 passed with 143 subtests). One red, `test_registry_ll_register`, with the same failure text on main without the package. This is the first run of the package on a main after `6f70b93`.

The three expected failures F9, A2 and A4 are pinned limits, the same on main and with the package (`PROOF_LIST_b209.md`).
