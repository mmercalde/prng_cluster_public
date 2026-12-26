# REPORT s837a: item 8 part A, its landing set (documents only)

## Prior record

**Searches run** at `e08f9ba` (first command: `e08f9ba`): the two greps and the rows named in `READY_i8a_land.md`, "Prior record"; `git grep -lF` over HEAD for each host, path and setting name in the inputs; `git grep -nE 'withdrawn|pending_root' HEAD -- '*.py'`; item 54's landing set; `scripts/owner_land.py:70-120`; `scripts/gate12_parity_gate.py:170-190`.

| Item | Label |
|---|---|
| The change, its reviews, G1 | ALREADY RECORDED (inputs) |
| The backup waits instead of skipping files | CHANGES A RULING, by the owner himself, 2026-12-24 6:51 PM (B139) |
| The test file is red in an ordinary checkout | ALREADY RECORDED in part (Gemini R1, finding 6); that all 18 fail: NEW |
| The given ledger line does not apply on `e08f9ba` | NEW |

**Not searched:** VM101, `logs/`, the private repository, SER8, the Kamrui. The installation time and the sum `2e4d00ed44a5` are the brief's; I checked neither.

## Done

`sha256sum -c --quiet SHA256SUMS_lead`: exit 0. `todo_edit.diff` and `ledger_edit.diff` apply on a fresh `git archive HEAD` tree (`--check -v --whitespace=error-all`, no offset, no fuzz). The seven copied inputs in `tests/`, `exchange/` and `records/` are byte for byte the given ones. No test and no program of the repository was run. Both temporary trees are removed. No `HAND_LANDING_i8a.md`: none of the 18 paths is on the hand list.

## Private details: 0 found

Searched by pattern (addresses, mail, tokens, web addresses, remotes, host and home names) in every file that lands. The two small diffs, the change, the install program, the test file, the attack, the read and the request were also read in full; Gemini's review was read in large part, the rest by pattern only. What looks like one and is not:

- `192.0.2.10`: the made-up address (`ATTACK_l153a.md:30`, request `:46`).
- `zeus-ubuntu-vm`, `/home/michael/...`, the lead's inbox path (`item8a_backup.sh:7-11`; the last also in one file on main), `/mnt/scratch/`, `/usr/local/bin/cluster_notify.sh` (test file `:114-115`), `~/miner_staging` (diff `:226`), `~/.config/tfm_state_backup.conf` (review `:111`): all on main already.
- **New to main, names of settings without their values:** `COPY1_DEST` (`ATTACK_l153a.md:30`), `BACKUP_REMOTE_URL` (review `:58`). I left them.

No masked line is proposed. Row C18, on main since earlier, names the private repository; this set does not repeat it.

## The test file in an ordinary checkout: red

By reading. Pytest collects 18 tests. Each calls `run_backup`, which needs `OPTIONS` (`:113`, `:380`, `:440`), and `OPTIONS` is set only when the file is run as a program (`:457-461`). So all 18 fail with a `NameError` before any backup runs. As a program without the script's path it stops with a usage line, exit 2. The default `--baseline` (`:460`) is not in the repository either, so that option must be given.

**Smallest change, not made and not run,** three lines: after `:19`

    OPTIONS = None

and as the first lines of `setUp` (`:79`)

    if OPTIONS is None:
        self.skipTest("the backup script is not in this repository; run this file with SCRIPT --baseline INSTALLED_COPY")

With a script given nothing changes. If taken, the test file's sum changes in `landing_paths.txt` and `SHA256SUMS`.

## Blocked, and one slip of mine

- **Refused:** one combined command that searched the test tree for files reading the to-do or the Gemini ledger (the excluded files were left out by name). Not tried again. Group C of `PROOF_LIST_i8a.md` is item 54's recorded list instead, so a newer file could be missing.
- **My slip:** two earlier searches ran over all of `tests/` without leaving out the files the brief says not to open or grep: the `ITEM8A|...` grep and the `withdrawn|pending_root` grep. So the relay's two test files were searched by them. None of their lines was shown, and I opened neither.

## For the lead

1. Take the three lines above, or land a file that is red under plain pytest.
2. Fill `@DATE@` and `@HASH@` in `todo_edit.diff` (twice each).
3. Gemini's clock point (Q2, defect 3) is not named as closed in any file I was given; the READY states it as a limit.
4. Row B139 stays open for G1 and parts (4) to (7).

Nothing here measures hit rate.
