# FRESH COPY s252a: the B109 package plus the extra test file, run in a fresh copy (2026-12-11)

**Result: every run is green at `176137a`.** With the package and the extra test file: `tests/test_why_report_flags.py` 32 passed, its mutant suite 25 of 25, `tests/test_watcher_b109_loopback.py` 219 passed. The loop-back switch ships off.

Owner ruling, 2026-12-11 07:10: "B109: yes, land with the extra test file and state it in the record. Before the land, run that test file and the suite it registers into, in a fresh copy, and record the result. No need to rerun the full 2.5-hour proof. The switch stays off."

**The extra test file, `tests/test_why_report_flags.py`, is outside the bytes Team Beta reviewed.** Beta has not seen it. The four package files are the bytes in `PACKAGE_B109_FINAL.md`.

Nothing here measures hit rate.

## Prior record

**Searches:** `grep -rln "B109"` over `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*` (which covers `docs/TB_RULING_REQUEST_*`), `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange`; `grep -rn "why_flags_mutants\|test_why_report_flags"` over the repository's code and documents. Hits were read as matching lines, not as whole documents.

| Item | Label |
|---|---|
| The B109 package, its tests and its limits | ALREADY RECORDED: `PACKAGE_B109_FINAL.md` |
| Beta's review: no LIVE objection to landing with the mode off; the switch-on objections need closing before activation | ALREADY RECORDED: `docs/exchange/from_beta/X-B109-LIMITS_R1_BETA_REVIEW.md:27-38` |
| Why the extra test file is needed, and its mutants | ALREADY RECORDED: `FIX_s241a.md` |
| The runs below, at `176137a` | NEW |

**Not searched:** the host, ser8, the private repository, project files outside the repository. The full proof (s234a) was not opened; what is known of it here comes from `FIX_s241a.md`.

## The two copies

Two new clones of the repository at `176137a120d69cf6cd955c3ad1c4720b64ee595c`. BASE was left untouched. NEW received:

- from the staging folder `~/tfm_worktrees/b109-20261210`: the four package files and this documents folder;
- from the s241a worktree: `tests/test_why_report_flags.py` and `FIX_s241a.md`.

`FIX_s241a.md` says the test needs `watcher_agent_s216a.diff`. It was already in the staging documents folder, with the hash the test asks for.

## Results

| Run | BASE | NEW |
|---|---|---|
| `tests/test_why_report_flags.py` | 32 passed (the version now on main) | 32 passed (the new version) |
| `tests/why_flags_mutants.py` | 25 of 25 | 25 of 25 |
| `tests/test_watcher_b109_loopback.py` | not on main | 219 passed; a second run, 219 passed |

"25 of 25" is one unmutated pass plus 24 killed mutants. Every listed run ended with no failure. The runs took place between 07:12:34 and 07:17:27 PST on 2026-12-11.

Times:

```
BASE_flags: start 2026-12-11 07:12:34 PST;32 passed, 4 warnings in 1.59s;exit status 0;end 2026-12-11 07:12:36 PST
NEW_flags: start 2026-12-11 07:12:34 PST;32 passed, 4 warnings in 1.73s;exit status 0;end 2026-12-11 07:12:36 PST
NEW_mutants: start 2026-12-11 07:12:39 PST;25/25 ok (clean pass + mutants killed);exit status 0;end 2026-12-11 07:13:03 PST
BASE_mutants: start 2026-12-11 07:13:03 PST;25/25 ok (clean pass + mutants killed);exit status 0;end 2026-12-11 07:13:27 PST
NEW_loopback: start 2026-12-11 07:13:27 PST;219 passed, 4 warnings in 82.83s (0:01:22);exit status 0;end 2026-12-11 07:15:39 PST
NEW_loopback_second: 219 passed, 4 warnings in 93.24s (0:01:33); start not logged, last written 2026-12-11 07:17:27 PST
```

## Commands

Run from the top of each clone, in `~/venvs/torch` (Python 3.10.12, pytest 9.1.1), with `PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2` and any `TFM_`, `_RAMDISK_` and `WHY_` variables removed for the main runs. `T` is the scratch folder.

```
nice -n 15 python3 -B -m pytest -q tests/test_why_report_flags.py --basetemp=$T/<name> -p no:cacheprovider
nice -n 15 python3 -B -u tests/why_flags_mutants.py --out $T/<name>
nice -n 15 python3 -B -m pytest -q tests/test_watcher_b109_loopback.py --basetemp=$T/<name> -p no:cacheprovider
```

The test file ran in BASE and NEW side by side. The mutant suites ran one after the other, because each uses up to three processes and two together would pass the limit of four.

## Process limit

| Batch | Most processes at once | Least memory available |
|---|---|---|
| test file, BASE and NEW together | 4 | 18.0 GB |
| mutants NEW | 3 | 17.8 GB |
| mutants BASE | 3 | 17.8 GB |
| loop-back suite NEW, alone | **6** | 17.8 GB |

**The loop-back suite went over the limit of four, running alone.** It starts several short child processes itself. The batch held at most 0.79 GB. The second run, made to see which processes these were, was not metered and will have gone over the limit the same way.

**That suite also calls `nvidia-smi`** (136 query calls seen in the second run). They only read the card's name, memory, load and temperature; no work was put on the GPU. The package adds no `nvidia-smi` call to the code. The same query text is in `agents/runtime/runtime_context.py`, already on main; which caller made these calls was not traced.

## The switch is off

`watcher_policies.json:203` in NEW, inside `"step1_loopback"` (line 201):

```
    "mode": "off",
```

## Files that land

The four package hashes match `PACKAGE_B109_FINAL.md:174-177`. The last file is the patch the extra test reads; without it that test is red.

| File | sha256 |
|---|---|
| `agents/watcher_agent.py` | `ae56091b46639a60d59ed7ae10d93280202f30cdb1bf04d09ebce08124d01eb6` |
| `utils/step1_search_ledger.py` | `ccf50bd56aeacc4652ffc52407b1913b946158a892d397f5b089b37115f2d4b7` |
| `watcher_policies.json` | `55925c6d3f38cd0ea9b3f9ba65da22bfd176f74983685ce3d37ddadeb803cc72` |
| `tests/test_watcher_b109_loopback.py` | `d9cf81af1ac2a6c60c7862ca97f4e8b646b66992cdf9a28460f46c45cf33360e` |
| `tests/test_why_report_flags.py` | `0364c5a3723bac4ae1c94ee3af19b1231203f0b7c6e0c29856d3f2302ff208d6` |
| `docs/drafts/watcher_b109_20261210/watcher_agent_s216a.diff` | `4474c9b080b0178659714434636602d252bf909c4107f7aaf5bae21e21ca1427` |

**The staging folder is not complete yet.** Checked 2026-12-11: it still holds main's `tests/test_why_report_flags.py` (`3f73df2b…`) and has neither `FIX_s241a.md` nor this file. All three have to be added before the land. Nothing was copied into it by this task.

`FIX_s241a.md` cites `PROOF_s234a.md` (the full proof). That file is in the s234a worktree only, so the citation will not resolve in the repository unless it is added too.

## Documents in this folder

This file is left out, since it cannot hold its own hash. Every hash that `PACKAGE_B109_FINAL.md` lists in its file tables was checked and matches.

| File | sha256 |
|---|---|
| `ATTACK2_s187c.md` | `a91ed18b88d9d9bc13644a21d424e830e17bc6f368c9a6dc743b17f06c3519ea` |
| `attack2_s187c.py` | `206a5ec37abc3d6ac4a00bc456614d6aac7353a42a6ef196e52dddfb87f2a776` |
| `attack3_replacement_s216a.py` | `e261b7d23dfa8c6fc3e5beb70bc323ef290f7f1b88a9d5ffe3ad9b8b6303c8ce` |
| `ATTACK3_s192a.md` | `e1c5a8d40c2acee3791a1ce806319417f4333619b09e4bd489f302c6f40008eb` |
| `attack3_s192a.py` | `8c9a6a2e8fc26099bc016cbb9e13dbc3a546bfdfd6931f430449a9d0fa304307` |
| `attack4_replacements_s204a.py` | `6f4af9e7e3f0b47aa1186c06f2f6d3c1a92942e3bb46ae04308b346b9ac0096d` |
| `ATTACK4_s197a.md` | `e161da065da90d22ac753cf66fb780163d8e6455f3d41287a4a65d960e6d8e84` |
| `attack4_s197a.py` | `cf3cb119f72a8b64d88dd4b1bc31e02fee2c02a0bb15bc2958450edd7e81f410` |
| `ATTACK5_s211a.md` | `27caa50acd0214e2541d80efd7b1d008ec9b9cb5d503360fbef94fb40f3403eb` |
| `attack5_s211a.py` | `0101571104fe5c5ac5ec2cad5bc79eb9a3663c981f14ea6fe0c7122615a0fd7b` |
| `attack6_aux_s220a.py` | `5e6ca1058017e6ffe3bb75528167d6766f5d15d960a74973c10b1fec96745b7f` |
| `ATTACK6_s220a.md` | `6a01e1a2be0162338bd05f63d9c435c9020c1df64dbbf693d2ac6e91c9d8e10e` |
| `attack6_s220a.py` | `f7a17ee0fe199578387f052ab589ae4f7705acde0c057a51147217dc8b99ae98` |
| `ATTACK_s182a.md` | `b03ec04b90d81b8b678f27358beddadb5b52857727d7fb04b036cb08d3b5edc7` |
| `attack_s182a.py` | `1a781348ac56f13040cdf47ce433150c596c6cc6472243eee83fe1bce8e519d3` |
| `COMPANION_open_reasons.diff` | `ff6b256a5c7621962862891e88a66515ee2a2cf941ddcdd806f45b7f250d83fd` |
| `FIX_s241a.md` | `85f2f9f6a19be1ba58be8a01a42c885438004eba73c9293dff6c685e61beb0c3` |
| `mutcheck2_s187c.py` | `24459c9171f3a1014bb08e878288943b615b47a3a04d21a44c2fdaa5b7991745` |
| `mutcheck3_s192a.py` | `8beda7588d63f480c953ffa2f5aaa44705ec7923fa93b19049b2922d100e94e2` |
| `mutcheck4_s197a.py` | `e2d3245a10f751bee9e0643e01eef582ab60d5ee5d25eace884f049ace9e2087` |
| `mutcheck5_s211a.py` | `ad74e1cf18e95c6d8f5ff0928d43d59ac1c094a79c759d38c238b41fead97f40` |
| `mutcheck6_s220a.py` | `c660cfc31f0c6b8800f7597c6d2c995a805b0e6ea220f6dd924484ee9fb4e094` |
| `PACKAGE_B109_FINAL.md` | `290891fb82a773a07db066bdae6499fe3109376c39ae212f3103df8c8e422e1f` |
| `PACKAGE_s221a.md` | `aee8a6ed32934ec352268075da39b19d09a30837873d5acf4ec8f255b2461967` |
| `READY_s180c.md` | `0bf612c7142863173225cd83434f9ec7a6e17b569dccaabe0d24a3a789e488b0` |
| `READY_s184b.md` | `27f614232978cf760e2bc26d5d7b8631953c7ce2c628fa5360af61c530bc0c18` |
| `READY_s189a.md` | `eb6684a5ba2fe68228047b0c6da02eb66203dcacf43921b96637c812742396fe` |
| `READY_s193a.md` | `cef7ab15b7ea705d626f554d70b80ffb66295780d8cd1dbbb5ab700457cbd21d` |
| `READY_s201a.md` | `fe8620206bde0838b6e43dfbda30aa6b517bc59c8877a4990d120945235aa0bb` |
| `READY_s204a.md` | `543161c0fb72f5c489a0644e9f78e4a33adadd86c874f9f3ad43b33383e9b26d` |
| `READY_s216a.md` | `e1eed30b74b0efd177e98a518ad422c6d4089f317952128fdd57f3e91a65f3e8` |
| `READY_s221a.md` | `28e7ca79813574e48e09f9b09f76538275615511de6b522e178621f5344eec09` |
| `READY_s225a.md` | `43dd6d446dba1583e0804fd1e3d0eac9f3e7410227355c21590c7fcb4ea23688` |
| `watcher_agent_s184b.diff` | `2306c28696f8432d2552fdc1f072fcf5a3e6e3c5b50f7434627bb7fb59e53b2d` |
| `watcher_agent_s189a.diff` | `c4cff39ac4d53c65d15b7b8cd7bb589fefb4b1370a3ddda002189fc3fa2410ca` |
| `watcher_agent_s193a.diff` | `555b14a9cf858f85792bb10ac82fdf6db1fded99d1466498e4c40a98e01dace0` |
| `watcher_agent_s204a.diff` | `27f947d57ae39b15570b4fd8fe7bddb9982119499f2bb1aba0717ed7da567e2a` |
| `watcher_agent_s216a.diff` | `4474c9b080b0178659714434636602d252bf909c4107f7aaf5bae21e21ca1427` |

## Git status after all runs

BASE: `git status --porcelain` printed nothing.

NEW:

```
 M agents/watcher_agent.py
 M tests/test_why_report_flags.py
 M utils/step1_search_ledger.py
 M watcher_policies.json
?? docs/drafts/watcher_b109_20261210/
?? tests/test_watcher_b109_loopback.py
```

In full (`git status --porcelain -uall`):

```
 M agents/watcher_agent.py
 M tests/test_why_report_flags.py
 M utils/step1_search_ledger.py
 M watcher_policies.json
?? docs/drafts/watcher_b109_20261210/ATTACK2_s187c.md
?? docs/drafts/watcher_b109_20261210/ATTACK3_s192a.md
?? docs/drafts/watcher_b109_20261210/ATTACK4_s197a.md
?? docs/drafts/watcher_b109_20261210/ATTACK5_s211a.md
?? docs/drafts/watcher_b109_20261210/ATTACK6_s220a.md
?? docs/drafts/watcher_b109_20261210/ATTACK_s182a.md
?? docs/drafts/watcher_b109_20261210/COMPANION_open_reasons.diff
?? docs/drafts/watcher_b109_20261210/FIX_s241a.md
?? docs/drafts/watcher_b109_20261210/PACKAGE_B109_FINAL.md
?? docs/drafts/watcher_b109_20261210/PACKAGE_s221a.md
?? docs/drafts/watcher_b109_20261210/READY_s180c.md
?? docs/drafts/watcher_b109_20261210/READY_s184b.md
?? docs/drafts/watcher_b109_20261210/READY_s189a.md
?? docs/drafts/watcher_b109_20261210/READY_s193a.md
?? docs/drafts/watcher_b109_20261210/READY_s201a.md
?? docs/drafts/watcher_b109_20261210/READY_s204a.md
?? docs/drafts/watcher_b109_20261210/READY_s216a.md
?? docs/drafts/watcher_b109_20261210/READY_s221a.md
?? docs/drafts/watcher_b109_20261210/READY_s225a.md
?? docs/drafts/watcher_b109_20261210/attack2_s187c.py
?? docs/drafts/watcher_b109_20261210/attack3_replacement_s216a.py
?? docs/drafts/watcher_b109_20261210/attack3_s192a.py
?? docs/drafts/watcher_b109_20261210/attack4_replacements_s204a.py
?? docs/drafts/watcher_b109_20261210/attack4_s197a.py
?? docs/drafts/watcher_b109_20261210/attack5_s211a.py
?? docs/drafts/watcher_b109_20261210/attack6_aux_s220a.py
?? docs/drafts/watcher_b109_20261210/attack6_s220a.py
?? docs/drafts/watcher_b109_20261210/attack_s182a.py
?? docs/drafts/watcher_b109_20261210/mutcheck2_s187c.py
?? docs/drafts/watcher_b109_20261210/mutcheck3_s192a.py
?? docs/drafts/watcher_b109_20261210/mutcheck4_s197a.py
?? docs/drafts/watcher_b109_20261210/mutcheck5_s211a.py
?? docs/drafts/watcher_b109_20261210/mutcheck6_s220a.py
?? docs/drafts/watcher_b109_20261210/watcher_agent_s184b.diff
?? docs/drafts/watcher_b109_20261210/watcher_agent_s189a.diff
?? docs/drafts/watcher_b109_20261210/watcher_agent_s193a.diff
?? docs/drafts/watcher_b109_20261210/watcher_agent_s204a.diff
?? docs/drafts/watcher_b109_20261210/watcher_agent_s216a.diff
?? tests/test_watcher_b109_loopback.py
```

## Logs

The logs are in `logs/s252a/` of the s252a worktree, which git ignores, so they do not land. The clones were deleted.

| File | sha256 |
|---|---|
| `BASE_flags.log` | `98bd282f901b69b24aec2c9a952dd39dd9e7b5f147a15a28a286843227aeed6e` |
| `BASE_mutants.log` | `300223e3c7608f184b5ed9a595dbdf18b5d9e3e291499414fe12172868abde12` |
| `meter_1.txt` | `9f8cb485751e3f76ce1a475c50da5e9e4d09eaaec6a6a6530c26223aa6cd8b97` |
| `meter_2.txt` | `8eb4dc674f196d1ab4d7ee7d003fb622ff319ad7a2dec007b7e9bdf45fb61910` |
| `meter_3.txt` | `bfe317c4d47f31becb164eb18a8fe24363f7608bf8fbf5e6a805a5641be22e76` |
| `meter_4.txt` | `4d5ba895ebf5a7fbc2215081972588de95a68986eb3e33d5423bed036f60c492` |
| `meter.py` | `ddc8e90ce12865934977880e27f605e187d625786eb42b264e7d9ab59d061424` |
| `NEW_flags.log` | `14c1e200d925eee3de7bdfdd039327ff2a193cba1f7de9f996d8241a221be891` |
| `NEW_loopback.log` | `de63e468670f6981cd9d16e5c2b34f3dad99856d892dae3af78a40341dc3acee` |
| `NEW_loopback_second.log` | `b6b2f90d3fe368966022f753248a04b99b316d7f9dd3244dd527634deea9214a` |
| `NEW_mutants.log` | `055e1c4459c9bc9cd3fb735288029eee34b7158bc67d6f7010d4ebe5f3948e14` |
| `one.sh` | `b2d15059c5ed518693c6bccc7aa223d9fd4c95a6e14e33c8df9de0b5a5a0ee0a` |
| `run.sh` | `b713a977b304d415cec8fd195b9b4c40b25aae24c7ba04b5bc52e47d7f604e12` |
| `who.log` | `d1688dca4296a13a4b0aad022caed495cfc06453449e69f934535755d7a3a25a` |
| `who.py` | `c2f962f4ac43e5b04eb2252bcd2ada5dae43b77a03a54633f9198ffa9d056c4a` |

Written 2026-12-11 07:18:55 PST.
