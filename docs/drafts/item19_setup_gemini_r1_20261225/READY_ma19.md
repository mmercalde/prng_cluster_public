BUILT: partly
## Prior record

Base: `63c72d7dc130d791a54974583f5d7ef58e6820c1`.

B176 records the one-time setup under the B129 checklist. Package A's header handling is already landed. See `docs/TODO_CONSOLIDATED.md:19,507,514`. The supplied attack labels the four breaks and the owner-page gap as new at `inputs_launcher/attack/ATTACK_l132a.md:16–42`. Prior decisions on setup, locks, and resume are in `inputs_launcher/pkg/READY_lc19.md:23–34`. The targeted `git grep` of the base TODO, catalog, backlog and leads exited 0 and located B176, B183 and the related K4 record.

Proof and scratch are under `/tmp/ma19-build-63c72d7`. VM101, the real stream, its venv, the host proof cap script, and other referenced material absent from the clone are NOT CHECKED, outside the clone. The activation folder and venv line come from `CLAUDE.md:197–202` and `docs/PROJECT_FILE_CATALOG.md:3`. Tests used a scratch venv with system site packages and a 6,000,000 KiB address-space cap, with GPUs hidden.

## Refit

| Original hunk | Replacement | Verification |
| --- | --- | --- |
| All seven paths in the supplied package | As supplied | The first command `git rev-parse --short=7 HEAD` exited 0 and printed `63c72d7`. `git apply inputs_launcher/pkg/package_lc19.diff` and its reverse check both exited 0. Zero refits. |

## Brief points

| Point | Result |
| --- | --- |
| 1. Terminal cycle | Setup refuses and names the cycle record on a sealed reason or a seal reference. Terminal records with no seal sign pass. The loop writes the evidence at `agents/watcher_loop.py:973,1590–1619`. Setup reads it at `scripts/outcome_known_setup.py:106–116`. |
| 2. Scraper marks | Setup names and refuses a mark with retained lines or unreadable evidence. It follows the scraper's distinct ledger and receipt header rules from `utils/scraper_guards.py:99–107,561–585`. See `scripts/outcome_known_setup.py:130–147,167–180`. |
| 3. Old prediction output | The look and write output list the old paths and setup preserves their bytes. A seal reference or unreadable output causes a named refusal. Step 6 writes the same result to both JSON destinations at `prediction_generator.py:1431,1436`. Its separate seal writer builds the pool record at `prediction_generator.py:1902–1918,2292–2294`, with `pool`, `pool_sha256` and `record_sha256` from `pool_contract.py:324–370`. See `scripts/outcome_known_setup.py:183–196,259–261,280–282` for the command changes. **Pending:** the completion record still needs the old-output list. The writer assembles the intent and completion payload at `utils/outcome_known_setup_state.py:306–334,348–384`. The brief confines changes to that file to the import fix. |
| 4. Plain Python | The setup command loads its stdlib-only state reader directly, and K4 imports that reader through the command at `scripts/outcome_known_backfill.py:23`. See `scripts/outcome_known_setup.py:25–31`. The plain, no-site-packages, and scratch venv probe outcomes agree. |
| 5. Owner page | The nine-line page names VM101, the documented root, the venv, both commands and the record. See `docs/drafts/m1_item19_setup_20261224/ACTIVATION.md:1–9`. Setup prints the absolute root before inspecting it and refuses a missing or empty root. See `scripts/outcome_known_setup.py:231–245`. |
| 6. Proof | The five regression tests are at `tests/test_outcome_known_setup_command.py:366,383,405,423` and `tests/test_k4_outcome_known_backfill.py:612`. The supplied break probes were adapted to run only the relevant paths with synthetic files. Results follow. |

## Planted faults

Each mutation was restored after its own targeted pytest run.

| Fault | Result |
| --- | --- |
| Drop the terminal seal check | `plant-1.log`, exit 1, 3 failed, 1 passed |
| Skip scraper mark inspection | `plant-2.log`, exit 1, 3 failed, 3 passed |
| Refuse all readable prediction output | `plant-3.log`, exit 1, 1 failed |
| Restore K4's import through `utils` | `plant-4.log`, exit 1, 1 failed |
| Remove the first folder line | `plant-5.log`, exit 1, 1 failed |

## Tests and probes

The red runs used `python3 -m pytest -q -p no:cacheprovider` with each file and the new test names. The green runs used the scratch venv's `python -m pytest -q -p no:cacheprovider` with each whole file, one at a time.

| File | Red on lc19 | Green |
| --- | --- | --- |
| `tests/test_outcome_known_setup_command.py` | Exit 1, 8 failed, 4 passed, 59 deselected | Exit 0, 71 passed, 4 deprecation warnings |
| `tests/test_k4_outcome_known_backfill.py` | Exit 1, 1 failed, 116 deselected | Exit 0, 117 passed |

- `venv/bin/python probes.py` exited 0. It reused the attack's terminal writer case, scraper FileTrial, four legacy layouts and Step 6 writer case. Setup refused the first two with the evidence named. It accepted four legacy layouts and the two writer outputs, leaving their original bytes intact. The writer method ran without importing the GPU-capable pipeline module.
- The same probe ran K4 and the setup look on synthetic roots under three interpreter modes. All six calls exited 0, and the output and file snapshots agreed for each command. The local system Python has numpy, so the probe also used `/usr/bin/python3 -S` to exercise startup without site packages.
- `venv/bin/python write_parity.py` exited 0. Three setup writes with a fixed UTC clock produced identical output and identical bytes for all seven files.
- `git apply --check`, `git apply`, and `git apply --reverse --check` each exited 0 on the clean base files in scratch. A separate temporary index check applied the whole patch to the base and compared all seven resulting paths byte-for-byte. The delta applied in the temporary index on top of lc19. Both checks exited 0.

## Limits

- GAP-1. The binder, sealer and stage can proceed beside a half setup.
- GAP-2. A header-only receipt file can still close the scraper backlog.
- GAP-3. Several readers can miss setup-file damage after publication.
- GAP-5. The attack's wider planted-fault coverage remains open.
- GAP-6. The binding still needs to exist before the first grade.

## READY

The seven source paths below are the paths for hand landing via the whole patch. The delta is for review against lc19. The report and manifest are delivery evidence. The scratch logs remain available for review. The completion record's old-output field is pending authorization to edit the existing writer.

```
141c37d532a9f3d274c78fef16026cd1e969f0681bf533d37e78f0862a9cd55d  docs/drafts/m1_item19_setup_20261224/ACTIVATION.md
dd3373ff09c8256b31b35d3c2ee2ff0a12df449d4920bed3533b5ae2176c7c72  scripts/outcome_known_backfill.py
c353bf48f3707088bc74e6c37a1cfb52643af3a29b8d9b75315dbfe99004fc14  scripts/outcome_known_setup.py
571aa16c56086f4ee2bf9d0c808374699efe3ea7b8ced57e3e42751d431688c3  tests/test_k4_outcome_known_backfill.py
aa7c42665ce17867dbe06db5ae1cbd113e982d77a8ac47bc55d7da1538342747  tests/test_outcome_known_setup.py
99b34819c229c6d168b3cb8df928efde8896e6f46bace50fa468a96424264554  tests/test_outcome_known_setup_command.py
710655ba3a5c0f6fb767a7c5c4db2ae9d94e0d1b65a69b4f722b758b5e407f20  utils/outcome_known_setup_state.py
60c21b84d4d585efb24e298d5ed8902845548437a0a2bfbc2d40dbcef8f362a9  docs/drafts/m1_item19_setup4_20261224/package_ma19.diff
c0780faaf8ae1cd91e87c9fb8c85b285e3b4705459fd6744ffc61ba75838f21b  docs/drafts/m1_item19_setup4_20261224/delta_since_lc19.diff
```
