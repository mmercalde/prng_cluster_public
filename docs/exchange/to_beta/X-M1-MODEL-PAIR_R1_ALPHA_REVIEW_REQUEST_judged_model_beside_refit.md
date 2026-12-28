# X-M1-MODEL-PAIR R1: Alpha review request. CODE review before commit: the judged model is kept beside a refit on all draws (M1 item 26, row B235); off

## Prior record
Searched on `9691f25` by the builder (s924a) and again by the attacker (s925a); their search lists stand in their pages (below).

| Where | What | Label |
|---|---|---|
| `docs/TODO_CONSOLIDATED.md:634` (B235) | open for the owner before autonomous replacement on real draws: the judged model itself, or a last training on all draws | ALREADY RECORDED; answered by the next two rows |
| The owner, 2026-12-27, 2:16 PM | "Retraining on all available history - YES, retain my previous ruling." "Preserve the distinction between the evaluated candidate and the subsequently refitted model. Do not describe the refitted checkpoint as independently evaluated on observations it has already seen. Real-draw activation remains held." | the order |
| The owner, 2026-12-27, 2:22 PM, with your qualifications | "The judged model serves as the reference for subsequent held-back comparisons. The fully refitted model serves as the operational prediction model. Both models retain separate identities, training provenance and evaluation records. Verify that neither model used in the held-back comparison has trained on the observations being used to judge it. Do not report a successful comparison against the judged model as proof of superiority over the actual operational model." "If acceptance, refitting or replacement fails, preserve the existing valid model pair. Reuse the applicable portion of the previously saved implementation." | the order |
| `docs/drafts/m1_item26_landing_set_s851a/records/way_for_real_draws_s847a.diff` | the saved second training on all draws | ALREADY RECORDED; that part is taken, its comparison of the new model with itself is not |
| The owner, 2026-12-27, 8:43 PM | "Prioritize the four completed code packages for Beta review." | why it comes now |

**Not searched:** the owner's ruling files under `logs/`, the hosts, the private repository.

## Request
- **Review class: BEFORE COMMIT.** Base `9691f25ce190afaf4a60a8361cef4758ec5ded0d`. Main has documents only behind it (`8313723`); the package applies there too.
- **Under review:** `package_item26_pair.diff`, sha256 `79c70a1d92c230146cf427acd7c61d1f049a96476c347abd2427010050e120a1`: `agents/retrain_check.py` (76 lines in, 15 out), `agents/retrain_swap.py` (2, 0), `watcher_policies.json` (3, 1: the setting, `false`), two test files.
- **Review clone:** `/mnt/scratch/beta_copies/pair-r1-20261227` (`9691f25` with exactly this package laid in, tree `cab5bae04b853ab483bed64e121879a6e10d088a`); the package beside it, `/mnt/scratch/beta_copies/package_item26_pair.diff`.
- **Pages and logs:** `/home/michael/tfm_inbox/kr/s924a/docs/drafts/m1_model_pair_s924a/READY_s924a.md`, `/home/michael/tfm_inbox/kr/s925a/docs/drafts/m1_attack_model_pair_s925a/ATTACK_s925a.md`, what changed behind the attack: `/home/michael/tfm_inbox/vm/lead_20261224/s924_final/READY_ADD_s924_final.md`; the logs of the last form, `/home/michael/tfm_inbox/vm/lead_20261224/s933_tests/pair/`.
- **Boundary:** write nothing but your review file. Made-up data in a temporary directory only; no training, no real pipeline step, no card, no rig.
- **Who did what, all Claude:** s924a built it; s925a, who wrote none of it, attacked it: BREAK 0, GAP 4, NIT 4. The lead laid in s925a's own tried corrections for gaps 1 to 3; gap 4 is limit 1.

## What TFM can do with it
Today item 26 puts the judged model live, made without the newest 300 draws; a model made with all draws would make every later check refuse. With the setting on, a retrain that passes is followed by a second training on all draws. The refit goes live and predicts; the judged model lies beside it in `judged_reference/` and votes in the next check.

**What turns it on:** `retrain_swap.refit_on_all_draws` = `true` in `watcher_policies.json`, besides the switches item 26 needs. **For real draws that stays held by the owner; in a practice workspace the setting does nothing.** It costs two trainings for each accepted retrain.

## How it works (`agents/retrain_check.py` of the clone)
1. `_reference` (`:529`) names the model that votes for the live side: the judged one only when its pair file names exactly the live record and each judged file is whole; else the live folder. `_live_seen` is asked of that very model (`:635-637`), so a live refit without a fitting partner is refused as today.
2. Behind a passed check the judged files move into `judged_reference/` of the clone, each by its sum; Steps 3 and 5 run again on histories of all draws (`:750`); the refit gets its own record and the words "not judged on held-back draws" (`:759`).
3. Both models, the pair file and the operational record go live in one list, that record last, by item 26's own journal, renames, put-back and recovery.
4. The records say "judged reference" and never that the refit was compared.

## Questions
- **Q1.** Is there a road on which a model that has seen a held-back draw votes on either side of the check?
- **Q2.** Can a failure, a stop or a kill leave half a pair in use, or a judged reference that belongs to another operational model?
- **Q3.** Does anything the second training finds in the clone from the first one change the refit or its record?
- **Q4.** Do the records, the notices and the printed lines keep the two models apart, and does none of them claim more than was measured?
- **Q5.** Off, and in practice with it on: is anything different from `9691f25` but the bytes of the policy file?

## Limits
1. **To be closed with the activation, not reachable today:** `_adopt_live_model` (`agents/watcher_loop.py`) takes the first file of the promoted list as the model; with a pair that is the judged one. The loop hands requests to this road in practice only, where the setting does nothing.
2. How real draws get a first live model that has not seen the held-back draws belongs to the activation.
3. Turning the setting off behind a pair is no clean way back: the live refit has seen the held-back draws, so retrains are refused until 300 newer draws are there.
4. A check that passes against the judged reference says nothing about the refit's own hit rate; Chapter 13's sealed outcomes and Chapter 14 measure that one.
5. Three refusals call the judged reference "the live model", and one names Step 6 for a foreign file in `judged_reference/`, which Step 6 never reads. The refusals themselves are right.
6. The real Steps 3, 5 and 6 and a neural network's vote on a card have not run in this form; the tests use stand-in steps.

## Tests on exactly this package (VM101, processor only, made-up data)
| File | Result |
|---|---|
| `test_retrain_histories` (whole, the pair's cases in it) | 287 passed |
| `test_retrain_swap` | 68 passed; `test_step6_loads_cpu_fixture[None]` red, it wants a card and the runs hide it ("No CUDA GPUs are available"); red on `9691f25` too (`base_swap.log`) |
| `test_practice_loop_item54` (whole) | 74 passed |
| `test_practice_loop_aligned_s911a` | 15 passed (`aligned_2.log`; a first run, `aligned.log`, was red by my set-up: its child programs got a python without torch) |
| `test_watcher_loop_lane_a`, `test_watcher_safety_repairs` | 40 of 40, 21 of 21 |

In these files: a kill at twelve places, five ways of failing, a pair that does not fit in four ways. Five planted faults of the builder and three of the attacker, each caught.

Not run on this form: the other tests that name a changed file; they belong to the landing proof.

## Logs, sha256
- `aligned.log` `21ea4752e053b5a5529c4100c18f4192eb0d6762f1e81b75b5eb0c14780c91a3`
- `aligned_2.log` `1e7c91ef4ad1bb47df83d77fddea126c80abba63cb6675377ddec0a441a4e5e2`
- `base_swap.log` `05a2c2944c845127bcd8bf8e72e926fb6ca1ed60b007a0ec9c64a89bcd3b2d85`
- `histories.log` `6980d5ae8aa3ef624a6251cfa980cf7e95b05f1c73c807b786ba1f9fa9af890e`
- `item54.log` `fb941799e152e474a5f6da559112cae28ceaf1f93f6b32840ad4e8ee6b0e2369`
- `lane_a.log` `7b000bfc758177404f0a11bb254d39e9883731f7fb71362cfc9fc880264b12fc`
- `repairs.log` `5938834f6f0eac1ac9b738e7377078de871e2e05931b9ca6695a2f9296ed476f`
- `swap.log` `9a83b018ae4f28ba7eb6578ef0d4933dfa1f981a8eae21238c52eaa5ac300195`

This package measures no hit rate.
