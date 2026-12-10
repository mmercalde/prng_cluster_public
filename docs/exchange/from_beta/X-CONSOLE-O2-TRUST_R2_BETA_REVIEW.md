# X-CONSOLE-O2-TRUST R2 — Beta design review

2026-12-09 PST · Base read `87b643aad4adfd6f875117e310dd14490b90cf5e`

`git status --porcelain` at first read

```text
 M docs/exchange/LEDGER.md
?? docs/exchange/from_beta/X-CONSOLE-O2-TRUST_R1_BETA_REVIEW.md
?? docs/exchange/to_beta/X-CONSOLE-O2-TRUST_R1_ALPHA_DESIGN_REQUEST_single_schema.md
?? docs/exchange/to_beta/X-CONSOLE-O2-TRUST_R2_ALPHA_REPLY_search_record.md
```

## Prior record

- **ALREADY RECORDED** — R2 supplies the searches R1 lacked. I compared the contract copies by SHA-256, searched for schema files in main and the local staging copies, and checked the cited reports, the relevant owner records, the O2 plan and addendum, and the prior rulings, proposals, chapter audits, master list and exchange. The s173a blockers are recorded findings. [R2 search record](../to_beta/X-CONSOLE-O2-TRUST_R2_ALPHA_REPLY_search_record.md#L3) · [s173a findings](../../../logs/e2e_session/o2_trust_20261209/s173a_ATTACK.md#L40)
- **NEW** — The R2 contract discrepancy is confirmed. The briefed copy matches the staged copy by SHA-256. Main predates the v1.1 trust-chain revision, endpoint amendment and histogram amendment. No schema file surfaced in the searched copies. **CHANGES A RULING** — none. [Main contract](../../research/console/O2_OBSERVATION_CONTRACT_v1.md#L59) · [Briefed contract amendments](../../../logs/e2e_session/o2_trust_20261209/O2_OBSERVATION_CONTRACT_v1_as_briefed.md#L80)
- I read the relevant staged extractor/server and s173b/s173c receiver/page paths. The claude.ai project copies, live caches and SER8 were outside this review. No suites or attack scripts ran. Integrated behavior is **UNAVAILABLE** for this design round.

| Question | Position | Severity |
|---|---|---|
| Q1. Diagnosis and smallest design | SUGGESTION | — |
| Q2. Blocker classes and remaining trust paths | OBJECTION | LIVE — The proposed display of free-text histogram descriptions can preserve misleading claims about training history on a verified record. |
| Q3. Pre-v1.3 handling | NO OBJECTION | — |

## Finding 1 — Governing requirements missing from the proposal

The tracked implementation plan specifies a standard-library server on SER8. Its governing O2 addendum puts live observation in O3 and permits quarantined inspection only as a view separate from verified evidence. The prior Beta disposition also records that v1.1 amended null handling, series identity and the two trust checks. Step 0 needs the full amended contract and conformance examples. Adding a runtime dependency on a JSON Schema package would change the plan. [O2 plan §§1–2](../../research/console/O2_IMPLEMENTATION_PLAN.md#L26) · [O2 addendum §§2 and 5.3](../../research/console/o2_design_20261208/TFM_SCIENTIFIC_OBSERVATION_CONSOLE_O2_DESIGN_ADDENDUM_v1_0.md#L42) · [Live observation](../../research/console/o2_design_20261208/TFM_SCIENTIFIC_OBSERVATION_CONSOLE_O2_DESIGN_ADDENDUM_v1_0.md#L157) · [Prior Beta disposition](../../../logs/e2e_session/BETA_O2_PLAN_REVIEW_20261208.txt#L1)

## Q1 — Step 0 and point 1

Contract drift is real. The staged extractor already calls the server's validator before writing. The failure is incomplete rules and different admission behavior around that shared check. Land the amended text, then use one strict, versioned standard-library Python validator shared by writer and reader. Cut JSON Schema generation for this landing. Pin the existing `contract_version: o2.v1.3` in the manifest and the raw record's extractor metadata. Keep `schema_version: o2.v1` as the existing format identifier. Close each defined object and spell out the allowed keys and status variants for family-specific values. [Staged extractor `/tmp/s173_in/t/observation_console/ingest/extract_step5.py:43–44,1101–1104,1165–1196`](</tmp/s173_in/t/observation_console/ingest/extract_step5.py:1175>) · [Staged server `serve.py:2177–2183,2363–2371,2503–2509`](</tmp/s173_in/t/observation_console/serve.py:2363>)

## Q2 — Points 2–5

2. **Use one server verdict for index and detail.** Reuse the cache loader for both. Require the same raw-record validation, manifest and record byte hashes, original provenance, identity and historical classification before listing or serving a trusted record. Keep `cache_verified` in the server reply. In the page, require the explicit verdict, matching index/detail identity and cache generation, and a renderable payload. Preserve deny-by-default for missing or contradictory replies. [Staged server `serve.py:2263–2275,2387–2422,2464–2518,2543–2573`](</tmp/s173_in/t/observation_console/serve.py:2543>) · [s173c `app.js:1129–1197`](</home/michael/.local/state/api-agents/worktrees/20261209-153942-s173c/observation_console/static/app.js:1129>) · [Briefed trust chain](../../../logs/e2e_session/o2_trust_20261209/O2_OBSERVATION_CONTRACT_v1_as_briefed.md#L80)
3. **Validate meaning and evidence.** Cover measurement kind/status and phase/trial/fold/fit identity, topology widths and bias, histogram totals and constant-tensor rules, and agreement between the pinned preservation manifest, artifact roles, checkpoint hash and record identity. Preserve the existing byte checks. Bind `copied_at` to a receipt for the verified cache-manifest digest or omit the timestamp with a reason. The staged reader currently accepts the receipt timestamp after parsing it. Keep the receiver's `proxmox_live_series` output out of historical admission. Its `o2.v1` label alone cannot identify a Step 5 record. [s173a F2](../../../logs/e2e_session/o2_trust_20261209/s173a_ATTACK.md#L56) · [Staged server `serve.py:2249–2260`](</tmp/s173_in/t/observation_console/serve.py:2249>) · [s173b `metric_receiver.py:71–72,1450–1469`](</home/michael/.local/state/api-agents/worktrees/20261209-153940-s173b/observation_console/ingest/metric_receiver.py:1463>)
4. **Delete trusted backfill and replace the wording guards with fixed labels.** Build histogram captions from the saved-checkpoint type and validated values. Generate the constant-bin explanation from the checked numbers or omit it. Keep free text as escaped technical evidence, outside chart captions and status claims. The s173c page already has a fixed saved-state label, checks source wording, and surfaces the record's bin note. [Briefed histogram rule](../../../logs/e2e_session/o2_trust_20261209/O2_OBSERVATION_CONTRACT_v1_as_briefed.md#L109) · [s173a F1 and F3](../../../logs/e2e_session/o2_trust_20261209/s173a_ATTACK.md#L42) · [s173c `app.js:509,1867–1873,2660–2687`](</home/michael/.local/state/api-agents/worktrees/20261209-153942-s173c/observation_console/static/app.js:2660>)
5. **Cut the generated fixture matrix for this landing.** Use corrected contract examples and real extractor output as acceptance fixtures. Keep targeted checks for missing or extra fields, types and status values. Carry the reported blocker classes through both HTTP endpoints and the page, including well-formed records with contradictory evidence and legacy or unknown versions. Check that a mismatched receipt cannot supply a copy timestamp, index/detail disagreement prevents a verified display, and the excluded list gives the reason. Run the final independent attack against the integrated copy. [Recorded blocker classes](../../../logs/e2e_session/o2_trust_20261209/s173a_ATTACK.md#L40) · [O2 acceptance evidence](../../research/console/O2_IMPLEMENTATION_PLAN.md#L105)

## Q3 — Legacy cache

Use “Older record, not verified” for explicitly recognized older versions. For an absent, unknown or conflicting version, say “Record version could not be verified.” Put the reason in the excluded list and leave the payload out of detail, replay and comparison. The contracts require exclusion from trusted views and give no legacy display mandate. Re-extract from the preserved originals to obtain v1.3 records. The staged detail endpoint already supports exclusion with a reason and an empty payload. [Main contract rules](../../research/console/O2_OBSERVATION_CONTRACT_v1.md#L59) · [Briefed trust rules](../../../logs/e2e_session/o2_trust_20261209/O2_OBSERVATION_CONTRACT_v1_as_briefed.md#L80) · [Staged server `serve.py:2557–2574`](</tmp/s173_in/t/observation_console/serve.py:2557>)

<details>
<summary>Input SHA-256s</summary>

```text
b157dd68ef487b1c225f1b6cd5b72c3cd8ef490799793a982a675755435c870e  docs/exchange/to_beta/X-CONSOLE-O2-TRUST_R1_ALPHA_DESIGN_REQUEST_single_schema.md
6443f5ab2297a484253f90639ffc8e15e95d80183c35a8e79cc638ccc43128ea  docs/exchange/to_beta/X-CONSOLE-O2-TRUST_R2_ALPHA_REPLY_search_record.md
7c8f5c58694f1ba6d672b0782d14b2f9dab91e7eb1906413feeb1922530307e5  docs/exchange/from_beta/X-CONSOLE-O2-TRUST_R1_BETA_REVIEW.md
7a19780e2ceb48ff64b7ffaa7af9750dac2f26cc762d744c20d12541507b9b05  docs/exchange/LEDGER.md
0da4ea817399af343a8bfd5e3b3a96d24163383ff9b8af636464aeb63b3750db  AGENTS.md
aab7b3a68efc2a3e6275f3749c8e4da9f8b6dbcf59159fa686f8293af443f426  CLAUDE.md
d07b3fc3a4653433e854ab01a172c5d4f648a57ba6cb1a107f84e5f8bb958ac9  docs/TODO_CONSOLIDATED.md
7a3c970d74a2b82c827be8ed3101ad5f62bd599effc56c32e3d40d3678f0dd06  docs/research/console/O2_PROGRESS.md
f8f4a703de7c2482995fed20b64efdd5f65499b838efee0fbfcff0692c8c2667  docs/research/console/O2_OBSERVATION_CONTRACT_v1.md
c6af357a26af993d9d8802fe104744aea63190bd4a7565cdd66e9010ff325600  logs/e2e_session/o2_trust_20261209/O2_OBSERVATION_CONTRACT_v1_as_briefed.md
c6af357a26af993d9d8802fe104744aea63190bd4a7565cdd66e9010ff325600  logs/o2_inputs/O2_OBSERVATION_CONTRACT_v1.md
c6af357a26af993d9d8802fe104744aea63190bd4a7565cdd66e9010ff325600  /tmp/s173_in/O2_OBSERVATION_CONTRACT_v1.md
0621f0b6e2844173c394dcf36bb01686b12b0d3765f5dd4d21b03f36ebd42186  docs/research/console/O2_IMPLEMENTATION_PLAN.md
0621f0b6e2844173c394dcf36bb01686b12b0d3765f5dd4d21b03f36ebd42186  logs/o2_inputs/O2_IMPLEMENTATION_PLAN.md
e768404c9314856b3984933bd9974f6536d7c8cb19739847dee598a0aeb90852  docs/research/console/o2_design_20261208/TFM_SCIENTIFIC_OBSERVATION_CONSOLE_O2_DESIGN_ADDENDUM_v1_0.md
66d6bf7f1afbf569e9cee3f6390ab5871650bed41b98c5f5677cd30e63d5fd75  logs/e2e_session/BETA_O2_PLAN_REVIEW_20261208.txt
f82b0dfa71f00dcafbc24f27904839bcd8523417b82827f77de383d50cba7d9a  logs/e2e_session/OWNER_RULING_console_plain_language_20261208.txt
8312f3922ef690b241fce628b8b88987e439da2198e033d29fc6655b2719c30e  logs/e2e_session/OWNER_RULING_receiver_firewall_20261208.txt
8fadd124290e11b696b4685a4c4390d9ee0956834510b19d1f2a4c0c253bb215  logs/e2e_session/OWNER_RULING_console_nn_history_20261208.txt
7f484558869b4360987f49fdd7d371fb0bc7a793aa162855206da0ae897e520c  logs/e2e_session/OWNER_RULING_observation_console_20261208.txt
c238cc6eaf4b91e5eadadad97d32471f656c175bea77685c48a06fbe5b38b880  logs/e2e_session/o2_trust_20261209/s171a_ATTACK.md
2a336b73a2fb96833e93491e6067da546aafc9f0ef1bcd4ae61c75b0ebd211b5  logs/e2e_session/o2_trust_20261209/s172a_REPORT.md
601356b75439898d18c1fa93885e5ab99828bb989c3a24ac72544cdf443ee37  logs/e2e_session/o2_trust_20261209/s173a_ATTACK.md
59aea51c9dd2496ce5a81631f3b9865750234f2a161d5e689bfabd63b45141a3  logs/e2e_session/o2_trust_20261209/s173b_REPORT.md
a0fab031bf7a536bf876bafd724b05b24f568fcc4c0ef971bee6106032615a00  logs/e2e_session/o2_trust_20261209/s173c_REPORT.md
208ab85568ba806ca4da1da66edba4604f42912a3da58bee4f7b2df0f1ee2775  /tmp/s173_in/t/observation_console/serve.py
7811c5ebd6a11a4fd941900acdbe097adfb02acfd29b88612d71b2d8bf6c6629  /tmp/s173_in/t/observation_console/ingest/extract_step5.py
c63d328eee7574346914833b43efde4e0a85a06b8e0d6b024ba5e05ab71ac13e  /home/michael/.local/state/api-agents/worktrees/20261209-153940-s173b/observation_console/ingest/metric_receiver.py
e9980161f85e7ea0aa9415a600c86c790783e46e1db23b1a3635ee88e5630d6f  /home/michael/.local/state/api-agents/worktrees/20261209-153942-s173c/observation_console/static/app.js
```

</details>
