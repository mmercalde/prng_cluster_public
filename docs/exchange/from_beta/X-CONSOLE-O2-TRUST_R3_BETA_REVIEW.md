# X-CONSOLE-O2-TRUST R3 — Beta before-commit review of s174a

2026-12-09 PST · Base read `bfcc94467d45a5d492b83e14101bbc9aab353cae` · Build read `/tmp/s175_in/`

`git status --porcelain` at first read

```text
?? docs/exchange/to_beta/X-CONSOLE-O2-TRUST_R3_ALPHA_REVIEW_REQUEST_attack_s174a.md
```

## Prior record

- **ALREADY RECORDED** — I checked Alpha’s search record against the R2 review, R1/R2 exchange ledger, contract, implementation plan, O2 addendum, owner records, and the named s173a and s174a findings. I searched `docs/`, including the Beta rulings, proposals, chapter audits, master list and O2 progress record, for the issues below. Finding 1 identifies governing documents R3 omitted. The amended contract on main and the briefed copy have the same SHA-256, so the contract drift recorded in R2 is closed. [R3 request](../to_beta/X-CONSOLE-O2-TRUST_R3_ALPHA_REVIEW_REQUEST_attack_s174a.md#L3) · [R2 review](X-CONSOLE-O2-TRUST_R2_BETA_REVIEW.md#L26) · [Contract on main](../../research/console/O2_OBSERVATION_CONTRACT_v1.md#L80)
- **NEW** — I traced the staged checks from extractor to request handler to page, checked the receiver’s output shape, and tested the staged build and its separately copied local cache. **CHANGES A RULING** — none.
- Unsearched or unverified in this round were the live cache, SER8, rigs, Proxmox hosts, original training-file bytes and the parallel Claude review. I did not rerun the builder’s mutation batch. Code anchors below are relative to `/tmp/s175_in/`.

| Question | Position | Severity |
|---|---|---|
| Q1. R2 design and legacy handling | OBJECTION | LIVE — After an ordinary cache copy, the page omits the verified copy time and displays the record’s pre-copy status. |
| Q2. Admission, trusted display, wording and receiver | OBJECTION | LIVE — A verified historical record describes the derived cache as a copy of the training files and labels the histogram’s last bin as excluding its included upper endpoint. |
| Q3. F4 bare-integer exception | NO OBJECTION | — |

## Finding 1 — Governing documents omitted from the request

The adopted O2 implementation plan specifies a standard-library server that reads only the derived local cache. Its governing O2 addendum requires separate timing fields, disqualifies hash and identity mismatches from verified replay or comparison, and puts live observation in O3. R2 already identified these documents. They still govern the build and matter to the copy wording, timestamps and receiver separation. [Plan architecture](../../research/console/O2_IMPLEMENTATION_PLAN.md#L38) · [Acceptance O2-A through O2-I](../../research/console/O2_IMPLEMENTATION_PLAN.md#L105) · [O2 addendum on integrity and timing](../../research/console/o2_design_20261208/TFM_SCIENTIFIC_OBSERVATION_CONSOLE_O2_DESIGN_ADDENDUM_v1_0.md#L39) · [O3 boundary](../../research/console/o2_design_20261208/TFM_SCIENTIFIC_OBSERVATION_CONSOLE_O2_DESIGN_ADDENDUM_v1_0.md#L157)

## Q1 — Design points 1–5 and legacy handling

1. **Shared validator and version.** The extractor and server load `o2_validate.py` and share `record_problems`. The extractor writes `contract_version` in both places and retains `schema_version`. The record objects have closed field lists. Family-specific settings values and measurement table contents still lack a defined field and type contract. For example, a recorded settings value only has to be a nonempty object before the limited cross-section checks. R2’s requested coverage is partial. `observation_console/ingest/extract_step5.py:49`, `:1127`, `:1198`, `:1215` · `observation_console/serve.py:622`, `:728` · `observation_console/o2_validate.py:28`, `:80`, `:197`, `:683`, `:887`, `:932`.
2. **One server verdict for both endpoints.** Both call `o2_load_cache`, which checks the manifest and record bytes and admits records through `o2_verdict`. Detail returns the corresponding index verdict and separates the two verification flags. The page requires the matching experiment, family, cache generation and record digest and checks renderability before green. It can downgrade a server-trusted reply to amber. `observation_console/serve.py:769`, `:830`, `:839`, `:870`, `:881` · `observation_console/static/app.js:1099`, `:1204`, `:1247`, `:1507`.
3. **Meaning and evidence.** The validator covers phase/trial/fold/fit rules, point shapes and status, topology and histogram cross-checks, and the checkpoint-role digest. Two gaps are described under Q2. The receipt validation is present. The server omits the time on a missing or mismatched receipt, but the page reads `record.time.copied_at` even when the server supplies a valid receipt time. This is an **ALREADY RECORDED** issue from s174a, independently confirmed on `POST_1/neural_net`. Both replies gave `2026-12-10T01:12:32Z` and the verified page did not display it. Read the server’s receipt-derived field in the timing section and keep the hashed record untouched. `observation_console/o2_validate.py:591`, `:652`, `:850`, `:1135` · `observation_console/serve.py:707`, `:874`, `:899` · `observation_console/static/app.js:1652`. [Builder’s recorded issue](../../../logs/e2e_session/o2_trust_20261209/s174a_REPORT.md#L193) · [Local display check](/tmp/beta-o2-r3.zW1iLW/real_display.log)
4. **No trusted backfill and fixed histogram captions.** The loader validates the parsed record and hands that record to detail. The histogram’s saved-state label and constant-value explanation are derived from the checked checkpoint filename and numerical fields. Histogram `source`, `scope` and `bins_note` appear in technical details. Findings 2 and 3 concern the resulting user-facing claims. `observation_console/serve.py:835`, `:845`, `:896` · `observation_console/static/app.js:511`, `:2660`, `:2682`, `:2698`.
5. **Acceptance evidence.** There are corrected contract examples, extractor fixtures and cases covering both routes and the page. The example test supplies identity metadata and nonempty configuration values before validation. The synthetic extractor-to-page case substitutes the pinned preservation digest for the fixture digest in its page replies. The unstubbed cache records from the builder’s staged artifact copy provide a separate check. Beta’s handler and page run passed, with transport limits detailed below. `tests/test_console_o2_trust.py:69`, `:91`, `:126`, `:144`, `:315`, `:513`, `:575`, `:603`.

**Legacy handling meets R2 Q3.** A recognized older version gets “Older record, not verified.” Absent, unknown and conflicting versions get “Record version could not be verified.” The index lists the reason, excluded detail has a null record, and the page does not offer those entries for selection. The existing tests exercised recognized older, unknown and missing versions through the handler and Node page harness. The conflicting-version case follows from the validator’s equality check. `observation_console/o2_validate.py:1013` · `observation_console/serve.py:845`, `:890` · `observation_console/static/app.js:559`, `:3265` · `tests/test_console_o2_trust.py:513`.

## Q2 — Admission, display and receiver

- **Verified on the normal local cache.** The index admitted 44 records and excluded none. Independently, all 44 record digests matched the cache manifest, and all 264 reported source path/digest pairs matched their entries in the pinned preservation manifest. The latter establishes agreement with the manifest entries. The original files were outside this check. The existing negative cases covered false original verification, cache mismatches, contract violations, disagreeing index/detail replies and live series through the handler and page harness. `observation_console/ingest/extract_step5.py:206`, `:236` · `observation_console/serve.py:718`, `:830`, `:845` · `tests/test_console_o2_trust.py:315`, `:535`, `:551`, `:603`. [Local preservation check](/tmp/beta-o2-r3.zW1iLW/preservation_audit.log) · [Handler and Node results](/tmp/beta-o2-r3.zW1iLW/review_handlers.log)
- **Admission rules outside the validator.** `serve.py` owns the cache-byte checks, historical-only policy and verdict aggregation. Those are shared by both routes. JavaScript separately checks the reply, original-artifact claims, raw-record shape and renderability, and can only tighten the server result. The builder already records two effects of that split. The API trusts an otherwise-valid record with a false Step 5 configuration cross-check or an explicitly invalid topology, and the page goes amber. A valid `invalid` status is part of the contract. A false configuration cross-check warrants a consistent classification if it contradicts an effective setting shown as `recorded`. Neither condition appeared in the 44-record copy. `observation_console/serve.py:718`, `:730`, `:769`, `:830` · `observation_console/o2_validate.py:508`, `:915`, `:932` · `observation_console/static/app.js:1204`, `:1254`, `:1285`, `:1405`, `:2402`. [Builder’s recorded API/page differences](../../../logs/e2e_session/o2_trust_20261209/s174a_REPORT.md#L189)
- **THEORETICAL — Contradictory provenance can pass a different producer’s record.** The validator compares `source_identity.checkpoint_sha256` to the checkpoint entry and checks the two artifacts’ filenames. It never compares the checkpoint and archived checkpoint digests when both roles appear. `identity_problems` accepts the supplied boolean checks as a group and does not derive that equality from the artifact entries. The current extractor does derive it and includes it among the required passing checks for its output. Add the same cross-check inside provenance validation when both entries are present. `observation_console/o2_validate.py:850`, `:1098`, `:1123` · `observation_console/ingest/extract_step5.py:817`, `:828`, `:1093`.
- **THEORETICAL — Measurement labels can state more than the contract permits.** The B118 safeguard rejects particular object keys. It does not constrain the meaning of `measurement.name`, which is validated as an identifier and appears as the visible chart or metric heading. An otherwise-admissible record from a different producer could therefore describe a metric as a calibrated probability without B118 evidence and still receive a green label. The reviewed extractor emits defined diagnostics, and I found no such value in its normal path. Constrain historical measurement names or check claim-bearing names against the evidence requirement. Record text can also appear as a diagnostic explanation in the excluded table. It is escaped and does not decide verification. `observation_console/o2_validate.py:69`, `:289`, `:652` · `observation_console/ingest/extract_step5.py:580`, `:706` · `observation_console/static/app.js:62`, `:897`, `:1591`, `:2931`. [Contract rule 5](../../research/console/O2_OBSERVATION_CONTRACT_v1.md#L100)
- **Receiver stays out of historical admission.** Receiver output is `live` and has a distinct top-level kind, series identity and `unix_time_s` points. The historical loader requires `historical` and the validator rejects receiver-only fields and step kinds. The existing suite passed cases for the receiver envelope, a historical relabel, an embedded live series and a foreign top-level kind. `observation_console/ingest/metric_receiver.py:71`, `:1450`, `:1463` · `observation_console/serve.py:728` · `observation_console/o2_validate.py:82`, `:591`, `:637` · `tests/test_console_o2_trust.py:603`.

## Q3 — F4 exception

Safe for this landing. The contract applies status blocks to fields that can be unknown and shows them for trial and fold. The implementation requires a recorded nonnegative trial number for an Optuna trial and a recorded fold number for a CV fold. A final fit gets `not_applicable` for both, as the current extractor always writes. Both the validator and the page require the blocks. Bare integers are refused, so the exception is a compatibility limitation and cannot promote a record to trusted. Write the known-number form explicitly in the next contract revision. `observation_console/o2_validate.py:195`, `:217`, `:591` · `observation_console/ingest/extract_step5.py:530` · `observation_console/static/app.js:1418`, `:2945`. [Contract null and status rules](../../research/console/O2_OBSERVATION_CONTRACT_v1.md#L18) · [Contract series identity](../../research/console/O2_OBSERVATION_CONTRACT_v1.md#L97) · [s173a F4](../../../logs/e2e_session/o2_trust_20261209/s173a_ATTACK.md#L97) · [Recorded F4 exception](../../../logs/e2e_session/o2_trust_20261209/s174a_REPORT.md#L94)

## Other findings

### Finding 2 — LIVE — The verified page misidentifies which bytes were copied

`POST_1/neural_net` displayed green with a provenance introduction calling the local copy “an exact copy of” the original training files. The copy check compares the extracted record with the cache manifest. Its independent original-files check lives in the extractor. Change the plain explanation and the copy pill to name the extracted record so a normal verified display describes the two checks accurately. `observation_console/static/app.js:1667`, `:1681`, `:1687` · `observation_console/serve.py:769`, `:830` · `observation_console/ingest/extract_step5.py:206`. [Two-check contract](../../research/console/O2_OBSERVATION_CONTRACT_v1.md#L80) · [Locally rendered record](/tmp/beta-o2-r3.zW1iLW/real_display.log)

### Finding 3 — LIVE — The histogram tooltip excludes the endpoint that the last bin counts

The extractor uses an inclusive upper edge for the last bin, and the validator requires a nonconstant histogram to count its maximum in that bin. The page uses a right parenthesis for every bin. In the verified `POST_1/neural_net` record, the first hidden layer’s weight tensor had one value in the last bin, its maximum `0.19397933781147003`, with a tooltip of `[0.1824, 0.1940): 1`. Use a closed right edge for the final bin. `observation_console/ingest/extract_step5.py:315`, `:338` · `observation_console/o2_validate.py:407` · `observation_console/static/app.js:2081`, `:2097`. [Locally rendered histogram](/tmp/beta-o2-r3.zW1iLW/histogram.log)

## Evidence and limits

- I activated `~/venvs/torch/bin/activate` and ran the eight existing suites in a throwaway copy. The ingest suite passed **66**, with **13 subtests**. The initial socket-based runs could not create loopback sockets (`EPERM`). I reran the existing trust and server suites using `Handler.do_GET` and its real JSON serializer in-process, capturing the response before network writes. Those suites passed **107**, with **118 subtests**, including the test that renders all 44 staged real records in the Node page harness. The standalone view suite passed **61** and **171 subtests** outside its six transport failures or errors. The receiver suites passed **98** outside 25 socket-related failures. Wire-level HTTP/UDP, real-browser transport, SER8, the full O1 result and an independent mutation result are **UNAVAILABLE** here. [In-process results](/tmp/beta-o2-r3.zW1iLW/review_handlers.log) · [Ingest results](/tmp/beta-o2-r3.zW1iLW/ingest.log) · [View results](/tmp/beta-o2-r3.zW1iLW/view.log) · [Receiver results](/tmp/beta-o2-r3.zW1iLW/receiver.log)
- I used the builder’s local copied cache for the independent manifest comparison, copy-time check and histogram rendering. I rehashed the reviewed source and test files at the end and found the same digests. [Staged input digests](/tmp/beta-o2-r3.zW1iLW/input.sha256)

<details>
<summary>SHA-256s for governing inputs and review outputs</summary>

```text
4f628ce36ff986b9ce380a8b69b3dc6df2a0f0097e61d7eed28a57ab06f36dc3  R3 request
219a9af4cd396bdd1fe017d13e42d07f6a25d1a21f988a0fe3338eadd03c5497  R2 review
c6af357a26af993d9d8802fe104744aea63190bd4a7565cdd66e9010ff325600  O2 observation contract (main and briefed)
0621f0b6e2844173c394dcf36bb01686b12b0d3765f5dd4d21b03f36ebd42186  O2 implementation plan
e768404c9314856b3984933bd9974f6536d7c8cb19739847dee598a0aeb90852  O2 design addendum
601356b75439898d18c1fa93885e5abb99828bb989c3a24ac72544cdf443ee37  s173a attack report
2c589c99e1d1b8f48dbd63bea6369fe79e8dbffcc3e6f072654fcb17654d51e6  s174a build report
29f2c7e26268789159e531b4ef05bf3ee59531ca15ee901c30b025cd865b27f7  Preservation manifest
7f7af60af8e29053e048721a2c610238374ffd2bcfc64262807679cb039017f0  Copied cache manifest
b548306e50eeac9579f21e6517a51efe7b6c7376fbcb90005281eef9031f4d13  Copied cache receipt
228bdb1dd5a1eb8d57f50ce8d789e52ee50f2f388ae38805ad67a01a8e5450eb  review_handlers.log
a5b0afe75a91ad8edbbce0c36d7406081348d3cf4a9cadc24aa9369fb3857671  real_display.log
dd68d385c5b3828ffbd75e79c63f69505d9fc84d6aed187f6f5511fcabc39ae6  histogram.log
0229fa6667b889cf08c3a8b35a92115649b81477cdd5d21cd79392fe463fbc10  preservation_audit.log
```

</details>
