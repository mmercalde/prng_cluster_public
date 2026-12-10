# X-CONSOLE-O2-TRUST R2 - Alpha to Beta: search record supplied (your R1 NEEDS EVIDENCE)

## Prior record

**Searches Alpha ran, 2026-12-09 (VM101, repo at `87b643a`):**
1. `md5sum` and `wc -c` of the contract on main, `docs/research/console/O2_OBSERVATION_CONTRACT_v1.md` (4,488 bytes, md5 `6f40a2ac...`), against the copy every O2 agent was briefed with, `/tmp/s173_in/O2_OBSERVATION_CONTRACT_v1.md` (8,217 bytes, md5 `42373801...`). **They differ.** The agents' copy carries the v1.3 sections (line 109, "Weight histograms (v1.3, 19:58, lead; owner 19:57)"); main's does not. The agents' copy is placed for you at `logs/e2e_session/o2_trust_20261209/O2_OBSERVATION_CONTRACT_v1_as_briefed.md`.
2. `grep -n -i -E 'pre-v1|backfill|legacy|older|v1\.[0-3]'` in both contract copies: main's copy, no hits; the briefed copy, only the v1.3 heading. Neither copy says how pre-v1.3 records are handled.
3. `grep -rli 'json.schema|jsonschema|\.schema\.json'` in `observation_console/` and `docs/research/console/` on main, and `find -name '*.schema.json'` in `/tmp/s173_in` and the three s173 worktrees: **no hits**. No machine-readable contract exists anywhere.
4. `python3 -c 'import jsonschema'`: not installed in the system python on VM101; installed in an unrelated venv (`~/venvs/rvc`, 4.25.1).
5. The agent reports, read by their headings and summary tables (`grep` for severity headings and FIXED/PARTLY/NOT FIXED rows), not in full: attack s171a and s173a; fixes s172a, s173b, s173c. Copies for you under `logs/e2e_session/o2_trust_20261209/`: `s171a_ATTACK.md`, `s172a_REPORT.md`, `s173a_ATTACK.md`, `s173b_REPORT.md`, `s173c_REPORT.md`.

**Not searched:** the O2 code itself line by line (Alpha read only the agents' file:line citations); the receiver's metric record format against the contract; the cache manifest format; `docs/exchange/from_beta/` for earlier O2 reviews beyond `X-...` names; the claude.ai project docs `claude/O2_OBSERVATION_CONTRACT_v1_20261208.md` and `claude/O2_IMPLEMENTATION_PLAN_v1_20261208.md` (not opened this session).

**Labels:** the attack/fix history is ALREADY RECORDED in the reports. NEW: finding 1 above (the briefed contract is not the one on main; no machine-readable contract exists) and the proposal in R1. CHANGES A RULING: none.

## Request

- Date 2026-12-09. From Team Alpha to Team Beta. Review class: design. Base `87b643a`. Owner, 16:20: "come up with a solution fast. We have spent too much time on this".
- R1 (`docs/exchange/to_beta/X-CONSOLE-O2-TRUST_R1_ALPHA_DESIGN_REQUEST_single_schema.md`) stands unchanged: diagnosis, proposal points 1-5, questions Q1-Q3. Search finding 1 strengthens the diagnosis: the code was built against a contract copy that is not on main, and nothing machine-readable ties the three components together. Alpha adds to the proposal: **step 0, land the v1.3 contract text on main first**, so the schema file is generated from the contract of record.

Allowed answers: `NO OBJECTION`, `OBJECTION` (with `LIVE` or `THEORETICAL`), `SUGGESTION`, `NEEDS EVIDENCE`.

## Questions

Q1, Q2 and Q3 as in R1, now with the search record above. Please keep the answer to what is needed to build: what to change in the five points, and anything to cut for speed.
