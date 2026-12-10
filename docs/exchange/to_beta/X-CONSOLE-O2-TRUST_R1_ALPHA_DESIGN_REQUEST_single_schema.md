# X-CONSOLE-O2-TRUST R1 - Alpha to Beta: stop the attack/fix loop on O2 trust; one shared schema

## Prior record

- **Contract:** `docs/research/console/O2_OBSERVATION_CONTRACT_v1.md` (on main; v1.3, 32-bin weight histograms). Plan and progress: `docs/research/console/O2_IMPLEMENTATION_PLAN.md`, `O2_PROGRESS.md`. Owner rules (2026-12-08): a record that is not original_verified, or that breaks the contract, must never be served or shown as trusted; plain language first.
- **The O2 code is not on main.** It lives in agent worktrees on VM101; staged copies (read-only for you) are under `/tmp/s173_in/{t,r,v}/observation_console` (lane T server and extractor, receiver, page as of the round before s173) and the s173 outputs in `/home/michael/.local/state/api-agents/worktrees/20261209-15394*-s173*`.
- **Rounds today (all reports on VM101, read-only):** lane T (`serve.py`, `ingest/extract_step5.py`): attack s165d, fix s167a, attack s168a (1 BLOCKER), fix s169a, attack s171a (2 BLOCKER), fix s172a (exact-match schema), attack `/tmp/s173a_ATTACK.md` (3 BLOCKER, 3 MAJOR). Receiver: fixes s167b, s171b, s173b (`/tmp/s173b_REPORT.md`, single admission path, not yet attacked). Page (`static/app.js`): fixes s166a, s170c, s173c (`/tmp/s173c_REPORT.md`, deny by default, 33/33 mutants caught, not yet attacked).
- **Labels:** the problem is ALREADY RECORDED in those reports. NEW: Alpha's diagnosis and proposal below. CHANGES A RULING: none.

## Request

- Date 2026-12-09. From Team Alpha to Team Beta. **Review class: design** (no code under review; nothing to commit). Base `87b643a`.
- **Owner's words, 2026-12-09 16:20:** "get with beta on this and come up with a solution fast. We have spent too much time on this". Please answer for speed: the smallest design that ends the loop.

### Alpha's diagnosis

Four lane T rounds each fixed the listed record shapes; each attack found new ones. s173a shows why it cannot converge: there is no machine-readable contract. The extractor, the server and the page each hand-code their own reading of the contract text, so they disagree. Examples from s173a: the server's exact-match check covers some sections but not `measurements` or `series_identity` (BLOCKER); the server refuses records the page writes exactly as the contract shows (MAJOR); extractor and server disagree and whole records drop (MAJOR); the pre-v1.3 backfill path still serves a stripped record as trusted (BLOCKER); two free-text wording regexes still leak (BLOCKER).

### Alpha's proposal (for your objection or improvement)

1. **One schema file** generated once from the contract: `observation_console/schema/o2_v1_3.schema.json` (JSON Schema, `additionalProperties: false` everywhere, enums for every status word, version pinned to `o2.v1.3`). The contract text points to it; where they differ, the schema file is corrected and the owner told.
2. **The extractor validates what it writes** against that file and refuses to emit a non-conforming record (with a reason). **The server validates every record** against the same file before any trust decision; failure means excluded, with the validator's path and reason. **The page** is already deny-by-default (s173c): it shows trusted only on the server's exact trusted verdict.
3. **Cross-field rules** the schema language cannot express (NN width chaining, bias length, histogram counts vs bins, original_verified and cache_verified both true) live in one small Python module used by both extractor and server, each rule with a test.
4. **No backfill to trusted.** Pre-v1.3 records are shown as "older record, not verified" and never trusted. The free-text wording guard goes away: free text is displayed, never used for a trust decision.
5. **Test once, by construction:** a fixture set generated from the schema (each required field removed, each enum replaced by an unknown word, each type swapped) must all be refused; the contract's own example records must all pass. One final attack round, then land.

## Questions (three)

Q1. Is the diagnosis right: the loop comes from three hand-coded readings of a prose contract, not from careless fixes? Is there a cheaper way to end it?

Q2. Does the proposal close the s173a BLOCKER classes as classes? Name any trust path it leaves open (for example the receiver's metric records, the cache manifest, or the index), and any part you would cut for speed.

Q3. Is "older record, not verified, never trusted" for pre-v1.3 records consistent with the contract and the owner's rules, or does the contract require a different handling?

Allowed answers: `NO OBJECTION`, `OBJECTION` (with `LIVE` or `THEORETICAL`), `SUGGESTION`, `NEEDS EVIDENCE`.
