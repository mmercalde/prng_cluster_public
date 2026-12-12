# Gemini (Google Antigravity CLI) in TFM — owner ruling and how to run it

Recorded 2026-11-26 06:40 PST by the lead (Claude, Team Alpha). Updated 2026-11-26 08:40 PST by the Gemini-integration session: the relay landed (`7f28109`), so reviews now go through it. Verbatim ruling: `~/distributed_prng_analysis/logs/e2e_session/OWNER_RULING_gemini_role_20261126.txt` on VM101.

## Ruling (owner, 26 Nov 06:34–06:35)

Owner: "Sounds like its a decent coder but like beta without specific instructions to focus runs OCD" — "yes- record that in our documets-".

- **Role:** Gemini is an **occasional second reviewer on chosen items** (for example an extra pass before a landing, or when Beta and the lead disagree). Michael decides; Beta stays the standing reviewer; Gemini's reviews are not binding, like Beta's.
- **Read-only, locked down** as in the trial (below).
- **Does not write code that lands, for now.**
- **Prompts are tightly scoped**, because it widens loose goals (as Beta does without specific instructions):
  1. name the exact gap or question, and what is out of scope;
  2. ask for the smallest change or the specific finding, with a size limit;
  3. require it to check that existing gates really compare something (non-vacuity);
  4. ask it to list what it chose not to handle;
  5. keep the line "Never commit or push, never launch any pipeline" and "do not edit any file" for reviews.

## How to run a review — USE THE RELAY (from `7f28109`, 26 Nov 08:34)

Owner direction 07:37–07:41: the layout must be consistent with Codex, and Claude or Claude Code must be able to call Gemini the way it calls Codex, as a **separate command, not a flag**.

```
python3 scripts/gemini_relay.py --request docs/exchange/to_gemini/X-<id>_R<round>_ALPHA_<TYPE>_<topic>.md
```

- Rules: `docs/exchange/GEMINI_RELAY_PROTOCOL.md`. Short forms: `CLAUDE.md` "Gemini reviews", `AGENTS.md` §8.
- Request: same layout as a Beta request (`AGENTS.md` §5: `## Prior record`, base commit, files, numbered questions), in `docs/exchange/to_gemini/`, plus one required line: `- Owner approval: Michael, <date time>, "<his words>"`. No such line, no run. Michael chooses every item.
- Reply: `docs/exchange/from_gemini/X-<id>_R<round>_GEMINI_REVIEW.md`, written by the relay from Gemini's answer. Ledger: `docs/exchange/GEMINI_LEDGER.md`. Log: `logs/gemini_relay/`.
- Same verdicts and exit codes as `beta_relay.py` (0 received, 2 unavailable, 3 boundary violation, 4 refused, 5 malformed). `beta_relay.py`, its protocol, ledger and folders are unchanged.
- What the relay does itself: builds the review copy from the working tree it is run from (tracked + untracked-not-ignored, no commit; leaves out `from_beta/`, `from_gemini/` and the ledgers) under `~/gemini_reviews/<thread>_R<n>_<time>/repo`; writes the lockdown (the trial's rules word for word, plus the TFM tree by name) and passes it with `--settings`; runs `agy` in `--mode plan` with a **fixed prompt carrying the five prompt rules**; checks the copy is unchanged; checks the positions table; records denied actions, tokens and every command Gemini ran (`commands.log` in the run folder).
- **No Gemini position holds a commit.** The session reads the reply in full and verifies each finding before reporting it. Nothing from Gemini goes to `DEFERRED.md`.
- The live tree is not snapshotted, so other sessions may work while the Gemini relay runs. (The Beta relay still needs a quiet tree.)
- Landing a Gemini exchange round: `owner_land.py --exchange` knows only Beta's folders, so use `--manifest` until that is extended.

**Proof run, 26 Nov 08:03–08:12 (owner approved 08:02; scratch clone, not in the repo):** the trial's planted bug (`hours`→`minutes`, `training_health_check.py:924`) sent through the relay as `X-GEMRELAY-T2 R1`. Verdict `REVIEW RECEIVED`; planted bug found with the correct consequence; answer in Beta's positions-table format; G-1 named as already recorded; 9 findings and a "Not handled" list; 0 denied actions; copy unchanged; 10 read commands; **477,909 tokens, 495 s** (the trial's single-file version was ~109k: the relay gives Gemini the whole repo copy and it reads the project rules first). Its first finding was against the request's own prior-record search (too narrow), per `AGENTS.md`. Its other seven code findings are **unchecked**. Files: `~/gemini_relay_dev/repo/docs/exchange/{to_gemini,from_gemini}/` and `~/gemini_reviews/X-GEMRELAY-T2_R1_20261126-080349/` on VM101. After that run one line was added to the fixed prompt (plain `path:line` references, no links); that line has been through the test suite only, not a live Gemini run.

**Tests:** `python3 -u tests/test_gemini_relay.py` — 21 gates, 11 mutants, 1 hygiene check; 33/33 on the landed commit in a fresh clone on VM101 and in a clone of the public repo. Fake `agy`; spends no quota.

## Why this role (trial, 26 Nov — full record in `claude/TFM_SESSION_HANDOFF_20261125.md` §6)

- Test 1, known bug (pre-Q5 ch14 landing test): found all three Beta R3 Q5 points, plus ~12 more (unchecked).
- Test 2, planted bug (`hours`→`minutes` in `training_health_check.py:924`): ranked #1, correct trigger; also two real new findings in switched-off code (registered as G-1, G-2 in the handoff §3).
- Test 3, coding (LL-6 no-write gate): 13/13 gates, 11/11 mutants, reproduced by the lead. But: kept the Step 6 log comparison that compares **0 lines** (vacuous; our landed fix caught it); snapshots all of `/tmp`, `/var/tmp`, home dirs and the whole repo — likely false failures on a shared VM101 (inferred, not run); injects `sitecustomize.py` into children; +736/−278 lines; ~970k tokens and ~39 min.
- Headless quirk: when it backgrounds a command, the session ends and the job is killed; resume with `--conversation <id>` and tell it to run in the foreground.

## CLI facts (VM101)

- CLI: `~/.local/bin/agy` (1.5.18), signed in as the owner's Google AI Pro account; token `~/.gemini/antigravity-cli/antigravity-oauth-token` — never read it. Owner's own `settings.json` is not changed; every run passes `--settings <file>` (session only).
- Trial lockdown files (kept as the trial record, not used by the relay): `~/agy_trial/setup/trial_settings.json`, `trial_settings_review.json.t1b`, `trial_settings_t3.json`. Deny rules match commands as typed — not a cage.
- Rules learnt: no relative paths in rules (`write_file(.git/)` broke the sandbox); headless `--mode auto` is not available on this account; anything needing approval is soft-denied (exit 0) — the relay reports `denied_actions`, but agy's output does not say which command was denied; deny reading `~/agy_trial/keys`, `/tmp` and any answer material.
- Output shape: `--output-format json` gives one object (`conversation_id`, `status`, `response`, `duration_seconds`, `num_turns`, `usage`, and `denied_actions` when any). `stream-json` gives one line per event (`init`, `step_update` with the command in `tool_info.parameters.CommandLine`, `result`). The relay uses `stream-json`.
- By-hand command shape used in the trial (superseded by the relay; do not use for reviews):
  `cd <copy> && nohup agy -p "$(cat prompt.txt)" --settings ~/agy_trial/setup/trial_settings_review.json.t1b --mode plan --model gemini-4-hydrogen-xhigh --output-format json --print-timeout 40m > out.json 2> err.txt &`

## Cost

Flat Google AI Pro plan; quota, not money. Gemini models share a weekly and a 5-hour limit; use is proportional to token cost (Hydrogen xhigh is expensive; Flash/Neon/Carbon cheaper, not yet tested for quality). **AI credits are not enabled** — no paid fallback; leave it off. Check in `agy`: `/usage`, `/credits` (the relay cannot read the remaining quota; it records tokens per review). After trial tests 1–2 + probes: weekly 95% left, 5-hour 85% left; whole trial ≈ 1.67M tokens; relay proof run ≈ 0.48M more. Antigravity also offers Claude Opus/Sonnet 5.5 and GPT-OSS on the same plan (separate quota group) — not used for TFM; agent work stays on `api-agent`.
