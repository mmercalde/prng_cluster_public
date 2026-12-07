# X-B39-S149 R1 — Alpha design review request: remove the [S149] per-trial NPZ write (TODO B39)

- Thread: X-B39-S149, round 1, type DESIGN (no code written yet)
- Base commit: `1af34ab` (main)
- Owner approval: Michael, 2026-12-06 16:20 PST, "Put this fix in front of beta first. But I think my tokens are spent for the 5 hr window. I want this put in front of another model before we begin. Can we relay to.gemini or DeepSeek? They can sub for codex this time"
- Reviewer stands in for Beta (Codex) for this item only.

## Prior record

Searches run by Alpha (read-only, on a clone of `1af34ab`):

1. `grep -n "S149" docs/TODO_CONSOLIDATED.md` → row **B39** (`docs/TODO_CONSOLIDATED.md:200`): the `[S149]` writer
   (`window_optimizer_bayesian.py:232-300`) writes the two finalizer-owned names as regular files when a trial has 1 to 9
   survivors; the finalizer then raises `PublicationError`; workaround `PRNG_FLUSH_EVERY=1`; "Next: code fix, Beta before
   commit (Step 1 launch path)". Status: OPEN. This request is that fix.
2. `docs/SESSION_CHANGELOG_20260321_S149.md` §3 (`:58-75`): why S149 exists — survivors were only written at the end of a
   50-trial run, so a crash lost them; S149 writes an atomic per-trial NPZ.
3. `window_optimizer_integration_final.py:395-445` (D6.1 comment block and `_FINALIZER_ALIAS_NAMES`): since D3.5 the two
   names are compatibility symlinks owned by the finalizer; the crash-protection snapshot moved to
   `.s172_checkpoint/<run_id>/` and may never resolve to either name.
4. `window_optimizer_integration_final.py:300-310`, `:755-770`: the D6 flush runs when at least `PRNG_FLUSH_EVERY`
   (default 10) new bidirectional records arrived, then clears the in-memory list; `:880-900`
   `_checkpoint_finalizer_input` hands the finalizer the snapshot plus the remaining tail.
5. `utils/run_finalizer.py:1395-1415` `_bootstrap_root_aliases`: a regular file at either name → `PublicationError`.
6. `grep -rn "bidirectional_survivors_all.npz\|bidirectional_survivors_binary.npz" --include=*.py` (excluding tests,
   docs, one-off `apply_*`/recovery scripts): within Step 1 the only writer besides the finalizer is the S149 block; readers
   are Step 2-3 preflight/preload (after Step 1, through the symlink) and WATCHER's missing-file message.
7. Live evidence, run `run06r2_20261206` (VM101, 2026-12-06 15:46): `logs/gate12_20261206_154222.log:306`
   `[S149-CKPT] Trial 0: NPZ checkpoint written (1 total, +1 new seeds)`; `:343` 1 raw bidirectional candidate;
   `:375` `PublicationError ... exists as a regular file`. Run `run06r1b_20261205` (12,323 bidirectional rows): no S149 line.

Not searched: the private state repo; Beta's exchange folders.

## Files under review

- `window_optimizer_bayesian.py:232-300` (the S149 block inside `create_incremental_save_callback`)
- `window_optimizer_integration_final.py:300-310, 395-445, 755-900, 3930-3960`
- `utils/run_finalizer.py:1395-1415`

## Proposed change (Alpha)

1. Replace the S149 write block (`window_optimizer_bayesian.py:233-300`) with one log line, e.g.
   `[S149-CKPT] skipped: the finalizer owns bidirectional_survivors_{all,binary}.npz; crash protection is the D6 snapshot`.
   Nothing else in the callback changes (the config save above it stays).
2. No forced flush. Survivors of a trial stay in `survivor_accumulator['bidirectional']` and reach the finalizer through
   `_checkpoint_finalizer_input` at the end of Step 1, as in run 1. Accepted loss, to be a TODO row: a crash mid-Step-1
   loses an unflushed tail of fewer than `PRNG_FLUSH_EVERY` records (already true today for the tail of every large run).
3. Test (CPU, seconds): drive the callback with an accumulator holding 1 and 9 bidirectional records in a temp run root
   that has the finalizer's two symlinks; assert both names are still symlinks with the same targets afterwards and no
   regular file appears; a mutant that restores the old write must make the test fail.

## Questions (answer only these)

1. Is removing the S149 write sufficient to stop `PublicationError` for a trial with 1 to 9 survivors? Is any other Step 1
   path able to write either name as a regular file?
2. Does anything during Step 1 (including the D6.2 resume path) read the S149 files, so that removing them loses data or
   breaks a resume?
3. With the S149 write gone, does the finalizer still receive every bidirectional record of the run (snapshot + tail) in
   both the flush-on and no-flush-context cases?
4. Is the proposed test a real comparison (would it fail on the current code at `1af34ab`)? Name any gap.

Out of scope: threshold choice, Steps 2-6 behaviour with few survivors, the flush threshold itself, anything else in
`window_optimizer_bayesian.py`.
