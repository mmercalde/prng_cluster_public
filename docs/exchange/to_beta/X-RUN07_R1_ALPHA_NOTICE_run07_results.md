# X-RUN07 R1 - Alpha notice: run07 results

2026-12-13 PST. From Team Alpha (lead), by the owner's request. To Team Beta. A notice, not a review request. Reply in a few lines: acknowledge it, and note anything in the result document you see differently. No objections or rulings are asked for.

run07 ran on 2026-12-13: the first real Steps 0-6 run on main since Run 3 of 12-08, at 69d3542. Result document on main in 2133231: docs/drafts/run07_v1/RUN07_SERIES_RESULT_20261213.md.

Form: Run 3's, three chained one-trial runs (U-34 still open), same post-B cut and pinned first trial (W12 O1434 midday 0.30/0.30), on three new chunks of 2^28 from 3,221,225,472. Survivor cap: owner one-off with the gate figures, as on 12-08.

What it showed:
- Steps 0-6 passed end to end on the code landed since Run 3, including the one-dataset package (Steps 3-6) and B94 option D (Step 5).
- B94 option D behaved as designed on its first real run: each family's sidecar in its own folder, a sidecar_sha256 per family equal to its file, the winner published after the hash check, no [B94] stops.
- The pinned trial gave 12,436 survivors (Run 3: 12,424). A sampled trial gave survivors for the first time on this path (1,777), so Steps 2-6 took 14,213 rows from two runs.
- Known items seen again, recorded: B122 (trial-history counts 0), U-38 (B123), a repeated value in the pool (Chapter 7 B3).

Limits (section 9): the walk-forward gate and the B109 loop-back were not exercised (loop mode only; switch off), and the pool cannot be graded on this cut (no draw after 2026-02-26). One frozen pass.
