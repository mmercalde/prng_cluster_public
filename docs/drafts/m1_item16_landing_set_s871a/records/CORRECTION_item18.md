# Item 18's page: one sentence corrected (s871a)

Item 18's own page (`READY_lq18.md`, sha256 `4f8abd65…` in Beta's request for item 16) is not in this job's inputs and not on main, so the correction stands here and the page itself was not edited. Gemini's review of item 18 was not among the inputs either; which sentence it named is taken from the job's order.

**Wrong:** a caller that holds the ledger lock calls `_first_seal_decision` and `_sibling_seal_evidence`.
**Right:** it calls **only `_first_seal_decision`**. That function asks `_sibling_seal_evidence` itself, with the ledger bytes it has already read, when the answer would be "open" (`scripts/outcome_known_backfill.py`, the end of `_first_seal_decision`). A second call by the caller would read the files again, and without the "interrupted" setting.

**The same wrong sentence stands in the program,** in the description of `main()` in `scripts/outcome_known_backfill.py` ("Under the held ledger lock, call …"). It is a comment, no program does it, and this job changes no program line: for the lead. Smallest correction: strike "and `_sibling_seal_evidence`".

Item 16's loop calls neither: it asks `pool_contract.classify_first_seal` (`agents/watcher_loop.py`, `_backlog_open`).
