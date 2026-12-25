# Proof record: the owner's permanent directive (finisher, 2026-12-24)

Documents only, on `1b618e0`. The section stands byte for byte in `CLAUDE.md` and `AGENTS.md` (sha256 `d6c59c13953f2de45840d790eb9a69a2320a716613c2f1a7eeee1b2fc751f265`, checked in the staged tree). Beside the lead's set, row B225's "LANDED this commit" got its hash `1b618e0`, as `scripts/todo_landing_check.py` asks.

**With this text, on VM101, 7:35 PM:** `scripts/todo_landing_check.py` pass; the files that read the to-do list: `tests/test_todo_landing_check.py` 23 passed, `tests/test_proof_select.py` 287, `tests/test_proof_select_measured.py` 34.

**The core list,** on `1b618e0` with documents set 2's text instead of this one (neither changes a program these files use), 7:27 to 7:30 PM: 13 files, 12 green, `tests/test_registry_ll_register.py` red with main's one failure (`A-LL-ARGV`). `tests/test_stage4_miner_launch.py`, which reads a runbook of that set, is green too.
