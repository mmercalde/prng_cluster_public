# For the attacker of B209, fix round 1 (s753a)

Base `684a0129f09bce667f11a50d07d640e5abfd9cc8`. Apply `package_s753a.diff`; what is new since s740a is `delta_since_s740a.diff`. Line numbers are in the new `utils/owner_notice.py`.

| # | Where | Change | Claim |
|---|---|---|---|
| 1 | `_write_append_and_sync` (1480) | `buffering=0` in the `open` | A failed append never leaves two copies. A short write is the fixed failure and the next call repairs it |
| 2 | `_lstat_or_none` (1189) | `TypeError`, `RuntimeError` caught around the one `os.lstat` | Fixed failure, no cause or context; no error of the caller or the module is hidden |
| 3 | `_ensure_parent_dir` (1294) | the same around the one `parent.mkdir` | the same |
| 4 | `_read_closed_bytes` (1344) | `in_open` flag; the same two errors caught only while `open()` itself runs | An error from the opener or from the read stays raw |
| 5 | `_write_append_and_sync` (1480) | the same flag; the opener is a named function now | An error from the opener or from the write stays raw |
| 6 | docstrings of `append_owner_notice` and `read_owner_notices` | words | True together with the limits in the READY |
| 7 | `tests/test_owner_notice_b209.py` | 4 new tests and 3 helpers | Tests 1 and 3 are red on s740a's module. The other two guard and are green there |

Worth trying:

1. Any way left to two copies: Ctrl-C at the write, the closer of a cut line, an error in the close.
2. A good notice whose bytes, answer or number of syncs differ now that the write is unbuffered.
3. A `TypeError` or `RuntimeError` that is now hidden and should not be, above all inside `Path.mkdir`.
4. A file left open when `open()` fails after the opener gave it a file.
5. The stand-ins in the new tests: `fail_after_the_disk_took_it` obeys the module's own `buffering`; `open_fails` imitates Python's own close.

Known, not findings: the ten limits in `READY_s753a.md`.

Tools: `tools/duplicate_own_buffering.py`, `tools/my_faults_s753a.py` (F01 to F16, then 10 new), `tools/mutants_s740a_adapted.py`. Usage is at the top of each. The other probes are s746a's and s740a's, unchanged.
