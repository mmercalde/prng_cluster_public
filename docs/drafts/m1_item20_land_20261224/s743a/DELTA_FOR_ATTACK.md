# For the attacker (s743a, base `b7c5e93`)

Read `delta_since_s729a.diff`; the rest of the package was attacked twice and is unchanged. Claim to break: **no failing lookup of `.previous_diagnostics.json` lets a run report success with a wrong count, or changes the file.**

Look at these first:

1. **Found, then gone.** The check before the lock finds the file, and the read under the lock gets a real "not there". That starts over, by the rule that a truly absent file does. Can an ordinary run cause it? I found no program that removes the file.
2. **Is "not found" always true absence?** `_lstat_previous` trusts that one error. Think of a deleted working folder or a remount.
3. **The rewritten "output is the same file" check** (`_check_previous_paths`). It now compares with one stored lookup instead of `samefile`. Try names, symbolic links, hard links and the lock, and a rename by another run between the two lookups.
4. **The message after a hidden error.** `load_json_safe` still uses `exists()`, so the text can say "Required file not found" for a storage error. Is it misleading enough to matter?
5. **Sealed route.** A failed lookup under the lock comes after the grade is written. I did not run this route with the fault. Check the retry.
6. **The daemon.** A failure before the cycle keeps the draw; one inside the cycle loses it (L1). Is that stated fairly?
7. **The tests' fault hook.** It replaces `os.stat` and `os.lstat` in the child process. A lookup by another route (`open`, `os.replace`) is not covered by it.
8. **M7 in `outputs/mutants.txt`** was stopped by a daemon test first. The dangling-link tests catch it too (`outputs/m7_taken.txt`).

To repeat: make `git archive` trees `base`, `old` (s729a package) and `new` (this package) in one scratch folder, then `python scripts/mutants.py SCRATCH`, `before_after.py`, `daemon_read_fault.py`; `run1.py` runs one test file.
Not run by me: the three VM101 files, and the other test files that import a changed file.
