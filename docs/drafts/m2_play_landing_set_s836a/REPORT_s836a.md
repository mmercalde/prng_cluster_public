# REPORT s836a: M2, the first piece, its landing set (documents only)

## Prior record

**Searches run** on `e08f9ba` (commands and scopes in `READY_m2play_land.md`, first section): the runner's names over the record set, one line on another subject; rows B40 and B41; the set's path names in the tree, 0; the operating design for "idle" and "not built".

| Item | Label |
|---|---|
| The package, its limits, Gemini's findings | ALREADY RECORDED (the inputs) |
| Rows B40 and B41 | ALREADY RECORDED; the notes on them are NEW |
| Two gates of `tests/test_practice_streams.py` go red; the relay's ledger line no longer applies | NEW |
| Anything that changes a ruling | none |

**Not searched:** the test tree as a whole (refused, below), the host, the Kamrui, SER8, the private repository, `logs/`.

## What was done

- First command: `e08f9ba`. `sha256sum -c --quiet SHA256SUMS_lead` in `~/s836a_inputs`: exit 0.
- `package_m2play_land.diff` is byte for byte `m2/package_m2play_s835a.diff`. On a `git archive HEAD` tree, the package, the to-do edit and the ledger edit apply one after another with `git apply --check -v --whitespace=error-all`, exit 0, no offset. `proposed_practice_streams_names.diff` applies after them too.
- The Gemini request and review are unchanged; their sums are those in the ledger row.
- No test and no program of the repository was run. No commit, push, branch or stash; no network; no dataset, pointer, draw or key file was read. The only ledger read is the list of Gemini reviews. No process was killed for memory.

## Blocked or refused

One command was refused: a search of the test tree for files that name the new files or a changed document, or that list all files. Its exclude options named the relay's test files. That step was stopped and not tried another way. The proof list uses item 54's recorded list instead. After the refusal I opened one test file by name, `tests/test_practice_streams.py`, because that list names it. No relay test file was opened.

## For the lead

1. **Two gates go red with the package as it is** (`tests/test_practice_streams.py:835` and `:925`). Either take `proposed_practice_streams_names.diff` (test file only, not run) as a 26th path, or decide otherwise. I left it out of the package because the brief allows no change there.
2. **Have the refused search run**, for test files that name `play_once` or list all files of `scripts/` or `tests/`, and add any hit to the proof list.
3. No path has to be landed by hand, so there is no `HAND_LANDING_m2play.md` (READY, "The landing").
4. The finisher fills `@HASH@` and `@DATE@` in the to-do.

Scratch: one folder under `/var/tmp`, removed. Nothing here measures hit rate.
