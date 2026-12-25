# Your yes for the very first real release: how it is written

**Nothing on this page is due now.** It is for later, after your final go. The real stream is off: the file `configs/real_stream.json` does not exist. Until you add it, the command below is refused with `REFUSED: REAL_DISABLED`.

You write this once, for the first real release only. Later releases need no file.

## 1. Where the file lies

It goes in the folder `data/dataset_staging/approvals/` under the stream's root, the `root` named in `configs/real_stream.json`. If that root is the main tree, the folder is `/home/michael/distributed_prng_analysis/data/dataset_staging/approvals/`.
- **The folder is not there by itself: make it once** (`mkdir`), before you write the file.
- The file must lie directly in that folder, not in a folder below it.
- It must be an ordinary file, not a link, and not a second name of another file.
- Any file name will do, for example `first_release.json`.

## 2. What you write in it

Plain keyboard characters only. A curly quote or an accented letter makes the file be refused.

```
{"words": "Yes, release this first version.",
 "version_id": "<value 1>",
 "sha256": "<value 2>",
 "stage_report_sha256": "<value 3>"}
```

- **words**: your yes, in your own words. It must not be empty.
- **The three values** are copied from the file `daily3_candidate.json` in the stream's root, the version that waits:
  1. `version_id`: the value written after `"version_id"` in that file;
  2. `sha256`: the value written after `"sha256"` in that file (copy the value inside it; it is not the sum of the file itself);
  3. `stage_report_sha256`: the value written after `"stage_report_sha256"`, inside the part `"notes"` of that file.

Then take the sum of your own file: `sha256sum <your file>`. The first 64 characters are the fourth thing you need.

## 3. The command

From the main tree, all on one line:

```
python3 scripts/stage_release.py --root <the root of the config> --stream-id <the stream_id of the config> --real --release --backlog --owner-approval <the full path of your file> --owner-approval-sha256 <the sum from step 2>
```

Do not add `--delay-config` or `--primary-arm`. Both come from the config, and giving them is refused.

## 4. What it answers when something is wrong

| It answers | Meaning | What to do |
|---|---|---|
| `REFUSED: REAL_DISABLED` | the config file is not there | nothing, unless you mean to switch the stream on |
| `REFUSED: RELEASE_NOT_AUTHORISED` | the file is missing, lies elsewhere, is a link, has no words, has a character that is not plain, or one of the three values or the sum does not match | fix the file, take its sum again, and run the same command |
| `REFUSED: REAL_BINDING_MISMATCH` | the root or stream id differs from the config, or an option was given that the config holds | use the config's values and drop the option |
| `REFUSED: STAGE_REPORT_MISMATCH`, `DRAW_NOT_ACCEPTED`, `SLOT_NOT_WRITTEN_DOWN` or `DRAW_BEFORE_ITS_TIME` | the waiting version does not match the report of the fetch that found it | release nothing; ask the lead |
| `REFUSED: REAL_STATUS_INVALID` | the released version is not the one the stream began with, or a pointer is damaged | release nothing; ask the lead |
| `NOT READY: STAGE_AT_WORK` (exit 3) | a fetch is writing at that moment | run the same command again a little later |

Every refusal leaves the released version as it was. A fresh fetch writes a new report, so a file written for an earlier waiting version no longer fits; write a new one.
