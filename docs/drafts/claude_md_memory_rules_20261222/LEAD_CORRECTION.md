# Lead correction to the s578a package (2026-12-22, about 7:50 PM)

Base: bf44bc3. s578a wrote the last sentence of the VM101 entry of CLAUDE.md section 3a from the 7:04 PM block, point 10 (two Gemini jobs at once, owner 7:16 PM, RF:5006-5009). The owner withdrew that at 7:33 PM, in the lead's chat: "Gemini stays one job at a time." (RF:5033-5035). The lead replaced that one sentence by hand. Nothing else in s578a's edit changed.

Removed:

Two Gemini jobs at once are allowed (owner ruling, 2026-12-22
  7:16 PM, RF:5006-5009; it replaces "one Gemini job at a time" of 2026-12-21 5:47 PM): each has its own run folder
  and its own worktree, and the quota is read before each launch and stated as "used" and "left".

Put in its place:

Gemini runs one job at a time (owner ruling, 2026-12-22
  7:33 PM, RF:5033-5035: "Gemini stays one job at a time."; it withdraws the two-at-once allowance of 7:16 PM,
  RF:5006-5009); the quota is read before each launch and stated as "used" and "left".

`claude_md.diff` and `SHA256SUMS` in this folder were regenerated after the correction. In `READY_claude_md.md` the table row "Two Gemini jobs at once are allowed", the rows on point 10a and 10c, the prior-record label "Two Gemini jobs at once: CHANGES A RULING" and the Gemini line under "Contradictions" describe the sentence as s578a wrote it; read them with this page. The quota sentence stays (point 10c, RF:5009, not withdrawn). The path `~/tfm_proofs/capjob.sh` (READY point 3) was checked by the lead on SER8: see the landing message.

The file s578a wrote as `prior_record_search.log` is in this folder as `prior_record_search.txt`, same bytes: `*.log` is git-ignored and the landing script cannot add an ignored path. READY_claude_md.md still names it by the old name.
