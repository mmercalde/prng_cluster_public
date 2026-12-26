# REPORT s786a: item 62, the boot message tried again, added to the paper (documents only)

## Prior record

**Base check.** `git rev-parse --short=7 HEAD` gave `4128f4f`, as the brief requires. Inputs: in `~/s786a_inputs`, `sha256sum -c --quiet SHA256SUMS_lead` gave rc 0 and no output. Both files matched: `paper/ITEM62_BOOT_FIX.md` `0903054e…` and `paper/REPORT_s782a.md` `dabbfcdf…`.

**Searches run** (worktree `4128f4f`, `/bin/grep` so that .gitignore hides nothing):
1. Pattern `boot.notify|boot_notify|cluster-boot-notify|boot Telegram|boot message|retry-connrefused|--retry` (case-insensitive), file counts per scope:

   | Scope | Files hit |
   |---|---|
   | `docs/PROJECT_FILE_CATALOG.md` | 1 |
   | `docs/TB_RULING_*` | 0 |
   | `docs/TB_RULING_REQUEST_*` | 0 |
   | `docs/PROPOSAL_*` | 0 |
   | `docs/CHAPTER_*` | 1 (`CHAPTER_13_AUDIT.md`) |
   | `docs/*_AUDIT.md` | 1 (the same file) |
   | `docs/TODO_CONSOLIDATED.md` | 1 |
   | `docs/BACKLOG.md` | 0 |
   | `docs/LEADS.md` | 0 |
   | `docs/exchange/` (recursive) | 0 |

   I read the hit lines: TODO `:287, :363, :869, :1021`; CHAPTER_13_AUDIT `:381, :549` (VM101's units only); catalog `:809-811`.
2. `/bin/grep -rln -E "update_boot_notify_v2|install_boot_notify_amd|install_boot_notify_pzeus|scripts/cluster_boot_notify" --include=*.md --include=*.sh --include=*.py --include=*.txt .`. This found 11 files. I read the hits in `SESSION_CHANGELOG_20260719_TELEGRAM_PROXMOX.md` (whole), `FLEET_STATE_REQUIREMENTS_v1.md` (`:230-275, :556-595`) and `SESSION_CHANGELOG_20260801_RESOLVED_EXECUTION_SET.md` (`:74, :259, :347`).
3. `/bin/grep -rn -l "is-system-running\|systemctl --failed\|list-units --failed"` over `*.md`, `*.sh` and `*.py`: no hits. Nothing in the repository reads a failed unit.
4. `/bin/grep -rn -i -E "ifupdown2|pve-manager/|proxmox ve [0-9]|bookworm|bullseye|pveversion" docs`. This found PVE 8.4 (`docs/LLM_INFRASTRUCTURE.md:15`; REGISTER `:2231, :2235`).
5. `/bin/grep -n -i -E "pct (start|reboot|stop)|veth|CT100|container" docs/RUNBOOK_NETCONSOLE_REARM.md`, and a docs-wide search for netconsole next to `pct start` or veth. This found the bring-up order "netconsole re-arm, `pct start 100`" (`TFM_SESSION_HANDOFF_20261118.md:42`; `TFM_SESSION_HANDOFF_20261206_ADDENDUM_18.md:16`).
6. `/bin/grep -rln -i "item62\|item 62" docs`: only this folder. Item 62 is in the advisor's list, outside the repository.

**Read whole or in the named range, as the brief asked:**
- `scripts/install_boot_notify_amd.sh` (whole, with the unit at `:104-117`);
- `scripts/update_boot_notify_v2.sh`, `scripts/install_boot_notify_pzeus.sh` and `scripts/cluster_boot_notify.sh` (whole);
- `docs/TELEGRAM_NOTIFICATION_SYSTEM_REFERENCE.md` (whole, with lines that look like tokens filtered out);
- DIAG `:100-187`;
- `docs/TFM_SESSION_HANDOFF_20261202.md:93-101, :148`;
- the two input files (whole).

**Documents that already record the subject:**
- The DIAG of 12-01 (F6, F7, next step 3, `:108-131, :181-187`): the fault and the retry proposal.
- Handoff 12-02 `:98, :148`: the fix waits for the owner's yes. He gave it 2026-12-24 12:02 PM ("yes-all 3-", quoted in the brief).
- TODO `:287` (A15): "boot-notify DNS failure on every boot"; TODO `:1021`: old row "Telegram boot-notify hardening on all rigs".
- Changelog 07-19: what was installed, and with which scripts.
- FLEET_STATE `:254-258`: the CT copies are v2 (md5 `320c02fb…`). `:584-588`: the host copies were never checked.
- The first paper (input).

**Labels:**

| Item | Label |
|---|---|
| The host boot message fails on DNS during the link drop; one try; always exit 0 | ALREADY RECORDED (DIAG F6, F7; TODO :287; handoff 12-02 :98) |
| A retry is wanted, owner's yes | ALREADY RECORDED (DIAG :181-187; handoff :148; owner 12-24 12:02 PM, in the brief) |
| The hosts most likely run the v2 text of `update_boot_notify_v2.sh`, md5 `320c02fb…`, equal to the CT copies | NEW as an inference (changelog 07-19 plus FLEET_STATE :256-258 plus my md5 of the heredoc); the host copies are UNVERIFIED |
| `--retry-connrefused` does not cover fast failures (exit 6 or 7), so the change uses `--retry-all-errors` | NEW (man curl; measured with `file://`) |
| `--max-time` covers one try and `--retry-max-time 100` is the end | NEW (man curl) |
| Exit 1 after the last failure, with one journal line of the script's own | NEW. It replaces the DIAG proposal's "keeping the always-exit-0" (a proposal, not a ruling). It does not touch FLEET_STATE's "never blocks anything": the unit is only wanted |
| The paper's netconsole part, Block A, the telemetry choice | ALREADY RECORDED (first paper; unchanged apart from the additions named below) |
| Netconsole armed before CT100 joins `vmbr0` | ALREADY RECORDED as the bring-up order (handoff 11-18 :42; addendum 18 :16) |
| Repository copies corrected: `install_boot_notify_amd.sh:93`, `update_boot_notify_v2.sh:45` | NEW (diff only, not applied) |
| Anything that changes a ruling | none |

**Not searched:**
- the hosts themselves (no login, by the brief), so the deployed script, unit, curl version and network tool are unknown until Block A comes back;
- ser8 archives; the private repository; claude.ai project files;
- the main tree's `logs/`, including the owner ruling files;
- the owner's Telegram chat.

## What was done

1. **What the hosts most likely run.**
   - The unit is from `install_boot_notify_amd.sh:104-117`.
   - The script is the v2 text of `update_boot_notify_v2.sh:10-50`. The changelog of 07-19 says the same script went to hosts and CTs. My md5 of that text is `320c02fbad9c03b04cdc556193564c1c`, the same as all three CT copies (FLEET_STATE `:256-258`). The installer's v1 text gives `90c3f6c5…`. Both have the same `curl` line.
   - Not known: any host copy (never read or hashed), `.155`'s boot message (never looked at), the hosts' curl version and whether they use `ifupdown` or `ifupdown2`. Block A now prints all of these.
2. **The change**, from `man curl` on VM101 (curl 7.81.0; excerpts with the full rendering's sha256 in `curl_man_excerpt.txt`):
   - **A name-lookup timeout counts.** It is exit 28 "Operation timeout", and `--retry` retries "a timeout".
   - **`--max-time 8` covers one try.** The man page says to use `-m, --max-time` "to limit a single request's maximum time"; `--retry-max-time` limits the retries.
   - **The record's proposal is not enough.** It retries timeouts for about 1 minute, but not a fast "could not resolve" (6) or "no route" (7).
   - **Measured, nothing sent** (`curl … --retry 25 --retry-delay 1 --retry-max-time 3 file:///nonexistent_s786a`):

     | Flags | Result |
     |---|---|
     | `--retry` alone | rc 37 after 0.009 s |
     | with `--retry-connrefused` | rc 37 after 0.007 s |
     | with `--retry-all-errors` | rc 37 after 3.01 s, 4 tries, one `curl: (37)` line each |

   - **The new line:** `--retry 25 --retry-delay 5 --retry-max-time 100 --retry-all-errors`, wrapped in a one-line function. After the last failure the function writes one journal line of its own and exits 1. The worst case is about 113 s.
   - **The unit stays as it is.** `Type=oneshot` has no start time limit (`man systemd.service`).
   - **Exit 1 harms nothing on the host** (paper §3). The unit is only wanted by `multi-user.target`; it has no `OnFailure=` or `Restart=`, and search 3 found no reader of a failed unit. The visible effects: `is-system-running` says `degraded` on such a boot, and an installer's final test step (`set -e`, `bash "$SCRIPT"`) would stop with an error after everything is written.
3. **The paper, whole.**
   - Block A gains seven lines: the script's md5, its `curl` line with `bot…` hidden, the unit, its type and time limit, what waits for it, this boot's journal, and the curl version.
   - **Block B and the undo are one file per host,** six in all. Each changes 3 lines in 3 files and stops without a change when the `curl` line is not exactly the expected one.
   - Block B also stops if the unit has a start time limit, if `pve-guests` or `pve-container` waits for it, or if this curl lacks `--retry-all-errors`. It prints the sha256 of each copy and each new file.
4. **The repository copies** (the brief's point 4):

   | Copy | Still used? | In `repo_line.diff` |
   |---|---|---|
   | `install_boot_notify_amd.sh:93` | yes: the full install on hosts and CTs (changelog 07-19) | yes |
   | `update_boot_notify_v2.sh:45` | yes: the script-only patch that wrote the v2 the hosts run | yes |
   | `install_boot_notify_pzeus.sh:62` | used for pzeus | no: a different host, not in the owner's yes |
   | `scripts/cluster_boot_notify.sh:64` | the NVIDIA variant; VM101 runs a 690 B P2V-inherited copy, not this file (FLEET_STATE `:259`); no record that this file is deployed anywhere | no |

   Checks on the diff: `git apply --check` passes on HEAD copies, and `bash -n` passes on both patched files. The corrected `update_boot_notify_v2.sh` writes byte for byte the script that Block B leaves (t11). Not applied.
5. **Review as a reader who did not write it.** Three findings, all corrected:
   - **Network.** No line of Block B can leave a host without network at the next boot. The post-up line always ends with 0, and the address is set before `post-up` runs. The boot-message change does not touch the network. The one new ordering I suspected (netconsole armed before CT100's veth joins `vmbr0`) is the recorded bring-up order, so it is not new.
   - **`ifquery`** is shipped by both `ifupdown` (with `ifup`) and `ifupdown2`. This is mine, from the packages and not from the record. Block B checks it and stops without it.
   - **Next boot.** The first paper said "takes effect at the next boot" only inside Block B's output. The new paper says it in its opening paragraph, in Block B's header, and in Block B's last two output lines.
   - The first paper also left b and c as "the same block with the name changed". They are now whole files.

## Tests (my own text only, on made-up copies; log `TRIAL_LOG.txt`, harness `trial_harness.sh.txt`)

**Set-up.**
- Scratch folder `/tmp/s786a_scratch`, outside every repository.
- Stand-ins for `hostname`, `systemctl`, `ifquery` and `curl`. The curl stand-in logs its arguments and sends nothing.
- Made-up files: a modules-load file, an options file and an interfaces file, plus the v2 script exactly as `update_boot_notify_v2.sh` writes it.
- In the test copies, only the path-definition lines were re-pointed: 2 lines in Block B and 1 in the undo, checked by `diff`.
- The `git init` for `git apply --check` was in scratch.

**Results.** 54 of 54 checks passed. Per host:
- `bash -n` on both files;
- wrong host: STOP;
- right host: DONE, with diff counts showing exactly 1 line replaced, 1 line added and 1 line replaced, the post-up line directly under `iface vmbr0 inet static`, and no token in the output;
- the changed script with curl failing (28): exit 1 and exactly one failure line; with curl working: exit 0;
- second run: STOP;
- undo without a stamp: STOP; undo with the stamp: all three files byte-equal to the originals;
- `ifquery` failing after the edit: all three put back byte-equal;
- the curl line edited by hand: STOP;
- a unit time limit: STOP;
- an old curl: STOP;
- `pve-guests` waiting for the unit: STOP;
- reinstall equivalence (t11).

**Blocks tried through DONE or UNDONE: 6 of 6.** No repository program, network, ssh or real message. The scratch folder is removed (below).

## Counts

- New files on a host: **0**. There are three dated copies `*.bak_item62_<D>` per host, which nothing reads.
- Lines changed per host: **3**, one in each of three files:
  - `/etc/modules-load.d/netconsole.conf`: 1 line commented out;
  - `/etc/network/interfaces`: 1 line added;
  - `/usr/local/bin/cluster_boot_notify.sh`: 1 line replaced.
- The boot message alone: 1 line per host.

## Open for the lead

- **Block A first, from all three hosts.**
  - If a host shows a script md5 other than `320c02fb…` or `90c3f6c5…`, read its shown lines first.
  - If it shows a `TimeoutStartUSec` other than `infinity`, Block B stops as written.
  - If `pve-guests` is in the `--before` list, Block B stops as written.
- **The function form of the one line** (`tg_send() {…}; tg_send …`) was chosen so that the change stays one line. A two-line form, changing the `curl` line and the `>/dev/null` line, would read more plainly. That is the lead's choice; the blocks would need regenerating from the templates.

## Files (folder `docs/drafts/m1_item62_boot_fix_s786a/`; proof and scratch: `/tmp/s786a_scratch`, removed at the end)

- `ITEM62_BOOT_FIX.md`
- `BLOCK_B_pve-rig6600{,b,c}.txt`, `UNDO_pve-rig6600{,b,c}.txt`, and the templates they were generated from
- `repo_line.diff`
- `curl_man_excerpt.txt`
- `TRIAL_LOG.txt`, `trial_harness.sh.txt`
- this report
- `SHA256SUMS`

Base: `4128f4ff68dca2a3605b6c1185b99bd9288fb284`.
