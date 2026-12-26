# Item 62: the rig hosts' boot files, corrected: netconsole at boot, and the boot message tried again

Base: `4128f4f` (this version; the first one was written on `d563a51`). It is for the owner, one root console at a time:
`pve-rig6600` 192.168.3.121, `pve-rig6600b` 192.168.3.155, `pve-rig6600c` 192.168.3.163. Nothing here was run on a host.
It adds no new service, script, unit or timer. **Nothing changes until each host's next boot. Do not reboot just for this.**
You paste Block A on all three hosts and send the output back. Then you paste each host's own Block B file once.

## 1. What is wrong and what changes

**Netconsole** (from the first paper, unchanged).
- `/etc/modules-load.d/netconsole.conf` loads the module early in boot, before `vmbr0` exists. Every boot that was checked shows `netpoll: netconsole: vmbr0 doesn't exist, aborting` (`docs/CLAUDE_CODE_REPORT_RIG_GPU_FAULT.md:79-85`; DIAG F5).
- The change comments out that one line. It also adds one `post-up` line to the `vmbr0` stanza of `/etc/network/interfaces`, which sets `dmesg -n 7` and loads the module once `vmbr0` is up. The options file stays as it is.

**The boot message** (new in this version; your yes, 2026-12-24 12:02 PM, "yes-all 3-").
- `/usr/local/bin/cluster_boot_notify.sh` sends one `curl` and then always exits 0. On 12-01, `.121` and `.163` sent no host message. The link dropped for 2.3 s, starting 0.4 s after `network-online.target`. curl gave up after 5 s with `curl: (28) Resolving timed out`. The journal of `.121` shows the same on 4 of 4 boots (DIAG F6, F7, `docs/drafts/rigs_v1/DIAG_rig-6600_20261201.md:108-131`).
- **What the hosts most likely run.** The unit comes from `scripts/install_boot_notify_amd.sh:104-117`: `Type=oneshot`, `Wants=`/`After=network-online.target`, `WantedBy=multi-user.target`. The script is the v2 text of `scripts/update_boot_notify_v2.sh:10-50` (changelog `docs/SESSION_CHANGELOG_20260719_TELEGRAM_PROXMOX.md`: the same script went to hosts and CTs). Its md5 is `320c02fb…`, the same as the md5 measured on all three CT copies (`docs/FLEET_STATE_REQUIREMENTS_v1.md:256-258`). The installer's own v1 text would give md5 `90c3f6c5…`. Both texts have the same `curl` line.
- **What the record does not know.** No host copy of the script was ever hashed or read whole: the fleet audit could not log in (`docs/FLEET_STATE_REQUIREMENTS_v1.md:584-588`). `.155`'s boot message was never looked at. The hosts' curl version is unknown (PVE 8.4 is recorded, `docs/LLM_INFRASTRUCTURE.md:15`, which would mean Debian 12). Block A shows all three.
- **The change: one line per host**, the `curl` line (§3 says why it is not the record's own proposal):
  `tg_send() { curl "$@" || { echo "cluster_boot_notify: no Telegram message sent, curl gave up after its last try (exit $?)" >&2; exit 1; }; }; tg_send -sS --connect-timeout 5 --max-time 8 --retry 25 --retry-delay 5 --retry-max-time 100 --retry-all-errors \`
  The rest of the command (URL, chat id, text, `>/dev/null`) carries on from the next lines as before. The final `exit 0` is reached only after a send that worked.

So each host gets **three lines changed in three files**, each after a dated copy, and **no new file** apart from those copies.

## 2. Block A: read only. Paste on each host and send all three outputs back before any Block B

```bash
hostname; date
grep -n '' /etc/modules-load.d/netconsole.conf
ls -l /etc/modprobe.d/; grep -rn netconsole /etc/modprobe.d/
grep -n -A12 '^iface vmbr0' /etc/network/interfaces; grep -n -i -e netconsole -e '^source' /etc/network/interfaces
dpkg -l ifupdown ifupdown2 2>/dev/null | grep '^ii'; ls -l /sbin/modprobe /bin/dmesg; command -v ifquery
journalctl -b -k --no-pager | grep -i -e netconsole -e netpoll
cat /proc/sys/kernel/printk; grep ^netconsole /proc/modules
systemctl is-enabled rig-power-telemetry.service; systemctl is-active rig-power-telemetry.service; pct status 100
S=/usr/local/bin/cluster_boot_notify.sh; U=cluster-boot-notify.service; ls -l "$S"; md5sum "$S"
grep -n -A4 '^curl ' "$S" | sed -E 's#bot[^/"]*#bot<hidden>#g'; grep -n -e '^set ' -e '^exit ' -e tg_send "$S"
systemctl cat "$U" | sed -E 's#(TOKEN|CHAT_ID)=.*#\1=<hidden>#I'; systemctl show -p Type -p TimeoutStartUSec -p ExecMainStatus "$U"
systemctl list-dependencies --before --plain --no-pager "$U"
journalctl -b -u "$U" --no-pager -o short-precise | tail -6 | sed -E 's#bot[^/" ]*#bot<hidden>#g'
curl -V | head -1
```
No line reads `/etc/cluster-boot-notify.conf`, the file that holds the token. The script itself holds only `bot${BOT_TOKEN}`, and the `sed` hides even that.

What to look for, netconsole: the same as the first paper. The module-load file holds only `netconsole`. The options file is `netconsole.conf` and names `vmbr0` and `6667@192.168.3.177`. There is exactly one `iface vmbr0 inet` stanza and it does not name netconsole. `ifquery` exists. Note the printk number (the record says `3`, `docs/REGISTER_GPU_FAULT_PRIOR_WORK.md:2613`).

What to look for, boot message:
- The md5 is `320c02fb…` (v2) or `90c3f6c5…` (v1). If it is another value, the script was edited by hand, and the lead reads the shown lines before Block B.
- Exactly one line `curl -sS --connect-timeout 5 --max-time 8 \`, then the `-X POST`, `-d`, `--data-urlencode` and `>/dev/null` lines. Then `set -u`, a final `exit 0`, and no `tg_send`.
- The unit as in §1, with no drop-in. `Type=oneshot` and `TimeoutStartUSec=infinity`.
- The `--before` list shows only targets (`multi-user.target`, `graphical.target`, `shutdown.target`), with no `pve-guests` and no `pve-container`: nothing the CT needs waits for this unit.
- The journal shows this boot's `curl: (28) Resolving timed out`, or another curl line.
- curl is 7.71.0 or newer (Debian 12 has 7.88.1).

## 3. Why this curl line (curl's documented behaviour; `curl_man_excerpt.txt`, from `man curl` on VM101, curl 7.81.0)

- **A name-lookup timeout is retried.** `--retry` retries a "transient error", which "means either: a timeout, an FTP 4xx response code or an HTTP 408, 429, 500, 502, 503 or 504". The hosts' failure is exit 28, "Operation timeout", and `--connect-timeout` covers name lookup (F6: "Resolving timed out after 5000 milliseconds").
- **The record's proposal misses fast failures.** If DNS answers "no such host" (exit 6) or there is no route (exit 7), that is not a timeout. `--retry-connrefused` adds only ECONNREFUSED. Measured on VM101 with a local `file://` address (nothing sent): `--retry 25` alone and with `--retry-connrefused` tried once and stopped in under 0.01 s. With `--retry-all-errors` it tried again until the time limit. So `--retry-connrefused` becomes `--retry-all-errors` (curl 7.71.0 or newer).
- **`--max-time 8` covers one try, not all of them.** The man page: `--retry-max-time` limits the time for retries, and "to limit a single request's maximum time, use -m, --max-time". So each try stops after at most 8 s (5 s for the connection), and `--retry-max-time 100` is the end: no new try starts once 100 s have passed since the first try.
- **The end.** The worst case is about 113 s: a try fails just before 100 s, then the 5 s wait, then one last try of up to 8 s. That fits "about two minutes". The unit allows it: with `Type=oneshot` systemd sets no start time limit (`man systemd.service`), and Block B stops if the host says otherwise. The record's proposal would have ended after about 1 minute (6 tries, 3 s apart), and only for timeouts. 25 tries 5 s apart let fast failures also run to the 100 s end. On 12-01 the link was back 2.7 s after the first try, so the second try (about 10 s in) would have found it up.
- **The boot is not held up.** The CT start and the network do not wait for this unit: Block A shows it and Block B checks it. What waits is `multi-user.target`, which systemd orders after every unit it wants (`man systemd.target`). On a normal boot that is about 5 s longer than today. On a boot with no internet it is up to about 2 minutes.
- **After the last failure** the script writes one line of its own to the journal, `cluster_boot_notify: no Telegram message sent, curl gave up after its last try (exit N)`, and ends as a failure: the unit shows `failed`. That harms nothing else on the host. The unit is only *wanted* by `multi-user.target`, it has no `OnFailure=` or `Restart=`, and no program in the repository reads its result (`docs/FLEET_STATE_REQUIREMENTS_v1.md:239-242`). Two side effects:
  - `systemctl is-system-running` says `degraded` on such a boot;
  - curl prints its own `curl: (N) …` line for each failed try, as it does today for the one try.
- **Possible duplicate.** `--retry-all-errors` may send the message twice if Telegram took it but the answer was lost. That means at worst two boot messages instead of none.

## 4. Block B and the undo: one file per host, each pasted whole

`BLOCK_B_pve-rig6600.txt`, `BLOCK_B_pve-rig6600b.txt`, `BLOCK_B_pve-rig6600c.txt`; `UNDO_pve-rig6600.txt`, `UNDO_pve-rig6600b.txt`, `UNDO_pve-rig6600c.txt`.
- Each block checks the host name twice: a wrong host runs nothing.
- It runs in its own `bash`, so a stop never closes your console.
- It checks all three files against what Block A was expected to show. It also checks the unit, the CT ordering and curl's version. **On any mismatch it prints `STOP` and changes nothing.** In particular, it stops if the `curl` line is not exactly the expected one.
- Then it makes the three dated copies (`*.bak_item62_<D>`) and changes one line in each file. It checks the result with `ifquery vmbr0` and `bash -n`. If anything fails after the copies, it puts all three files back.
- It prints the sha256 of each copy and each new file. A v2 script becomes sha256 `ff56a928…` (from `d6aefbaf…`).
- It restarts nothing and sends nothing.
- It prints the date stamp. The undo needs it in its line 5, and it stops if the stamp is missing.

Do not run `ifreload`, `systemctl restart networking`, "Apply Configuration" in the GUI, or the script by hand for this. None is needed.

## 5. The check at the next ordinary boot (no reboot just for this)

One line per host, as root:
```bash
hostname; journalctl -b -k --no-pager | grep -i -e netconsole -e netpoll; grep ^netconsole /proc/modules; cut -f1 /proc/sys/kernel/printk; journalctl -b -u cluster-boot-notify.service --no-pager -o short-precise; systemctl is-active cluster-boot-notify.service; pct status 100
```
Right result:
- No `vmbr0 doesn't exist, aborting` line, and a netconsole start line from this boot.
- A `netconsole` line in `/proc/modules`, and `7` as the printk number.
- For the boot message: `Starting` and `Finished Cluster boot Telegram notification`, `active`, and no `cluster_boot_notify: no Telegram message sent` line. A `curl: (28)` line above `Finished` is fine: it means a try failed and a later one got through.
- `status: running` for CT100.
- **In your Telegram:** one `🟢 ONLINE (HOST)` message from each of `pve-rig6600`, `pve-rig6600b` and `pve-rig6600c`, with this boot's time. The CT messages come separately, as before.

Wrong result: a `no Telegram message sent` line, or a `failed` unit. Then send the journal lines back: they show each try's curl error.
Netconsole still needs the runbook's proof line (`docs/RUNBOOK_NETCONSOLE_REARM.md` §3): `echo "NCPROOF-$(hostname)" > /dev/kmsg` on each host, then on VM101 `grep -a NCPROOF logs/netconsole_all_rigs.log | tail -5`. Three lines should come back, one from each of `.121`, `.155` and `.163`.

## 6. Telemetry (unchanged: your choice)

Rule 5 stops `rig-power-telemetry.service` by hand after each power-on (`docs/RIG_POWER_CONTROL_TUYA_REFERENCE.md:129`). `systemctl disable --now rig-power-telemetry.service` would keep it off after boots. The undo is `systemctl enable --now …`. The record advises keeping it enabled (`docs/CLAUDE_CODE_RUNBOOK_RIG_FAULT_RECORDER_AB.md:51-52`). **One line from you: disable on the three hosts, or keep the hand stop.**

## 7. What is not in the documents (mine), and how you would see it if it is wrong

1. `post-up` in the `vmbr0` stanza runs after `vmbr0` has its address. If wrong, §5 still shows `aborting`.
2. `dmesg -n 7` before the load. If wrong, the printk number is not `7`.
3. `|| true` on the post-up line, and `;` after `dmesg`. The line always ends with 0, so neither ifupdown nor ifupdown2 can mark `vmbr0` failed, and the address is set before `post-up` runs: **the host keeps its network**. If wrong, `systemctl is-failed networking` prints `failed`.
4. `ifquery vmbr0` as the syntax check. Both tools have `ifquery`: `ifupdown` ships it with `ifup`, and `ifupdown2` has its own. This is mine, from the packages; Block A shows it and Block B stops without it. If wrong, Block B stops or puts all three files back.
5. **Netconsole armed before CT100 joins `vmbr0`.** This is not new: the recorded bring-up re-armed netconsole and then ran `pct start 100` (`docs/TFM_SESSION_HANDOFF_20261118.md:42`; `docs/TFM_SESSION_HANDOFF_20261206_ADDENDUM_18.md:16`). If wrong, §5 shows CT100 not `running`.
6. The copy names `*.bak_item62_<D>`. Modules-load reads only `*.conf`, and `/etc/network/` is not sourced, only `interfaces.d/*` is.
7. `vmbr0` stays up during the 2 s `lan0` drop. Only netconsole lines sent during the drop are lost.
8. The GUI's "Apply Configuration" may rewrite `/etc/network/interfaces`; whether it keeps a `post-up` line is not recorded.
9. The exact wording of the netconsole start line is not in the record.
10. **The curl line** (§3): `--retry-all-errors`, the 100 s end and exit 1 after the last failure. It changes the DIAG proposal's "keeping the always-exit-0 behaviour" (`DIAG:186-187`). That was a proposal, not a ruling. If wrong, §5 shows no message after a boot with a working network, and the journal shows why.
11. The function name `tg_send` is used only on that line. A hand re-run of an *old* installer would put the old line back. `repo_line.diff` corrects the two repository copies that write it.

## 8. Out of this paper

CT100 at boot: already `onboot: 1`. The CTs' own boot messages: not part of your yes; on `.164` the CT message ran after the network settled (DIAG F8). VM101 and `pzeus`: other scripts, not part of your yes.
