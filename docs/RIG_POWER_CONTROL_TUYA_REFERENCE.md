# Rig power control via LAN, with Tuya cloud fallback (Merkury WW119 strip): reference

Set up 2026-11-16. Updated 2026-11-18 and 2026-12-16 (LAN route). Owner: Michael. Written by Claude (Team Alpha lead). No secrets are recorded in this document.

Repo copy of the claude.ai project doc `claude/RIG_POWER_CONTROL_TUYA_REFERENCE_20261116.md`, as of 2026-11-18. The LAN-route changes of 2026-12-16 are in this repo copy only.

## What it is

The three rigs and Zeus are plugged into one Merkury WW119 Smart Multi-Port Wall Tap (a Tuya device, in the SmartLife app). Each outlet can be read and switched with the `tinytuya` Python library, over the LAN or through Tuya's cloud.

Route (since 2026-12-16): VM101 -> tinytuya -> LAN (TCP 6668) -> strip, falling back to VM101 -> tinytuya -> Tuya Cloud -> strip. The LAN route needs no Internet and does not depend on the Tuya IoT Core trial (expires 2026-12-17). See "LAN route" below.

## LAN route (added 2026-12-16)

- **Strip address: `192.168.1.98`**, on the 192.168.1.x network, not the cluster's 192.168.3.x. VM101 (192.168.3.177) reaches it through the gateway 192.168.3.10. None of the Tuya plugs is on the 192.168.3.x segment (ARP sweep from VM101, 2026-12-16).
- **MAC: `7c:f6:66:2c:9f:47`** (from `devices.json`; ARP does not cross the router, so not seen on the wire from VM101). A DHCP reservation for this MAC at 192.168.1.98 is to be set by Michael on the router that serves 192.168.1.x; until then the address can change.
- **Protocol 3.3.** Found by a read-only `status()` on 2026-12-16; it decrypted on the first try with the local key from `devices.json`, which confirms the host is the strip.
- **Outlet to local DPS id:** `switch_1`..`switch_4` = DPS `1`..`4`, read from the cloud device spec (`getdps`) on 2026-12-16. The local read (1 on, 2 off, 3 on, 4 off) matched the cloud status read two minutes earlier.
- **How it was found:** a TCP 6668 sweep with `nmap` (no host on 192.168.3.0/24; one host, 192.168.1.98, across common neighbouring subnets).
- **`tinytuya scan` does not work on VM101.** The UDP scan needs ports 6666, 6667 and 7000, and UDP 6667 is held by `netconsole_listener.py` (the rigs' kernel-log receiver), so the scan fails with "Address already in use". Do not stop the listener to scan; use a TCP 6668 sweep instead. The 2026-11-16 discovery failure on SER8 is still unexplained; the separate subnet or a similar port conflict are candidates [UNVERIFIED].

## GPU power supplies are separate and switched by hand (owner, 2026-11-18)

- A rig outlet powers the rig's motherboard only. The GPUs are fed by a separate server PSU with breakout boards.
- **The GPU PSUs are switched by hand, by Michael, at the rigs. They can be OFF.** On 2026-11-18 they were off when Alpha switched the rig outlets on; the rigs booted with no power to the cards.
- **Rule: no bring-up until Michael says the GPU PSUs are on.** A rig that booted without GPU power needs a restart after the GPU PSU comes on before its cards show up.
- A true cold start of the cards means switching the GPU PSU off by hand.
- **Planned by Michael:** a 12 V signal wire from each rig's own PSU to the remote-on input of its GPU PSU, so the rig outlet alone turns the GPUs on and off. (He first considered a separate Tuya wifi switch.) When this is wired, record it here and drop the "wait for Michael" rule.

## Outlet map (read from the Tuya service 2026-11-16 15:56 PST, names as set in the app)

| Outlet name | Switch code | Who may switch it |
|---|---|---|
| rig-6600c | `switch_1` | Alpha, via the helper |
| rig-6600 | `switch_2` | Alpha, via the helper |
| Zeus | `switch_3` | NEVER by an agent. VM101 runs on Zeus |
| rig-6600b | `switch_4` | Alpha, via the helper |
| Merkury WW119 (main) | whole strip | NEVER by an agent |

**Map confirmed by real switch actions:** power cycles on 2026-11-16 (16:59 and 17:58 PST), bring-up on 2026-11-17, and on/off of all three rig outlets on 2026-11-18 (07:55 on, 08:18 off). Michael sees each switch action as a Telegram notification.

Other entries visible in Google Home: "Miner Fan" (no longer connected, ignore), "iHome WW117" (offline, unrelated).

## Identifiers (not secret)

- Device ID: `eb5c4919d81933a017qnfu`
- Tuya developer project: "Rig Power", Western America data center, tinytuya region `us`
- Phone app: SmartLife (also linked to Google Home and Alexa)

## Where things live

| Machine | Python environment | Config directory | Notes |
|---|---|---|---|
| SER8 | `~/smart-plugs` | `~` (`tinytuya.json`, `devices.json`) | Set up first; read test passed |
| VM101 | `~/smart-plugs` (tinytuya 1.21.1) | `~/tuya-config` (mode 700; files mode 600) | Read test passed 15:56 PST; helper lives here; LAN read test passed 2026-12-16 |

Credentials are in `tinytuya.json` (Access ID and Access Secret) and `devices.json` (local keys). They are outside the repo and must stay out of Git, agent prompts and chat.

LAN settings are in `~/tuya-config/rigpower_local.json` (mode 600): `{"ip": "192.168.1.98", "version": 3.3}`. It holds no secret. If the strip's address changes, edit the `ip` here; nothing else needs changing.

## The helper on VM101: `~/tuya-config/rigpower.py`

The only way Alpha or an agent uses the plugs. Run it with `~/smart-plugs/bin/python`.

```
rigpower.py status              # read-only: name, switch code, ON/OFF for all four
rigpower.py cycle rig-6600c     # OFF, wait 12 s, ON, then status
rigpower.py on rig-6600b        # ON, then status
rigpower.py off rig-6600b       # OFF and stay off, then status (added 2026-11-18 at Michael's request)
rigpower.py --lan-only <any of the above>   # LAN only, never contacts the cloud (added 2026-12-16)
```

Built-in safeguards:

- Accepts only `rig-6600`, `rig-6600b`, `rig-6600c`. Tested: `cycle Zeus`, `cycle switch_3` and `off zeus` are all refused.
- Before every action it re-reads the outlet names from the Tuya service and refuses if the name-to-switch map differs from the table above (for example after renaming or re-pairing). Since 2026-12-16 this needs the cloud; see "Name check" below.
- `off` refuses if the rig still answers on the network (its Ubuntu or Proxmox address pings). Shut the rig down cleanly first, then switch the outlet off.
- The outlet-to-DPS map is fixed in the helper's code, not in `rigpower_local.json`, so an edited config file cannot point a rig command at Zeus's outlet.
- The version before the `off` command is kept as `~/tuya-config/rigpower.py.bak_20261118`; the cloud-only version before the LAN route as `~/tuya-config/rigpower.py.bak-20261216`; the LAN-first version before route lines and `--lan-only` as `~/tuya-config/rigpower.py.bak-20261216b`.

### Route and fallback (since 2026-12-16)

- `status`: reads the switches over the LAN; if that fails, reads them from the cloud. Outlet names come from the cloud; if the cloud is unreachable or refuses the call, the fixed names from the outlet map above are used.
- `on` / `off` / `cycle`: read the outlet's state, then send the command over the LAN, then read the state again. If the LAN command reports an error, the helper first re-reads over the LAN; only if that does not show the new state does it send the same command through the cloud (sending the same state twice is harmless). If neither the LAN nor the cloud can read the outlet before switching, nothing is sent and the helper exits with `REFUSED: cannot read switch_N before switching: <reason>`.
- Name check: when the cloud is reachable, the live name map is checked as before and a mismatch is refused. **When the cloud is unreachable or refuses the call, the check is skipped and the fixed map is used, with a stderr note (owner ruling 2026-12-16).** After the IoT Core trial ends, renaming outlets in the app is therefore no longer caught; re-pairing the strip still is, because it changes the local key and LAN commands then fail.

### Output (since 2026-12-16, second change)

Every read and switch prints its route on stdout:

```
[route: LAN 192.168.1.98 v3.3] status              # read over the LAN (address and protocol from rigpower_local.json)
[route: CLOUD] outlet names                         # read through the Tuya cloud
[fallback: LAN failed: <reason>]                    # LAN failed; the next [route: CLOUD] line is the fallback
[names: fixed map (<reason>)]                       # cloud names not used: --lan-only, or cloud unavailable
[CLOUD command failed: <reason>]
```

A switch prints one result line. BEFORE is read before the command is sent; AFTER is a fresh read after it:

```
switch_2 OFF -> ON (confirmed via LAN)                                    # the after-read shows the requested state
switch_4 OFF -> OFF NOT CONFIRMED: asked for ON, LAN read shows OFF       # the after-read shows something else
switch_4 OFF -> ? NOT CONFIRMED: asked for ON, after-read failed: <reason>
```

Before this change the line read `switch_4 True -> True`: the requested value, then a literal `True` for "the LAN step succeeded". Neither value was a state reading.

`--lan-only` (works with `status`, `on`, `off`, `cycle`): never contacts the cloud: no fallback, no outlet-name check, fixed map only. A guard in the code raises an error if any path tries to reach the cloud in this mode. If the LAN fails, the helper exits non-zero with the reason. A success under `--lan-only` can only have come over the LAN.

Exit codes: `0` when every switch was confirmed (or `status` succeeded). `1` when a switch was not confirmed, a read failed, or a command was refused. Before this change the helper exited 0 even when a command failed.

`cycle`: ON is sent only after the OFF is confirmed by a fresh read. If it is not, the helper prints `cycle stopped: OFF not confirmed, ON not sent`, shows status and exits 1. Before this change ON followed whenever the API reported success for OFF. If `cycle` stops this way, check the status lines and message Michael (rule 6).

### Tests

- Offline: `~/smart-plugs/bin/python ~/tuya-config/test_rigpower_mock.py` replaces the strip and the cloud with in-memory fakes and blocks real sockets. 19 of 19 cases passed 2026-12-16: LAN path, LAN reply without state, LAN state unchanged, LAN error but command landed (no cloud resend), LAN down with cloud fallback, both down, `--lan-only` with the LAN down, `cycle` confirmed and stopped, `off` refused while the rig pings, cloud name mismatch, cloud down with the LAN up, and refusals of `Zeus`, `switch_3`, `zeus` and the whole strip. No case sent anything to `switch_3`.
- Live, by an agent, 2026-12-16 12:26: `status` and `--lan-only status` only (both `[route: LAN 192.168.1.98 v3.3]`, rc 0).
- Live, by Michael, 2026-12-16 12:22: `rigpower.py on rig-6600b`, switch_4 OFF -> ON. This was the version before route lines, so its route is not recorded in its output.
- **Live, by Michael, 2026-12-16 12:30: `rigpower.py --lan-only on rig-6600` -> `switch_2 OFF -> ON (confirmed via LAN)`, rc 0, no cloud or fallback lines. First switch action proven over the LAN route.**
- Not yet exercised live: `off` and `cycle` over the LAN, and the cloud fallback for a switch.

## Rules of use

1. **Bring-up (`on`): only with Michael's explicit go for the bring-up itself, and only after he says the GPU PSUs are on.** Choosing a run option is not a go to power the rigs. (Alpha got this wrong on 2026-11-18.)
2. **`cycle`: only on a rig confirmed frozen** (host does not answer, kernel recorder shows the fault or goes silent).
3. **`off`: only after a clean shutdown** (`sudo -n poweroff` on the Ubuntu address, or `poweroff` on Proxmox), when Michael has asked for the rigs to be off.
4. Tell Michael which rig and when, each time.
5. After `on` or `cycle`: the rig boots Proxmox and CT100 starts at boot; there is no `boot-proxmox` step. Re-arm netconsole (`dmesg -n 7`), stop `rig-power-telemetry.service`, and check CT100 is running (`pct start 100` only if it is not). [Corrected 2026-12-08: owner 2026-11-28 (lead-reported) and 2026-12-07 19:42 ("all rigs (and Zeus) are Proxmox only", `logs/e2e_session/OWNER_RULING_owner_questions_batch2_20261207.txt`); on 2026-12-08 the rigs ran Run 3 after `on` at 13:57 with no boot step. Was: "the rig boots Ubuntu; run `boot-proxmox` (`sudo -n grub-reboot "Proxmox VE" && sudo -n reboot`), then ... and `pct start 100`."]
6. If the helper refuses, exits non-zero, prints `NOT CONFIRMED`, or both the LAN and the cloud call fail, stop and message Michael; he taps the outlet in his app.

## Known behaviour

- **rig-6600 does not always start when its outlet comes on.** Seen on 2026-11-17 (needed a `cycle`) and again on 2026-11-18 (never answered after `on`; on that day the GPU PSUs were also off). Michael put the first case down to timing. If it does not answer about two minutes after `on`, `cycle` it once.

## Open items

- The API secret appeared in a setup screenshot on 2026-11-16: rotating it is optional hygiene (low risk; Michael's call). If rotated, update `tinytuya.json` on SER8 and VM101.
- Tuya's IoT Core trial expires 2026-12-17; after that only the cloud fallback and the live name check stop, and the helper runs on the LAN route alone.
- DHCP reservation for the strip (MAC `7c:f6:66:2c:9f:47` -> 192.168.1.98): Michael to set on the router; record here when done.
- LAN `on` proven 2026-12-16 12:30 (see "Tests" above). `off` and `cycle` over the LAN: record the first results there.
- Record the 12 V signal-wire change here when Michael has wired it.
- Google Home web (home.google.com) is an alternative control path; not set up on VM101's browser and not needed while this works.
