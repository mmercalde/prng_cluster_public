# Cluster storage and boot changes, 2026-11-28

Lead record for the TFM project. Real addresses (private project doc). The public write-up with placeholders is
`docs/STORAGE.md` in `mmercalde/rx6600-llm-inference-public` (file prepared; the owner commits it).

Owner decision (verbatim, 2026-11-28): "all the rigs were originally bare metal- i wanted proxmox to allow for easy
vm's and ct's. every rig has a bare metal drive and a proxmox drive- we did this migration about 6 months ago as an
experiment. it has been a total suscess- the issue is that i never use the bare metal drives anymore. i belive that we
have moved out of the experimental stage and can utilze those drives"

## Addresses

| Machine | Proxmox host | Worker container (CT100) | Old bare-metal address (gone) |
|---|---|---|---|
| Zeus | 192.168.3.128 | VM101 at 192.168.3.177 (DHCP) | .127 |
| rig-6600 | 192.168.3.121 | 192.168.3.122 | .120 |
| rig-6600b | 192.168.3.155 | 192.168.3.156 | .154 |
| rig-6600c | 192.168.3.163 | 192.168.3.164 | .162 |

Rule: Proxmox host = old rig address + 1; CT100 = host + 1. `NETWORK.md` in the project still lists rig-6600 as
"still bare-metal"; that is out of date.

## Boot

- All four machines boot **Proxmox first**. `boot-proxmox` (grub-reboot from Ubuntu) is no longer needed and no
  longer possible: the Ubuntu drives are wiped and the "ubuntu" boot entries removed.
- Rigs: the generic "UEFI OS" entry (same Proxmox drive) stays as second choice.
- CT100 starts at boot on all three rigs (`onboot: 1`). CT110 (LLM container, rig-6600c) does not.
- VM100 and VM101 on Zeus already started at boot.

## The network-name fault (found today) and its fix

- Fact: with the GPU power supply off, the 8 cards are not detected, the network card moves from PCI bus 10 to
  bus 1, and its name changes (`enp10s0` to `enp1s0`; `enp7s0` on rig-6600c). The Proxmox bridge named the old
  name, so the rig booted with no network. This is what looked like "Proxmox does not boot" on rig-6600b.
- Fix on all three rigs: `/etc/systemd/network/10-lan0.link` names the card `lan0` by MAC address, and
  `/etc/network/interfaces` uses `lan0`. Backup of the old file: `/etc/network/interfaces.bak_20261128`.
  The network now comes up with or without the cards.
- MACs: rig-6600 f4:b5:20:3f:6e:86; rig-6600b f4:b5:20:44:4d:83; rig-6600c f4:b5:20:42:4d:63.
- Zeus already used a fixed name (`nic0`).
- Operating note: the GPU power supply on each rig is separate from the smart outlet. After an outlet power
  cycle, check the cards are detected: `lspci | grep -E "VGA|Display" | grep -ci "Radeon\|Navi\|AMD"` should give 8.

## Drives

| Machine | Drive | Was | Now |
|---|---|---|---|
| each rig | Timetec SATA 256 GB | bare-metal Ubuntu | ext4 at `/mnt/sata`, Proxmox storage `sata` (backups), 222 GB free. Folders `models`, `tfm`, `dump`. `models` and `tfm` are mounted in CT100 as `/mnt/models`, `/mnt/tfm` (rig-6600c: `models` also in CT110) |
| each rig | ORICO 477 GB | Proxmox | unchanged |
| Zeus | Crucial P310 932 GB | bare-metal Ubuntu | 400 GB thin pool `crucial-thin` (VM101 second disk, `/mnt/scratch`, excluded from backup) + 530 GB ext4 `/mnt/crucial-bk`, Proxmox storage `crucial-bk` (backups) |
| Zeus | Kingston 932 GB | VM100 pool | VM100 disk grown 456 GB to 800 GB; Windows C: extended by the owner |
| Zeus | Timetec 954 GB | Proxmox root + VM101 pool | unchanged |

Script used on the rigs: `~/tfm_inbox/rig_sata_storage.sh` on VM101 (stops if the drive is mounted, holds an LVM
volume, or is the running root).

## Backups

- Job `vm101-weekly` on Zeus: Sunday 02:17, snapshot mode, zstd, to `crucial-bk`, keep last 1. First run 2026-11-29.
  Size not yet known.
- No backup job exists yet for the rigs' CT100 containers; the `dump` folders are ready for one.

## Central LLM model library

- Library: Zeus `/mnt/crucial-bk/models`, shared by NFS. VM101 mounts it read-write at `/mnt/models-library`;
  the three rig hosts mount it read-only at `/mnt/models-library`. Package installed on Zeus: `nfs-kernel-server`.
- On a rig host, `model-sync <name>` copies a model from the library to `/mnt/sata/models` (CT100: `/mnt/models`).
- First model: `Qwen3.6-35B-A3B-MTP-UD-Q4_K_M.gguf` (22 GB), moved off CT100's own disk on rig-6600c to its
  local `models` folder; `~/models` in that CT100 is now a link to `/mnt/models`. A copy goes to the library.
- Keep the library under about 200 GB until the VM101 backup size is known (same drive).

## Still to do

- Move `~/tfm_worktrees` (46 GB) on VM101 to `/mnt/scratch` with a link left behind (after the item 3 proof).
- Check the size of the first VM101 backup (after 2026-11-29 02:17).
- Decide on backup jobs for the rigs' CT100.
- Update `NETWORK.md` and the install runbook (no more `boot-proxmox`; rig-6600 is migrated).
- VM101 address is still DHCP (.177); the NFS export names that address.
