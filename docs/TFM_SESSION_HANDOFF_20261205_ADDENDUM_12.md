# TFM session handoff, 2026-12-05 12:35 (Addendum 12)

Supersedes Addendum 11 for the items below. Read Addendum 11 first.

## 0. State at 12:35

- Main is still 1637ebe. Nothing was committed, pushed or landed in this session.
- **Zeus is shutting down for the physical drive swap.** At 12:34 the lead started on Zeus: `nohup sh -c "qm shutdown 101 --timeout 300 && sleep 5 && shutdown -h now"` (log `/root/shutdown_20261205.log`). The VM101 browser disconnected right away. The power-off is UNVERIFIED. The owner said "Do 1 but NOT ITS OUTLETS": do not touch his power outlets.

## 1. Agents s103g and s103m: both done, nothing launched after them

- **s103g, C15 guard fix:** $7.52, report `s103g/docs/drafts/item6_v1/READY_C15_GUARD_FIX_20261205.md`.
  - s98a's 15 files were restored from pass 3, and all match MEMBERS.
  - New flags: `--c7-root-top-names`, `--c7-ignored-all`, `--c7-nested-objects`.
  - Three faults fixed with no flag: unreadable file is now a refusal; missing SUB/ is now a NOTE; files are hashed in chunks, peak memory 1.4 GB.
  - Tests: guard suite 54/54 gates and 71/71 mutants; pytest 55 passed; s98t corpus 38/50 with defaults and 40/50 with all flags.
  - 8 owner questions. Q1 is which flags are on at every landing; the agent recommends root-top-names and nested-objects. Turning on ignored-all would fail every landing on main's 82,606 ignored files.
- **s103m, selfplay four families B44:** $9.92, report `s103m/docs/drafts/item6_v1/READY_SELFPLAY_FOUR_FAMILIES_20261205.md`.
  - Tests: new suite 10/10 gates and 12/12 mutants. Old suites unchanged.
  - 4 owner questions:
    1. This reverses D4 (refuse the whole run instead of letting the trees win).
    2. NN on GPU vs CPU until a 3080 Ti is assigned.
    3. `agents/watcher_dispatch.py` keeps only the first 500 characters of output, so the REFUSED line is lost. That file is the owner's to edit.
    4. Should the run stop when every family fails?
  - `configs/selfplay_config.json` is tracked but matches the *.json ignore rule: stage it by name.
- **Next:** an attack agent on each build, in its own clone, plus the prior-record search for the next item. Offered to the owner, **not yet approved**. Then Beta, the fresh-copy proof, and landing.

## 2. SER8 / Zeus drive swap: steps 1-6 done

Owner yes for each write step. All logs are in /root on Zeus.

- **SER8 prep (owner, in Windows):**
  - C: was Dirty; ran `chkdsk C: /f` at reboot; then NOT Dirty.
  - BitLocker: Fully Decrypted.
  - `powercfg /h off`.
  - C: shrunk to 880,000 MB (p4 859.4 GiB, ends at sector 1,804,756,991).
- **The 2 TB is a WD_BLACK SN850X**, serial 250125800342, disk GUID 0FB554A7-C299-4ED3-8170-1A1EBDDC8A79.
- **The USB-C port on Zeus is on ASMedia 05:00.0.** That chip is passed through to VM100 (`hostpci1`). With the owner's yes, the lead unbound it from vfio-pci and bound it to xhci_hcd (runtime only; a reboot restores it). The link ran at 10 Gbps; Zeus has no USB4.
- Steps:
  1. VM100 `onboot` set **0**. Restore it to 1 in step 9.
  2. GPT backup: `/root/sn850x_gpt_backup_20261205.bin`, sha256 e8613b20…febe12.
  3. p5 created (sector 1,804,756,992 to the end, 1002.4 GiB). VG `sn850x`, thin pool `data` 982 GiB, Proxmox storage `sn850x-thin`.
  4. `qm disk move 100 scsi0 sn850x-thin` done at 10:35. `qemu-img compare`: **identical**, EXIT=0.
  5. Kingston cleared: old unused0 deleted, `nvme-games` storage removed, VG/PV removed, wipefs.
  6. `/root/win_copy_20261205.sh` (sha 2862bb2dfe79), log `/root/win_copy_20261205.log`.
     - GPT loaded onto the Kingston from the backup, `-e` applied.
     - p1-p4 entries and the disk GUID are identical to the 2 TB.
     - dd of p1-p4; **all four sha256 MATCH** at 12:27. p4 = 693f24f9…bba310.

**Left to do:**

7. Physical swap (owner):
   - the Kingston goes into SER8;
   - the SN850X goes into Zeus's freed M.2 slot.
   - Zeus may try to boot Windows from the SN850X's p2. If so, pick Timetec/Proxmox in the BIOS (F8).
8. Boot SER8 Windows from the Kingston.
9. On Zeus:
   - check that `sn850x-thin` is active and VM100 scsi0 is present;
   - `qm set 100 --onboot 1`;
   - 05:00.0 goes back to VM100 automatically on boot.
10. Only after SER8 Windows has booted from the Kingston: delete p1-p4 on the SN850X and grow the pool (pvresize / lvextend). Needs the owner's yes.

**Rollback** until step 10: the SN850X's p1-p4 are untouched. Put it back in SER8.

## 3. Waiting on the owner

Unchanged from Addendum 11 §3. Add:
- the s103g questions (8);
- the s103m questions (4);
- the go for the attack agents.
