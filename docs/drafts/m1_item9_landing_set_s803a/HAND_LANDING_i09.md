# M1 item 9: the file that goes in by hand (s803a)

Base: `ebb6f688efc8799fb95d4d133ac5dfed2c719c78`. Proof and scratch folders: none left (s803a's trees under `/var/tmp/s803a_t` are removed at the end of the job).

## Which file, and why by hand

| File | sha256 on `ebb6f68` (before) | sha256 after the package |
|---|---|---|
| `miner/dataset_authority.py` | `3c2d853c2cb31e70aa87f9be837f6a8f54327b78542c19c7bdae63ad0c32e0fa` | `28f63220982db2d0d3ff2fec4c359be75ad73caba61800273de332d69ab3fc80` |

- It is under `miner/`, which `scripts/owner_land.py` lands by hand only (`HAND_LANDED_DIRS = ("miner/", "agent_manifests/")`, `scripts/owner_land.py:87`).
- It is also in the rig parity set (`GOVERNED_FILES`, `scripts/gate12_parity_gate.py:179`), so `check_governed` names it twice over (`scripts/owner_land.py:536-550`).
- `owner_land.py` refuses the whole plan on any failed check and changes nothing (its "ORDER, IN EVERY MODE", `:31-35`). So a plan holding this file cannot be landed by the script at all: **the owner makes the whole commit by hand**, with the exchange inside it (decided: one commit in all). The other 21 paths would pass the script's checks on their own; they ride in the same hand-made commit.
- Both hashes were measured here: "before" is `git show HEAD:miner/dataset_authority.py | sha256sum`; "after" is the file in a `git archive HEAD` tree after `git apply package_i09_land.diff`. Both equal READY_lx09's "Hand-landed path" table.

## The rig copy

The parity gate compares this file's bytes on every rig with the bytes on VM101 at run time (`scripts/gate12_parity_gate.py:179`, run by `gate12_launch.sh:192`, and the launch stops on a red at `:193-198`). Until the rigs carry `28f63220…fc80`, the next governed run stops at that gate. That is the gate working; it is not a fault of the package.

**The existing way, as main's documents give it:** `docs/PHASE6_PREREQS.md:121-127`: the rigs got their files by "initial `git clone` from the public remote …, then targeted `scp` from VM101 on top"; "`scp` was used uniformly"; "Bytes staged from `git archive <commit>`, not from the working tree, so provenance ties to the commit." Then `:129-132`: "Digest comparison, never `git rev-parse`, is the parity evidence." The parity gate itself is that comparison.

Where the bytes go: the three CT100 workload endpoints, `192.168.3.122`, `.156` and `.164` (`CLAUDE.md` section 3), in `~/distributed_prng_analysis/miner/`. `CLAUDE.md` section 3: "Tell Michael before touching any rig."

What else main says, for the reader who looks:

- `docs/PHASE6_PREREQS.md:122-123` cites `REMOTE_NODE_SETUP_CHECKLIST.md:127,133,139` for the `scp` method. Those lines of `docs/REMOTE_NODE_SETUP_CHECKLIST.md` now hold an `rsync` from rig-6600 (section 3.1, old address `.120`); its `scp` lines are `:148-161` and name other files. The citation has moved; the method in `PHASE6_PREREQS.md` is the one to follow.
- `deploy_to_rigs.sh` (repository root) lists old bare-metal addresses (`.120`, `.154`, `.162`) and no file under `miner/`. It is not the way for this file.
- Row B184 (`docs/TODO_CONSOLIDATED.md:489`), F2's landing of the same file: "the rigs need these bytes before the next GPU run (owner question, 2026-12-20)". The same holds now.

**No command for a rig was run here, and none is written new.** The owner or the launcher does this step, with the owner's yes, before the next governed run.
