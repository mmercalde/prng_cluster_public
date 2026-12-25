# Paths in this folder (s760a, 2026-12-24)

This folder is s756a's attack (`ATTACK_s756a.md`, its logs and probes), byte for byte as the lead gave it to s760a.

One change of path, none of bytes: the folder `logs/` is here `run_logs/`, because `.gitignore:93` ignores every folder named `logs/` and an ignored file cannot be added (the same rename as `docs/drafts/transport_landing_set_20261223/`). Where `ATTACK_s756a.md` says `logs/<name>`, read `run_logs/<name>`.

`SHA256SUMS` is s756a's own list, unchanged; it names `./logs/`. `SHA256SUMS_run_logs` is the same list with `./logs/` changed to `./run_logs/`; `sha256sum -c SHA256SUMS_run_logs` in this folder checks every file.

`probes/run.sh`, `part.sh` and `mut.py` need s756a's scratch folder `/tmp/s756a.dBsi`, which was removed; they are a record, not a runnable set.
