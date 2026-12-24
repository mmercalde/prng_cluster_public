# WATCHER halt installation and operation

## Prepare the cutover

With `TFM_WATCHER_HALT_PATH` unset, WATCHER uses its legacy halt at `/tmp/agent_halt`. To enable persistence, the owner selects a persistent local filesystem and provisions a directory readable and searchable by all consumers and writable by the halt writer and operator. Verify file and directory sync on that filesystem. Use the same absolute path and permissions in WATCHER, Chapter 13, the standalone gate, Gate 12, and the operator shell. A configured path under `/tmp`, `/run` or `/dev/shm` is refused. Check the mount also survives a reboot. New durable flags have mode 0600.

Use service controls to stop affected writers and launches and hold automatic restarts and activation through installation and migration. Record the reviewed base and hashes. Refit the derived Stage 4 launcher before using it. Review cutover with B173, since the relay's literal path reader continues to resolve the legacy path.

## Migrate and verify

During the transition, both halt paths block work. While the hold is active, inspect the legacy flag and record its text. If present, use the service environment to write a matching durable stop. The writer retains an existing durable reason, or copies the legacy reason on the first set.

```sh
python3 -m agents.watcher_agent --halt 'Legacy WATCHER halt migration'
```

A legacy-only flag can disappear on reboot before migration. Verify the halt state in each service environment and the operator shell before resuming work. The following check exits 1 for a halt or a configured-path error and prints the affected path.

```sh
python3 -c 'from agents.safety.kill_switch import probe_halt; h = probe_halt(); print(h.message); raise SystemExit(int(h.blocked))'
```

When old writers have been retired, set `TFM_WATCHER_HALT_LEGACY=off` consistently. A legacy flag found after cutover still blocks and is reported. Keep the hand-run sweep, soak, smoke, and stale root WATCHER scripts outside the approved durable launch set. The sweep scripts' direct-file clears and the smoke helper clear only the old flag.

## Clear and resume

The lead records the time, reason for clearing, and both flags' text or read errors in `logs/e2e_session/`. Pause launchers and writers with the service controls and use the same environment as the services. Clear with the module command by itself.

```sh
python3 -m agents.watcher_agent --clear-halt
```

The clear handles the legacy flag first. If the command fails because the path holds a link, a directory or a pipe, keep the services stopped. Inspect and retain the unexpected entry by moving it aside, then recheck both halt paths. The destination must be unused.

Keep services stopped while recovering the state directory or correcting the setting.

- If the state directory is missing, restore the provisioned directory with its reviewed owner and mode. Set the stop again with the module `--halt` command and verify it from a fresh process.
- If the filesystem is read-only, restore it to a writable state or provision a replacement persistent directory. Re-establish and verify the intended stop before resuming the logged clear.
- If consumers cannot list the directory, restore read and search access for their service accounts and probe from those environments.
- For a relative path or one that resolves under `/tmp`, `/run` or `/dev/shm`, provision an absolute path on persistent storage. Set it consistently for the services and operator shell, then re-establish and verify the intended stop.

```sh
: "${TFM_WATCHER_HALT_PATH:?Load the same halt path as the services}"
ls -ld -- "$TFM_WATCHER_HALT_PATH"
# Only for the unexpected entry after review, with the services still stopped.
mv --no-clobber -T -- "$TFM_WATCHER_HALT_PATH" "${TFM_WATCHER_HALT_PATH}.quarantine"
```

If the unexpected entry is at the legacy path, use the same inspection and move with that diagnosed path. Before restarting, verify the exit status and probe the shared halt from a fresh process. Start work in a separate command after the logged clear.

After a set or clear failure the affected process stays blocked for its lifetime. Repair the path, verify the halt state and finish the logged clear before restarting that process. For a systemd service, substitute its deployed unit name and use the service control.

```sh
sudo systemctl restart '<deployed WATCHER unit>'
```

If flag creation or filesystem sync itself fails, keep the service-control hold active across process restart and reboot until the lead verifies the intended stop. An unsuccessful clear tries to restore the prior flag and reports the failure. Keep writers paused during the clear so a new stop cannot race it.

## Roll back

Reapply the service-control hold and stop the new versions. If a durable stop is present, restore the equivalent legacy stop before starting an old version, retaining any earlier reason in the lead's record. Verify the legacy stop from an old-version process before releasing the hold.
