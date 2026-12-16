"""s367a: the --config-file route of window_optimizer.py main(), after s362a's c2_cli_probe.py.

argv: <repo> <scratch cwd> <config JSON>. The config is written to <scratch>/pair.json and passed
as --config-file. Run in the scratch cwd with the repo's distributed_config.json.

Stubbed BEFORE the check, to pass through (they need a fleet and a governed dataset, and do not
touch the skip pair): execution_set.resolve_execution_set / freeze_execution_set and
miner.dataset_authority.run_start_dataset_gate.
Stubbed PAST the check, to exit 99: MultiGPUCoordinator (the first call after
_b123_check_window_fields in run_with_config), and run_bayesian_optimization.
run_with_config and _b123_check_window_fields are the real code.
rc 99 = the pair passed the check; rc 1 with IncompletePublishedSettingsError = refused there."""
import json
import os
import shutil
import sys

repo, scratch, cfg = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
os.makedirs(scratch, exist_ok=True)
shutil.copy(os.path.join(repo, "distributed_config.json"), scratch)
with open(os.path.join(scratch, "pair.json"), "w") as f:
    json.dump(cfg, f)
with open(os.path.join(scratch, "x.json"), "w") as f:
    json.dump([], f)
os.chdir(scratch)
sys.path.insert(0, repo)
import window_optimizer as wo        # noqa: E402
import execution_set as xs           # noqa: E402
import miner.dataset_authority as da  # noqa: E402


class _Pass:
    remote_execution = False
    path = os.path.abspath("x.json")
    sha256 = "0" * 64

    def describe(self):
        return "s367a probe stand-in"


def stop(*a, **k):
    print("PROBE reached the coordinator past the --config-file check", flush=True)
    raise SystemExit(99)


xs.resolve_execution_set = lambda *a, **k: _Pass()
xs.freeze_execution_set = lambda x: x
da.run_start_dataset_gate = lambda *a, **k: _Pass()
wo.MultiGPUCoordinator = stop
wo.run_bayesian_optimization = stop
sys.argv = ["window_optimizer.py", "--config-file", "pair.json", "--lottery-file", "x.json",
            "--output-survivors", "probe_survivors.json"]
wo.main()
print("PROBE main() returned without reaching the coordinator", flush=True)
sys.exit(98)
