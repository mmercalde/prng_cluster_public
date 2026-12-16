"""s363a copy of attack s362a c2_cli_probe.py (sha256 881dfbdb...e831), unchanged below this line.
Used by tests/test_step1_b123_s363a_round.py::test_f3_cli_without_config_file_route."""
import json
import os
import shutil
import sys

repo, scratch, patch = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
extra = sys.argv[4:]
os.makedirs(scratch, exist_ok=True)
cfg = json.load(open(os.path.join(repo, "distributed_config.json")))
for k, v in patch.items():
    cfg.setdefault("search_bounds", {}).setdefault(k, {}).update(v)
json.dump(cfg, open(os.path.join(scratch, "distributed_config.json"), "w"))
os.chdir(scratch)
sys.path.insert(0, repo)
import window_optimizer as wo        # noqa: E402
import execution_set as xs     # noqa: E402


def stop(*a, **k):
    print("PROBE reached a gate past the CLI check", flush=True)
    raise SystemExit(99)


for mod in (xs,):
    for name in dir(mod):
        if name.startswith("resolve_execution_set"):
            setattr(mod, name, stop)
import miner.dataset_authority as da  # noqa: E402
da.run_start_dataset_gate = stop
wo.MultiGPUCoordinator = stop
wo.run_bayesian_optimization = stop
wo.run_with_config = stop
sys.argv = ["window_optimizer.py", "--strategy", "bayesian", "--lottery-file", "x.json",
            "--trials", "1", *extra]
wo.main()
