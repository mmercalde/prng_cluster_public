#!/usr/bin/env python3
"""scripts/check_discovery_admission.py - pre-launch discovery-boundary check for a screen run.

[s95f] Task s95f-boundary-fix3, item 4 (Beta X-DISCOVERY-BOUNDARY R1 Q6: "check its actual
boundary admission before launch"). Team Alpha (Claude).

CPU only. No GPU, no study, no sieve, no fleet, no file written. Run it from the tree the launch
will run from (the run reads distributed_config.json from its working folder; so does this):

    python3 scripts/check_discovery_admission.py --lottery-file <prefix.json> \\
        --step1-objective screen_hits --screen-config <screen.json> [--trse-context '']

It runs the same two checks the run will, in the run's order, with the run's own functions:
  1. the entry admission (window_optimizer.main): utils.discovery_boundary.admit_prefix_file:
     the alias and pointer refused by name and any file whose size is not
     draw_history.size_bytes refused by os.stat, both with the file never opened; then the
     sha256 of the file's raw bytes against configs/discovery_boundary.json, nothing decoded;
  2. the boundary check (optimize_window): the derived anchor domain with the holdout guard
     (utils.window_anchor_domain.resolve_anchor_domain), the screen plan
     (utils.step1_screen.build_screen_plan), the plan's anchor hook on the domain, then
     utils.discovery_boundary.enforce_screen_run.
It prints one JSON record (admission, boundary record, the anchor-domain record and the screen
study tag the run will use)
and exits 0. Any refusal is printed and the exit code is 1; a usage error is 2.

What it does not check: the fleet, the P0.5 publication/provisioning gate, the Optuna study and
the sieve. It is a dry run of the boundary only, not a launch.
"""
import argparse
import dataclasses
import json
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)


def check(lottery_file, step1_objective, screen_config, trse_context="trse_context.json"):
    """Returns the record; raises the run's own error on a refusal."""
    from utils.discovery_boundary import admit_prefix_file, enforce_screen_run
    from utils.step1_screen import (validate_step1_objective, load_screen_config,
                                    build_screen_plan)
    adm = admit_prefix_file(lottery_file)                       # 1. entry admission first
    path, sha = adm["admitted_path"], adm["admitted_sha256"]
    objective = validate_step1_objective(step1_objective, where="check_discovery_admission")
    cfg, _ = load_screen_config(screen_config)
    from window_optimizer import SearchBounds, step1_holdout_split_point
    from utils.window_anchor_domain import resolve_anchor_domain, load_window_anchor_bounds
    bounds = SearchBounds.from_config()                         # as optimize_window
    domain = resolve_anchor_domain(
        path, bounds.session_options,
        window_size_min=bounds.min_window_size, window_size_max=bounds.max_window_size,
        bounded_anchor_max=bounds.max_offset, anchor_bounds=load_window_anchor_bounds(),
        expected_sha256=sha, holdout_guard=True,
        holdout_split_point_fn=step1_holdout_split_point)
    plan = build_screen_plan(objective, cfg, path, bounds.session_options,
                             split_point_fn=step1_holdout_split_point, expected_sha256=sha)
    domain = dataclasses.replace(domain, anchor_max_hook=plan.anchor_max)
    rec = enforce_screen_run(plan, domain, trse_context)        # 2. the run's boundary check
    tag = (f"{plan.tag()}|dataset_sha256={rec['dataset_sha256']}"
           f"|boundary_sha256={rec['settings_sha256']}")
    return {"admission": adm, "boundary": rec, "screen_study_tag": tag,
            "anchor_domain": json.loads(json.dumps(domain.run_record(), default=str)),
            "objective": objective, "screen_config": os.path.abspath(screen_config),
            "trse_context": trse_context, "result": "ADMITTED"}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--lottery-file", required=True, help="the prefix file the launch will use")
    ap.add_argument("--step1-objective", required=True, choices=["screen_hits", "screen_rank"])
    ap.add_argument("--screen-config", required=True)
    ap.add_argument("--trse-context", default="trse_context.json",
                    help="the --trse-context the launch will pass (run default: "
                         "trse_context.json; pass '' for none)")
    a = ap.parse_args(argv)
    try:
        rec = check(a.lottery_file, a.step1_objective, a.screen_config, a.trse_context)
    except Exception as exc:                                    # noqa: BLE001
        print(json.dumps({"result": "REFUSED", "error": type(exc).__name__,
                          "message": str(exc)}, sort_keys=True))
        return 1
    print(json.dumps(rec, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
