# Item 6 lane E: manifest fragments (owner lands by hand)

`agent_manifests/` is in the owner-by-hand landing set (`scripts/owner_land.py:87`). These files say
which keys to add, as `null`, to each manifest's `default_params`. No manifest was edited here.

| Fragment | Manifest | Keys added (`null`) |
|---|---|---|
| `prediction.default_params.json` | `agent_manifests/prediction.json` | `seal_pool_ledger`, `target_date`, `target_session`, `seal_k`, `survivor_source`, `survivors_scored` |
| `full_scoring.default_params.json` | `agent_manifests/full_scoring.json` | `step2_apply` (not `step2_config`: Step 3's launcher has no such flag) |
| `reinforcement.default_params.json` | `agent_manifests/reinforcement.json` | `step2_apply`, `step2_config`; `step3_binding` only after item 4c lands; plus `diagnostics_level` = `"full"` (not null, see below) and its `parameter_bounds` entry |

Why `null` keeps today's outputs: WATCHER drops undeclared keys before building argv, and skips
`None` values when building it. With the keys declared and no value passed, argv is the same.
Gate G21 (`tests/test_watcher_loop_lane_a.py`) installs `seal_k` in a test manifest and shows the
no-loop argv equals base `2eb65de`; gate G11 shows the loop path reaches the real Step 6 parser.

Apply: for each fragment, add every key of `add_keys_null` to `default_params` with value `null`,
then every key of `add_keys_value` with its given value; add every key of `add_parameter_bounds` to
`parameter_bounds` as given; keep key order otherwise; no `args_map` change (the manifest has none;
the underscore-to-hyphen fallback gives `--diagnostics-level`).

**`diagnostics_level` is the one valued key, and it changes argv on purpose** (owner ruling
2026-11-30 evening item 1, `logs/e2e_session/OWNER_RULING_evening_diagnostics_frontier_20261130.txt`;
closes `OWNER_RULING_defaults_20261123.txt` item 3, "full diagnostics on by default once the manifest
entry exists"). After it lands, every WATCHER Step 5 command carries `--diagnostics-level full`
next to the `--enable-diagnostics` it already carries (`default_params.enable_diagnostics` is `true`).
Training is identical at every level; only Chapter 14 report content changes. Manual runs of
`meta_prediction_optimizer_anti_overfit.py` keep the CLI default `legacy`. The learning loop passes
`full` itself (`agents/watcher_loop.py` `LOOP_DIAGNOSTICS_LEVEL`), but WATCHER drops any key the
step's manifest does not declare (`agents/watcher_agent.py` run_step, "Skipping param"), so **the
loop relies on this declaration** (attack s26c N5). The loop refuses to start, and `--approve-loop`
refuses, with `STEP5_DIAGNOSTICS_UNDECLARED` when the workspace's `agent_manifests/reinforcement.json`
lacks `diagnostics_level` in `default_params` (`require_step5_diagnostics_declared`; gate G44). A
workspace made by `scripts/make_loop_workspace.py create --manifest-fragments <this dir>` has it; one
made without that flag from a tree where this fragment is not landed is refused until it is.
Registry: `agents/registry/parameter_registry.py` (Step 5 spec) and `agents/watcher_applied_types.py`
(Step 5 allowlist), both in this package. `scripts/make_loop_workspace.py --manifest-fragments` applies
`add_keys_value` too. Gates: `tests/test_watcher_loop_lane_a.py` G40, `tests/test_registry_diaglevel.py`.
