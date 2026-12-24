# What changed from r2 to r3, for the attacker

Base: d1ec02ecf90452ad57f00c345e705af469f375f8. Two test files; no other file in the package differs from r2. To check: r3's `package_b35_land.diff` begins with r2's, byte for byte
(r2's sha256 is `a920d1fea216663027287327d83d258158086e85a5c46e717f4ad0bcb53e32c6`), and the rest is `delta_r2_to_r3.diff`, shown whole below. Prior record: `READY_b35_land.md`.

## Line by line

| File and line after the package | r2 | r3 | Why |
|---|---|---|---|
| `tests/test_attack_s467a_b143_b144.py:238` | compares `_b143_b144_undo(live)` with the old file | compares `_b143_b144_undo(_b35_undo(live))` | B35 adds 26 lines to WATCHER |
| `tests/test_watcher_b109_loopback.py:29` | - | imports `step2_config` | used at `:119` |
| `tests/test_watcher_b109_loopback.py:36-38` | - | `SCORER`, eleven valid settings | the writer checks them |
| `tests/test_watcher_b109_loopback.py:68-69` | - | the rig's folder gets a copy of the launcher | WATCHER reads it before Step 2 |
| `tests/test_watcher_b109_loopback.py:119-122` (was `:113`) | the stub writes a config of two keys, no pin | the stub writes a config and pin with the real writer, a new study name each time | WATCHER checks the pair after Step 2 |

## The diff

```diff
diff --git a/tests/test_attack_s467a_b143_b144.py b/tests/test_attack_s467a_b143_b144.py
index a636944..2ebdf62 100644
--- a/tests/test_attack_s467a_b143_b144.py
+++ b/tests/test_attack_s467a_b143_b144.py
@@ -235,7 +235,7 @@ def test_hold_c4_undo_gives_the_base_watcher_exactly(tmp_path):
     base = subprocess.check_output(
         ["git", "-C", str(ROOT), "show", "53e19fc774968e7b22d2963c0729bf22d156ee5a:agents/watcher_agent.py"],
         text=True)
-    assert T._b143_b144_undo(live) == base
+    assert T._b143_b144_undo(T._b35_undo(live)) == base
 
 
 @pytest.mark.parametrize("code,status", [(True, 1), (False, 1), (4, 1), (10 ** 6, 255), (-(10 ** 6), 1), (3.0, 1),
diff --git a/tests/test_watcher_b109_loopback.py b/tests/test_watcher_b109_loopback.py
index 10510c5..b9f5168 100644
--- a/tests/test_watcher_b109_loopback.py
+++ b/tests/test_watcher_b109_loopback.py
@@ -26,12 +26,16 @@ sys.path.insert(0, str(REPO))
 import agents.watcher_agent as WA  # noqa: E402
 from miner import dataset_authority as dsauth  # noqa: E402
 from utils import step1_search_ledger as ledger_mod  # noqa: E402
+from utils import step2_config  # noqa: E402
 
 SOURCE = (REPO / "agents" / "watcher_agent.py").read_text()
 PINS = dict(warm_start_window=12, warm_start_offset=25, warm_start_skip_min=6, warm_start_skip_max=99,
             warm_start_fwd_thresh=0.5, warm_start_rev_thresh=0.5, warm_start_session_idx=0)
 PARAMS = {"max_seeds": 1000, "window_trials": 1, "seed_start": 0}
 RANGE = (5000, 9000)
+SCORER = {"residue_mod_1": 8, "residue_mod_2": 100, "residue_mod_3": 1000, "max_offset": 5,
+          "temporal_window_size": 60, "temporal_num_windows": 4, "min_confidence_threshold": 0.1,
+          "hidden_layers": "128_64", "dropout": 0.2, "learning_rate": 0.001, "batch_size": 64}
 EXIT = 3
 SLEEP = time.sleep      # the rig replaces time.sleep; a process that must really wait uses this one
 
@@ -61,6 +65,8 @@ class Rig:
         self.texts, self.break_parent = [], False
         mp.chdir(tmp)
         (tmp / "results").mkdir()
+        launcher = "run_scorer_meta_optimizer.sh"      # [B35] WATCHER reads it for the pin flag; never run here
+        (tmp / launcher).write_bytes((REPO / launcher).read_bytes())
         if policy is not None:
             (tmp / "watcher_policies.json").write_text(json.dumps({"step1_loopback": policy}))
         frozen = types.SimpleNamespace(version_id="v1", sha256="d" * 64, manifest_sha256="m" * 64,
@@ -110,7 +116,10 @@ class Rig:
             Path("optimal_window_config.json").write_text(json.dumps(
                 {"window_size": 1, "offset": 2, "pad": "x" * 60}))
         elif step == 2:
-            Path("optimal_scorer_config.json").write_text(json.dumps({"residue_mod_1": 3, "pad": "x" * 60}))
+            step2_config.write_config_and_pin(          # [B35] a valid pair, a new study (so a new pin) each run
+                dict(SCORER), "optimal_scorer_config.json",
+                producer={"study_name": f"rig_{time.time_ns()}", "best_trial_number": 0},
+                inputs={"survivors_npz": {"sha256": "0" * 64}})
         elif step == 3:
             seeds = self.seeds[:len(self.seeds) - self.drop_scored]
             Path("survivors_with_scores.json").write_text(json.dumps([{"seed": int(x)} for x in seeds]))
```

## Where to push

1. **Edit 1:** can a change to `agents/watcher_agent.py` now slip past this test? `_b35_undo` returns the source untouched when no line has the B35 mark. If B35's lines were all removed, this test would pass; B35's own tests are the guard there.
2. **The rig writes a pin whatever command it gets.** It cannot show that the launcher wrote one. WATCHER's own check of the command runs before it.
3. **The launcher is copied from the tree under test,** so a launcher that loses the flag turns these tests red.
4. **The time stamp** hides the case where two Step 2 runs write the same pin. `tests/test_b35_attack_s566a.py::test_a6_same_bytes_rewritten_is_refused` holds that case.

Results on the three files are in `READY_b35_land.md`, "The three files, measured on r3".
