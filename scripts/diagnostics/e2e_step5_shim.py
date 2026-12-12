#!/usr/bin/env python3
"""
e2e_step5_shim.py - NON-CERTIFYING DIAGNOSTIC. Runs one production Step 5 CLI call
(meta_prediction_optimizer_anti_overfit.py) unchanged, as __main__, with two
observation/declaration additions and nothing else:

1. --split-seed N seeds numpy's global RNG once before the module runs.
   Why: the module's 80/20 train+val/test split is an unseeded
   np.random.permutation (meta_prediction_optimizer_anti_overfit.py:1514;
   already recorded, docs/CHAPTER_6_AUDIT.md:140). The KFold folds are seeded
   (random_state=42, :2034) but are drawn from that unseeded train+val set, so
   four separate family calls would otherwise CV on four different survivor
   sets. The declared winner rule needs the same folds for every family.
   The first permutation's sha256 is recorded so equality across families is
   checked, not assumed.  (TODO-E2E-21: seed the split in the module as a
   declared, recorded parameter; until then this shim carries it.)
   [S115, 2026-12-07] A module that declares its own --split-seed draws the
   split from a local numpy.random.RandomState(seed), which the global seed
   does not reach. The shim then passes its --split-seed to the module
   (refusing a different value already in the module arguments), and records
   the first RandomState.permutation as the first permutation.
   RandomState(N).permutation equals np.random.seed(N); np.random.permutation,
   so the split and its sha256 are the same as before for the same seed. A
   module without the option is run exactly as before.
   [s122a R-3] The option is detected in either quote style (the old match
   only saw the single-quoted literal and silently missed a double-quoted
   declaration). When a module is detected as seedable, the shim also checks
   that the seed demonstrably reached the module: the first recorded
   permutation must equal RandomState(shim-seed).permutation(n). If it does
   not (or no permutation is recorded at all), the shim fails loudly
   (exit 1, "the seed did not reach" on stderr, split_seed_reached_module
   false) instead of silently running the module on a different split.
   [s129a Q5, Beta X-R22-FINALFIT R1] The check reads the module's own
   record: the sidecar's step5_split (best_model.meta.json under the run's
   --output-dir) must carry seed == the shim's seed and permutation_sha256 ==
   sha256(RandomState(seed).permutation(n_total)). A single fit is checked
   on its sidecar (and on the in-process recorded permutation). Under
   --compare-models the parent fits nothing itself: each child is a fresh
   Python process the in-process hook cannot see, so each SUCCESSFUL child's
   sidecar is read the moment the child exits and checked the same way.
   [B94 R2 Q4] It is read where the parent told the child to write it
   (S88_COMPARE_CHILD_SIDECAR, the child's family folder). Every check is
   listed in the summary's split_seed_checks.

2. subprocess.run in the parent is wrapped to RECORD each child call (argv,
   cwd, resolved script path, return code, seconds, stdout and stderr) to
   --capture-dir. The child's result is returned to the module unchanged.
   Why: the module captures train_single_trial.py's stderr and discards it on
   success (:1949-1983 folds, :2602 final), so the lines "[CAT-B] Input
   normalization applied" and "[S121] Y normalization" (train_single_trial.py:
   493, 510) never reach any log. Also records which train_single_trial.py ran
   (TODO-E2E-7) and every fold failure, which the module turns into r2=-999.0
   and averages in silently (:1957, :2118). (TODO-E2E-22.)

3. --target-field F (TASK_LOOP_WF, 2026-11-23): the Step 5 training target as a
   declared setting. Default `holdout_quality` = today: nothing is rewritten and
   the module's argv is passed through unchanged (same path as before this
   setting existed). The module hard-codes its target
   (meta_prediction_optimizer_anti_overfit.py:1479-1483, target_field=
   'holdout_quality'; loader :612-689 takes features[F] first, then the top-level
   item[F], else 0.0 silently). For any other F the shim writes a DERIVED
   survivors file into --capture-dir in which each row's top-level
   `holdout_quality` is replaced by that row's F value, and points the module's
   --survivors at it. Nothing else in a row changes; no row is dropped.
   Allowed F: `holdout_hits`, or `holdout_features.<name>` (the labels Step 3
   writes: full_scoring_worker.py top-level holdout_hits / holdout_features).
   These lie outside row['features'], which is the only source of X
   (get_feature_schema_from_data :546-570; loader :649-650), so the target can
   never also be a training column. Fail-closed: F missing, non-numeric or
   non-finite on any row; `features` holding a key named holdout_quality (the
   loader would read it first, :655); the derived file not changing y as
   declared (re-read check). The original and derived sha256, the row count and
   y statistics are in shim_summary.json `target`. (TODO-E2E-25: carry the
   target in the module as a declared flag; until then this shim carries it.)

No module code is changed. With the default target the shim does not alter
args, env, or results.
"""
import argparse
import hashlib
import json
import math
import os
import runpy
import subprocess
import sys
import time

import numpy as np

DEFAULT_TARGET = "holdout_quality"
MODULE_TARGET_KEY = "holdout_quality"   # meta_prediction_optimizer_anti_overfit.py:1481


def _sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _target_value(row, field):
    if field == "holdout_hits":
        return row.get("holdout_hits")
    if field.startswith("holdout_features."):
        hf = row.get("holdout_features")
        return hf.get(field.split(".", 1)[1]) if isinstance(hf, dict) else None
    raise SystemExit(f"[E2E-SHIM] refuse: --target-field {field!r} not allowed "
                     f"(holdout_quality, holdout_hits, holdout_features.<name>)")


def derive_target_file(src, dst, field):
    """Write a copy of the survivors file with top-level holdout_quality := row[field]."""
    rows = json.load(open(src))
    if not isinstance(rows, list) or not rows:
        raise SystemExit("[E2E-SHIM] refuse: survivors file is not a non-empty list")
    ys = []
    for i, r in enumerate(rows):
        if not isinstance(r, dict):
            raise SystemExit(f"[E2E-SHIM] refuse: row {i} is not an object")
        if MODULE_TARGET_KEY in (r.get("features") or {}):
            raise SystemExit(f"[E2E-SHIM] refuse: row {i} features hold '{MODULE_TARGET_KEY}' "
                             f"(the loader would read it before the top-level value, :655)")
        v = _target_value(r, field)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            raise SystemExit(f"[E2E-SHIM] refuse: row {i} {field} = {v!r} (missing / non-numeric / "
                             f"non-finite; the module would silently use 0.0, :658-660)")
        r[MODULE_TARGET_KEY] = v
        ys.append(float(v))
    with open(dst + ".partial", "w") as f:
        json.dump(rows, f)
    os.replace(dst + ".partial", dst)
    back = [float(r[MODULE_TARGET_KEY]) for r in json.load(open(dst))]
    if back != ys:
        raise SystemExit("[E2E-SHIM] refuse: derived file re-read does not give the declared y")
    y = np.asarray(ys, dtype=np.float64)
    return {"rows": len(ys), "y_mean": float(y.mean()), "y_std": float(y.std()),
            "y_min": float(y.min()), "y_max": float(y.max()),
            "y_distinct": int(len(np.unique(y)))}


def _opt(rest, name):
    """Value of the LAST `name VALUE` / `name=VALUE` in the module argv (argparse's rule), or None."""
    val = None
    for i, t in enumerate(rest):
        if t == name and i + 1 < len(rest):
            val = rest[i + 1]
        elif t.startswith(name + "="):
            val = t.split("=", 1)[1]
    return val


def _file_id(p):
    if p is None:
        return None
    ap_ = os.path.abspath(p)
    return {"path": ap_, "sha256": _sha_file(ap_) if os.path.isfile(ap_) else None}


def _perm_sha256(arr):
    """Same bytes formula as first_permutation.sha256 / the module's step5_split.permutation_sha256."""
    return hashlib.sha256(np.ascontiguousarray(np.asarray(arr).astype(np.int64)).tobytes()).hexdigest()


_ORIG_RANDOM_STATE = np.random.RandomState   # [s129a Q5] the unhooked class: a check never records a permutation


_STEP5_PARSER = []   # [s136b R2-Q5] the module's own argparse parser, captured when its main() parses sys.argv


def _capture_module_parser():
    """[s136b R2-Q5] Hook ArgumentParser.parse_known_args (parse_args goes through it) and keep the first
    parser that declares --output-dir and parses the process argv (args=None): the module's main() parser.
    Installed after the shim parsed its own arguments, so the shim's parser is never captured."""
    _orig = argparse.ArgumentParser.parse_known_args

    def _pka(self, args=None, namespace=None):
        if args is None and not _STEP5_PARSER and "--output-dir" in self._option_string_actions:
            _STEP5_PARSER.append(self)
        return _orig(self, args, namespace)
    argparse.ArgumentParser.parse_known_args = _pka


def _module_output_dir(module_args):
    """[s136b R2-Q5] --output-dir exactly as the module reads it: its own parser over the module argv
    (after the script path), so every spelling argparse accepts (--output-dir X, --output-dir=X, an
    unambiguous prefix such as --output-d X, last occurrence wins, the parser's default) resolves the same.
    Returns (out_dir, error); never falls back to a guessed default."""
    if not _STEP5_PARSER:
        return None, "the module's argument parser was not captured; output folder unknown"
    try:
        ns, _ = _STEP5_PARSER[0].parse_known_args(list(module_args))
    except SystemExit as e:
        return None, f"the module's parser rejected the argv (exit {e.code}); output folder unknown"
    return ns.output_dir, None


def _child_sidecar_path(env):
    """[B94 R2 Q4] Where a compare child writes its sidecar: the file the parent named in the child's environment (its
    family folder). None = not named (a single fit, or a module from before that change): the output folder."""
    return (env.get("S88_COMPARE_CHILD_SIDECAR") or None) if env.get("S88_COMPARE_MODELS_CHILD") else None


def _sidecar_split_check(cwd, module_args, seed, who, held=None):
    """[s129a Q5] One split check of a Step 5 run's own record: the sidecar under the run's --output-dir
    (cwd-relative, the module's default models/reinforcement) must carry step5_split.seed == seed and
    step5_split.permutation_sha256 == sha256(RandomState(seed).permutation(n_total)).
    [s136b R2-Q5] module_args = the module argv after the script path; the folder is resolved by the
    module's own parser (_module_output_dir), not by matching the literal option name.
    [B94 R2 Q4] held = the sidecar file the compare parent named for this child; it is read instead."""
    if held:
        path = os.path.join(cwd, held)
    else:
        out_dir, err = _module_output_dir(module_args)
        if err:
            return {"who": who, "sidecar": None, "ok": False, "error": err}
        path = os.path.join(cwd, out_dir, "best_model.meta.json")
    rec = {"who": who, "sidecar": os.path.abspath(path), "ok": False}
    try:
        with open(path) as f:
            sp = json.load(f).get("step5_split") or {}
    except (OSError, ValueError) as e:
        rec["error"] = f"{type(e).__name__}: {e}"
        return rec
    rec.update(seed=sp.get("seed"), n_total=sp.get("n_total"), permutation_sha256=sp.get("permutation_sha256"))
    try:
        exp = _perm_sha256(_ORIG_RANDOM_STATE(seed).permutation(int(sp["n_total"])))
    except (KeyError, TypeError, ValueError) as e:
        rec["error"] = f"no usable step5_split: {type(e).__name__}: {e}"
        return rec
    rec["expected_sha256"] = exp
    rec["ok"] = sp.get("seed") == seed and sp.get("permutation_sha256") == exp
    return rec


def readback(rest, calls, env_cuda_at_start):
    """[item 7 U1] What this Step 5 ran on, read after the module returned (device), and the
    Step 2 arguments the module parsed (argparse takes the last occurrence)."""
    torch = sys.modules.get("torch")
    dev = {"cuda_visible_devices_at_start": env_cuda_at_start,
           "torch_imported": torch is not None, "torch_cuda_initialized": None,
           "torch_cuda_device_count": None,
           "child_calls_cuda_visible_devices": sorted({str(c.get("env_cuda_visible_devices"))
                                                       for c in calls})}
    if torch is not None:
        try:
            dev["torch_cuda_initialized"] = bool(torch.cuda.is_initialized())
            if dev["torch_cuda_initialized"]:
                dev["torch_cuda_device_count"] = int(torch.cuda.device_count())
        except Exception as e:                                  # noqa: BLE001 -- recorded
            dev["torch_cuda_error"] = f"{type(e).__name__}: {e}"
    cfg = _opt(rest, "--step2-config")
    pin = None
    if cfg is not None:
        root, _ext = os.path.splitext(cfg)
        pin = root + ".pin.json"                    # utils/step2_config.pin_path_for
    return {"device": dev,
            "step2": {"step2_apply": _opt(rest, "--step2-apply") or "off",
                      "step2_config": _file_id(cfg), "step2_pin": _file_id(pin),
                      "step3_binding": _file_id(_opt(rest, "--step3-binding")),
                      "survivors": _file_id(_opt(rest, "--survivors"))}}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1],
                                 allow_abbrev=False)   # no silent prefix matching (ADDENDUM_4 Fix 2)
    ap.add_argument("--split-seed", type=int, required=True)
    ap.add_argument("--capture-dir", required=True)
    ap.add_argument("--script", required=True, help="path to meta_prediction_optimizer_anti_overfit.py")
    ap.add_argument("--target-field", default=DEFAULT_TARGET,
                    help="Step 5 training target (default holdout_quality = today, no rewrite); "
                         "or holdout_hits, holdout_features.<name>")
    ap.add_argument("--readback", choices=["off", "on"], default="off",
                    help="[item 7 U1] on: shim_summary.json also records what this Step 5 ran on "
                         "(device: CUDA_VISIBLE_DEVICES, torch CUDA state after the module, each "
                         "child call's CUDA_VISIBLE_DEVICES) and the Step 2 arguments the module got "
                         "(--step2-apply, --step2-config and its pin, --step3-binding, each with its "
                         "sha256). off (default) = the summary as before")
    ap.add_argument("rest", nargs=argparse.REMAINDER, help="-- then the module's own CLI arguments")
    a = ap.parse_args()
    rest = a.rest[1:] if a.rest[:1] == ["--"] else a.rest
    # The module's parser takes the LAST --survivors in any spelling (--survivors=PATH, or an
    # abbreviation such as --surv). The rewrite below and the driver's L3 check key on the literal
    # token, so any other spelling would let the module read a file nobody checked (Beta
    # X-E2E-WF-VOTE R1 Q2; lead ADDENDUM_4 Fix 3). Refused before the module runs.
    odd = [t for t in rest if t.startswith("--surv") and t != "--survivors"
           and ("--survivors".startswith(t.split("=", 1)[0]))]
    if rest.count("--survivors") > 1:
        odd.append("--survivors (given %d times)" % rest.count("--survivors"))
    if odd and os.environ.get("E2E_SHIM_MUTANT") != "survivors_eq_allowed":
        raise SystemExit(f"[E2E-SHIM] refuse: {odd} names the survivors file in a form the module "
                         f"would take but the shim and the driver do not check; use one literal "
                         f"'--survivors PATH'")
    cap = os.path.abspath(a.capture_dir)
    os.makedirs(cap, exist_ok=False)  # fail closed on reuse
    env_cuda_at_start = os.environ.get("CUDA_VISIBLE_DEVICES")
    script = os.path.abspath(a.script)

    target = {"field": a.target_field, "default": DEFAULT_TARGET,
              "module_key": MODULE_TARGET_KEY, "rewritten": False}
    if a.target_field != DEFAULT_TARGET:
        if rest.count("--survivors") != 1 or rest.index("--survivors") + 1 >= len(rest):
            raise SystemExit("[E2E-SHIM] refuse: a non-default --target-field needs exactly one "
                             "'--survivors PATH' in the module arguments")
        j = rest.index("--survivors") + 1
        src = os.path.abspath(rest[j])
        tag = a.target_field.replace(".", "_")
        dst = os.path.join(cap, f"survivors_target_{tag}.json")
        target.update(derive_target_file(src, dst, a.target_field))
        target.update(rewritten=True, original_survivors=src, original_sha256=_sha_file(src),
                      derived_survivors=dst, derived_sha256=_sha_file(dst))
        if os.environ.get("E2E_SHIM_MUTANT") == "target_not_passed":   # self-test mutant only
            target["mutant"] = "target_not_passed"
        else:
            rest = rest[:j] + [dst] + rest[j + 1:]
        print(f"[E2E-SHIM] target {a.target_field}: derived survivors {dst} "
              f"(sha256 {target['derived_sha256']}, {target['rows']} rows)", flush=True)

    # [S115] a module with its own --split-seed gets the shim's seed (docstring, point 1).
    # [s122a R-3] detected in either quote style, not only the single-quoted literal (a double-quoted
    # declaration was silently missed: the module then used its own default seed and the shim recorded no
    # first permutation). Whether the seed actually reached the module is checked after the run.
    _src = open(script, "rb").read()
    module_takes_seed = b"'--split-seed'" in _src or b'"--split-seed"' in _src
    split_seed_passed = False
    if module_takes_seed:
        given = _opt(rest, "--split-seed")
        if given is None:
            rest = rest + ["--split-seed", str(a.split_seed)]
        else:
            try:
                same = int(given) == a.split_seed
            except ValueError:
                same = False
            if not same:
                raise SystemExit(f"[E2E-SHIM] refuse: module argument --split-seed {given!r} differs from "
                                 f"the shim's --split-seed {a.split_seed}")
        split_seed_passed = True

    calls = []
    first_perm = {}
    split_checks = []          # [s129a Q5] one per sidecar checked (single fit, or each successful compare child)
    _script_real = os.path.realpath(script)

    # --- 1. seed and record the first permutation -------------------------
    np.random.seed(a.split_seed)
    _orig_perm = np.random.permutation

    def _record_perm(out):
        if not first_perm:
            arr = np.asarray(out)
            first_perm.update({
                "n": int(arr.size),
                "sha256": _perm_sha256(arr),
                "head": [int(v) for v in arr[:5]],
            })
        else:
            first_perm.setdefault("later_calls", 0)
            first_perm["later_calls"] += 1

    def _perm(x):
        out = _orig_perm(x)
        _record_perm(out)
        return out
    np.random.permutation = _perm

    if module_takes_seed:  # [S115] the module's local generator: record its permutation the same way
        _OrigRandomState = np.random.RandomState

        class _RecordingRandomState(_OrigRandomState):
            def permutation(self, x):
                out = super().permutation(x)
                _record_perm(out)
                return out
        np.random.RandomState = _RecordingRandomState

    # --- 2. record child processes -----------------------------------------
    _orig_run = subprocess.run

    def _run(cmd, *args, **kw):
        t0 = time.time()
        proc = _orig_run(cmd, *args, **kw)
        i = len(calls)
        cwd = kw.get("cwd") or os.getcwd()
        argv = list(cmd) if isinstance(cmd, (list, tuple)) else [str(cmd)]
        script_arg = argv[1] if len(argv) > 1 else None
        resolved = os.path.realpath(os.path.join(cwd, script_arg)) if script_arg else None
        rec = {
            "i": i, "argv": argv, "cwd": os.path.abspath(cwd), "script_resolved": resolved,
            "script_sha256": (hashlib.sha256(open(resolved, "rb").read()).hexdigest()
                              if resolved and os.path.isfile(resolved) else None),
            "returncode": proc.returncode, "seconds": round(time.time() - t0, 3),
            "env_cuda_visible_devices": (kw.get("env") or os.environ).get("CUDA_VISIBLE_DEVICES"),
        }
        for name in ("stdout", "stderr"):
            v = getattr(proc, name, None)
            if isinstance(v, bytes):
                v = v.decode("utf-8", "replace")
            if v is not None:
                p = os.path.join(cap, f"call_{i:04d}.{name}.txt")
                with open(p, "w") as f:
                    f.write(v)
                rec[name + "_file"] = os.path.basename(p)
        # [s129a Q5] a compare child (this module re-invoked) that succeeded: check its sidecar NOW, as the child
        # left it. [B94 R2 Q4] It is in the file the parent named, not in models/reinforcement
        if module_takes_seed and split_seed_passed and resolved == _script_real and proc.returncode == 0:
            split_checks.append(_sidecar_split_check(cwd, argv[2:], a.split_seed, f"compare child {i}",
                                                     _child_sidecar_path(kw.get("env") or os.environ)))
        calls.append(rec)
        with open(os.path.join(cap, "calls.jsonl"), "a") as f:
            f.write(json.dumps(rec) + "\n")
        return proc
    subprocess.run = _run

    # --- run the module unchanged ------------------------------------------
    _capture_module_parser()   # [s136b R2-Q5] reuse the module's own parser to find its output folder
    sys.argv = [script] + rest
    rc = 0
    t0 = time.time()
    try:
        runpy.run_path(script, run_name="__main__")
    except SystemExit as e:
        rc = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    except BaseException as e:
        rc = 1
        import traceback
        traceback.print_exc()
    finally:
        # [s122a R-3] fail loudly when a seedable module's split did not use the shim's seed: the first
        # recorded permutation (a seedable module's split, drawn from a local RandomState) must equal
        # RandomState(shim seed).permutation(n). Anything else means the module ran on a different split.
        seed_reached = None
        compare_children = [c for c in calls if c["script_resolved"] == _script_real]
        if rc == 0 and module_takes_seed and split_seed_passed:
            if compare_children:
                # [s129a Q5] --compare-models: the parent draws no split; each successful child's sidecar is
                # its record (checked as the child exited). At least one child must have succeeded.
                seed_reached = bool(split_checks) and all(c["ok"] for c in split_checks)
                if not seed_reached:
                    print(f"[E2E-SHIM] FAIL: compare mode: {len(split_checks)} successful child sidecar(s) "
                          f"checked, failing {[c['who'] for c in split_checks if not c['ok']]}; the seed did not "
                          f"reach every child's split", file=sys.stderr, flush=True)
            elif not first_perm:
                seed_reached = False
                print("[E2E-SHIM] FAIL: module declares --split-seed but no permutation was recorded; "
                      "the seed did not reach a recorded split", file=sys.stderr, flush=True)
            else:
                _exp = _perm_sha256(_OrigRandomState(a.split_seed).permutation(int(first_perm["n"])))
                # [s129a Q5] the single fit's own record must say the same
                split_checks.append(_sidecar_split_check(os.getcwd(), rest, a.split_seed, "single fit"))
                seed_reached = first_perm["sha256"] == _exp and split_checks[-1]["ok"]
                if not seed_reached:
                    print(f"[E2E-SHIM] FAIL: module declares --split-seed but its first permutation "
                          f"(n={first_perm['n']}) sha256 {first_perm['sha256'][:16]} vs "
                          f"RandomState({a.split_seed}) sha256 {_exp[:16]}, sidecar check {split_checks[-1]}; "
                          f"the seed did not reach the split", file=sys.stderr, flush=True)
            if not seed_reached:
                rc = 1
        summary = {
            "kind": "e2e_step5_shim", "label": "NON-CERTIFYING DIAGNOSTIC",
            "script": script,
            "script_sha256": hashlib.sha256(_src).hexdigest(),
            "argv": rest, "cwd": os.getcwd(), "split_seed": a.split_seed, "target": target,
            "split_seed_passed_to_module": split_seed_passed,
            "split_seed_reached_module": seed_reached,
            "split_seed_checks": split_checks,
            "first_permutation": first_perm, "exit_code": rc,
            "wall_seconds": round(time.time() - t0, 3),
            "child_calls": len(calls),
            "child_failures": sum(1 for c in calls if c["returncode"] != 0),
            "child_scripts": sorted({c["script_resolved"] for c in calls if c["script_resolved"]}),
        }
        if a.readback == "on":
            summary["readback"] = readback(rest, calls, env_cuda_at_start)
        with open(os.path.join(cap, "shim_summary.json"), "w") as f:
            json.dump(summary, f, indent=2)
        print(f"[E2E-SHIM] exit {rc}; child calls {summary['child_calls']}, "
              f"failures {summary['child_failures']}; first permutation {first_perm.get('sha256')}",
              flush=True)
    sys.exit(rc)


if __name__ == "__main__":
    main()
