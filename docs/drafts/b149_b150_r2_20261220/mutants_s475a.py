#!/usr/bin/env python3
"""[B150 r2 s475a] mutants of the round 2 guards; each must be killed (>= 1 failing gate) by
tests/test_b150_nn_nan_fill.py, run with B150_ROOT pointing at a mutant tree.

Usage: python mutants_s475a.py <repo> <scratch dir> [NAME ...]. Each mutant tree is a farm: the mutated file is a copy
with one text change, the two entry scripts are copies, everything else is a symlink into <repo>. One pytest process
(-x, stop at the first failing gate) and one scratch folder per mutant, side by side. CPU only.
"""
import concurrent.futures as cf
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO, WORK = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
ONLY = sys.argv[3:]
MPO = "meta_prediction_optimizer_anti_overfit.py"
TST = "train_single_trial.py"
NF = "utils/nn_nan_fill.py"

MUTANTS = {
    # (b) train-fold statistics, fill value, counts, predict
    "M01_fit_sees_validation": (TST, "_nf.fit(X_train)   # train fold only",
                                "_nf.fit(np.concatenate([X_train, X_val]))"),
    "M02_fill_not_zero": (NF, "    if bad.any():\n        Xs[bad] = 0.0\n", "    if bad.any():\n        Xs[bad] = 1.0\n"),
    "M03_val_not_filled": (TST, "X_val, _nf_vl = _nf.transform(X_val, scaler_mean, scaler_scale, nan_fill_zero_columns)",
                           "_nf_vl = _nf.transform(X_val, scaler_mean, scaler_scale, nan_fill_zero_columns)[1]; "
                           "X_val = (X_val - scaler_mean) / scaler_scale"),
    "M04_val_counts_from_train": (NF, '"val_nan": int(val_counts["nan"][j])', '"val_nan": int(train_counts["nan"][j])'),
    "M05_nan_safe_stats_skipped": (NF, "    if bad.any():\n        for j in", "    if False:\n        for j in"),
    "M06_zero_columns_not_zeroed": (NF, "    if len(zero_columns):\n", "    if False:\n"),
    "M07_checkpoint_without_nan_fill": (TST, "            checkpoint_data['nan_fill'] = nan_fill\n", ""),
    "M08_step6_ignores_nan_fill": ("prediction_generator.py", "if getattr(self, '_nan_fill', None):   # [B150 r2]",
                                   "if False:   # [B150 r2]"),
    "M09_bundle_ignores_nan_fill": ("models/inference_bundle.py", "if self.nan_fill:   # [B150 r2]", "if False:   # [B150 r2]"),
    "M10_loader_drops_nan_fill": ("models/inference_bundle.py", "    if checkpoint.get('nan_fill') is not None:\n",
                                  "    if False:\n"),
    "M11_nan_column_mean_off": (NF, "                mean[j] = finite.mean()\n",
                                     "                mean[j] = np.float32(finite.astype(np.float64).mean() + 1e-3)\n"),
    # the registered setting
    "M12_default_off": (MPO, "parser.add_argument('--nn-nan-fill', choices=['off', 'on'], default='on',",
                        "parser.add_argument('--nn-nan-fill', choices=['off', 'on'], default='off',"),
    "M13_on_passes_no_flag": (MPO, '            return ["--nan-fill", "train_mean"]\n', "            return []\n"),
    "M14_off_passes_flag": (MPO, "        if getattr(self, '_cli_nn_nan_fill', 'on') == 'on':\n            return",
                            "        if True:\n            return"),
    "M15_compare_child_not_told_off": (MPO, 'if m == "neural_net" and args_dict.get("nn_nan_fill") == "off":',
                                       'if False:'),
    "M16_sidecar_block_dropped": (MPO, '            out["nn_nan_fill"] = _b150_fill\n', "            pass\n"),
    "M17_cv_fold_not_noted": (MPO, "                                self._b150_note_fill(output, trial_number, fold_idx)  # [B150 r2]\n", ""),
    "M18_registry_default_off": ("agents/registry/parameter_registry.py",
                                 "                choices=['on', 'off'],\n                default='on',",
                                 "                choices=['on', 'off'],\n                default='off',"),
    "M19_watcher_type_missing": ("agents/watcher_applied_types.py",
                                 '        "nn_nan_fill": _e("on", "off"),  # [B150 r2 s475a]', "        # [B150 r2 s475a]"),
    # (ii) read paths and locations
    "M20_loader_no_fallback": (MPO, "            X_list = y_list = seeds = None   # the partial ijson rows are freed before the second read\n"
                                    "            data = _b150_json_rows(survivors_file)\n",
                               "            raise\n"),
    "M21_schema_no_fallback": (MPO, "        except (ValueError, ijson.JSONError):  # [B150 r2 (ii)] ijson refuses NaN/Infinity: read as the json path\n"
                                    "            data = _b150_json_rows(survivors_file)\n",
                               "        except (ValueError, ijson.JSONError):  # [B150 r2 (ii)] ijson refuses NaN/Infinity: read as the json path\n"
                                    "            raise\n"),
    "M22_step2_rows_no_fallback": ("utils/step2_config.py", "    except (ValueError, ijson.JSONError):\n        pass\n",
                                   "    except (ValueError, ijson.JSONError):\n        raise\n"),
    "M23_target_rows_not_collected": (MPO, "                where.append((i, place))\n", "                pass\n"),
    "M24_location_bound_ignored": (MPO, "    for i, j in zip(rows[:bound], cols[:bound]):", "    for i, j in zip(rows, cols):"),
    "M25_location_record_dropped": (MPO, '            out["step5_nonfinite_features"] = dict(self._b150_nonfinite)\n',
                                    "            pass\n"),
    "M26_target_line_not_printed": (MPO, "        if _b150_target_where:\n            _b150_loc", "        if False:\n            _b150_loc"),
    # added after the land proof's LL6 gates (load-time log line; the predict scaling line always runs)
    "M27_load_logs_a_b150_line": ("models/inference_bundle.py",
                                  "        out[\"nan_fill_zero_columns\"] = [int(j) for j in (checkpoint.get('nan_fill_zero_columns') or [])]\n",
                                  "        out[\"nan_fill_zero_columns\"] = [int(j) for j in (checkpoint.get('nan_fill_zero_columns') or [])]\n"
                                  "        logger.info(f\"[B150] NN NaN fill: {out['nan_fill']}\")\n"),
    "M28_fill_writes_the_input": (NF, "    if np.shares_memory(Xs, X_raw):\n", "    if False:\n"),
}


def farm(dst, rel, text):
    """every directory on the mutated file's path is a real directory, so the write below can never reach REPO"""
    real = {Path(*Path(rel).parts[:k]) for k in range(1, len(Path(rel).parts))}

    def fill(src, out, r0):
        out.mkdir(parents=True, exist_ok=True)
        for e in src.iterdir():
            r = r0 / e.name
            if e.name == ".git" or str(r) == rel:
                continue
            if r in real:
                fill(e, out / e.name, r)
            elif str(r) in (MPO, TST):
                shutil.copy2(e, out / e.name)
            else:
                os.symlink(e, out / e.name)
    fill(REPO, dst, Path(""))
    target = dst / rel
    assert not any(p.is_symlink() for p in [target, *target.parents] if str(p).startswith(str(dst)))
    target.write_text(text)


def run(name):
    rel, old, new = MUTANTS[name]
    src = (REPO / rel).read_text()
    assert src.count(old) == 1, (name, src.count(old))
    d = WORK / name
    if d.exists():
        subprocess.run(["chmod", "-R", "u+w", str(d)], check=False)
        shutil.rmtree(d)
    farm(d / "root", rel, src.replace(old, new))
    env = dict(os.environ, B150_ROOT=str(d / "root"), CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider",
                        str(REPO / "tests/test_b150_nn_nan_fill.py"), "--basetemp", str(d / "pt")],
                       cwd=str(REPO), env=env, capture_output=True, text=True)
    (d / "pytest.log").write_text(p.stdout + p.stderr)
    failed = [l for l in p.stdout.splitlines() if l.startswith("FAILED")][:1]
    summary = [l for l in p.stdout.splitlines() if " passed" in l or " failed" in l][-1:]
    return name, p.returncode, (failed[0].split("::")[-1].split(" ")[0] if failed else "-"), \
        (summary[0] if summary else "(no summary)")


if __name__ == "__main__":
    names = ONLY or list(MUTANTS)
    with cf.ThreadPoolExecutor(max_workers=int(os.environ.get("LANES", "13"))) as ex:
        results = sorted(ex.map(run, names))
    for name, rc, gate, summary in results:
        print(f"{name:34s} {'KILLED' if rc != 0 else 'SURVIVED'}  {gate:62s} {summary}")
    sys.exit(0 if all(rc != 0 for _, rc, _, _ in results) else 1)
