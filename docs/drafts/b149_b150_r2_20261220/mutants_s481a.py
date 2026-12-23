#!/usr/bin/env python3
"""[B149/B150 r2 continued, s481a] mutants of the guards this run added (Beta's four conditions, B149 F2 and F3); each
must be killed (>= 1 failing gate) by the test file named with it, run with B150_ROOT (and B149_MPO) pointing at a
mutant tree. Same farm as mutants_s475a.py (which covers s475a's guards against tests/test_b150_nn_nan_fill.py).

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

R2C = "tests/test_b150_r2c_s481a.py"
ATK = "tests/test_b149_attack_s472a.py"
MUTANTS = {
    # Beta condition 1, no leakage (s475a's M01 again, now against the Step 5 level gate b1)
    "N01_fit_sees_validation": (TST, "_nf.fit(X_train)   # train fold only",
                                "_nf.fit(np.concatenate([X_train, X_val]))", R2C),
    # Beta condition 2, same at prediction (s475a's M09 again, against the round-trip gate b2)
    "N02_bundle_ignores_nan_fill": ("models/inference_bundle.py", "if self.nan_fill:   # [B150 r2]",
                                    "if False:   # [B150 r2]", R2C),
    # Beta condition 3, the named warning and its registered fraction
    "N03_val_fraction_ignored": (MPO, "            if ft > threshold or fv > threshold:",
                                 "            if ft > threshold:", R2C),
    "N04_at_threshold_warns": (MPO, "            if ft > threshold or fv > threshold:",
                               "            if ft >= threshold or fv >= threshold:", R2C),
    "N05_warning_bound_ignored": (MPO, "    return out[:bound], len(out)", "    return out, len(out)", R2C),
    "N06_warning_not_logged": (MPO, "        for _w in _warn:\n            self.logger.warning(",
                               "        for _w in []:\n            self.logger.warning(", R2C),
    "N07_fraction_not_threaded": (MPO, "    optimizer._cli_nn_nan_fill_warn_fraction = getattr(args, 'nn_nan_fill_warn_fraction',",
                                  "    optimizer._cli_nn_nan_fill_warn_fraction_x = getattr(args, 'nn_nan_fill_warn_fraction',", R2C),
    "N08_range_not_checked": (MPO, "    if not (0.0 <= v <= 1.0):   # NaN fails this too", "    if False:", R2C),
    "N09_compare_child_not_told": (MPO, "        if m == \"neural_net\" and _b150_wf != B150_FILL_WARN_FRACTION_DEFAULT:",
                                   "        if False:", R2C),
    "N10_registry_default_differs": ("agents/registry/parameter_registry.py", "                default=0.5,\n",
                                     "                default=0.25,\n", R2C),
    "N11_watcher_type_missing": ("agents/watcher_applied_types.py",
                                 '        "nn_nan_fill_warn_fraction": _f(0.0, 1.0),', "        #", R2C),
    "N12_warning_name_changed": (MPO, 'B150_FILL_WARNING = "B150_NN_FILL_ABOVE_FRACTION"',
                                 'B150_FILL_WARNING = "B150_FILL_HIGH"', R2C),
    # B149 F3 and F2
    "N13_f3_check_off": (MPO, "    if _mode is not None and not _stat.S_ISREG(_mode):", "    if False:", R2C),
    "N14_f2_always_integer_tail": (MPO, "        _f2_tail = tail if found else (", "        _f2_tail = tail if True else (", ATK),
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
    rel, old, new, test = MUTANTS[name]
    src = (REPO / rel).read_text()
    assert src.count(old) == 1, (name, src.count(old))
    d = WORK / name
    if d.exists():
        subprocess.run(["chmod", "-R", "u+w", str(d)], check=False)
        shutil.rmtree(d)
    farm(d / "root", rel, src.replace(old, new))
    env = dict(os.environ, B150_ROOT=str(d / "root"), B149_MPO=str(d / "root" / MPO), CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider",
                        str(REPO / test), "--basetemp", str(d / "pt")],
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
