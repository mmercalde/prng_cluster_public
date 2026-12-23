#!/usr/bin/env python3
"""[B150 fix round, s512a] mutants: one exact text edit each (must hit exactly once), applied in a hard-linked farm of
the NEW tree (the mutated file is unlinked first, so the source tree is never written). Each mutant runs its killing
tests with B150_ROOT=<farm>, PYTHONDONTWRITEBYTECODE=1, CUDA_VISIBLE_DEVICES=''. KILLED = the selection fails.

usage: mutants_s512a.py <NEW tree> <scratch dir> [mutant id ...]
CPU only; synthetic fixtures only. Nothing here measures hit rate.
"""
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MPO = "meta_prediction_optimizer_anti_overfit.py"
IB = "models/inference_bundle.py"
PG = "prediction_generator.py"
LD = "tests/test_ch14_diag_land_defaults.py"
FIX = "tests/test_b150_fix_s512a.py"
R2C = "tests/test_b150_r2c_s481a.py"

# id: (item, file, old, new, [(test file, -k selection)])
MUTANTS = {
    "M1a_policy_not_in_identity": (1, MPO,
        '            ident["nn_nan_fill_policy"] = self._b150_effective_fill_policy()\n',
        '            pass\n', [(FIX, "q9")]),
    "M1b_no_version": (1, MPO,
        '        return f"{B150_NN_FILL_POLICY}@v{B150_NN_FILL_POLICY_VERSION}"\n',
        '        return B150_NN_FILL_POLICY\n', [(FIX, "q9")]),
    "M1c_warn_fraction_in_identity": (1, MPO,
        '        return f"{B150_NN_FILL_POLICY}@v{B150_NN_FILL_POLICY_VERSION}"\n',
        '        return f"{B150_NN_FILL_POLICY}@v{B150_NN_FILL_POLICY_VERSION}"'
        ' + str(getattr(self, "_cli_nn_nan_fill_warn_fraction", 0.5))\n', [(FIX, "q9")]),
    "M1d_trees_get_the_key": (1, MPO,
        '        if self.model_type == "neural_net":\n            ident["nn_nan_fill_policy"]',
        '        if True:\n            ident["nn_nan_fill_policy"]', [(FIX, "q9")]),
    "M2a_range_end_off_by_one": (2, MPO,
        '    return [[int(a), int(b) - 1] for a, b in zip(edges[0::2], edges[1::2])]\n',
        '    return [[int(a), int(b)] for a, b in zip(edges[0::2], edges[1::2])]\n',
        [(FIX, "two_matrices or recover_every_cell or size_of_the_record")]),
    "M2b_locations_dropped": (2, MPO,
        '        locations[name] = per\n', '        pass\n',
        [(FIX, "two_matrices or recover_every_cell or size_of_the_record")]),
    "M2c_target_rows_bounded_again": (2, MPO,
        '            if kind == "nonfinite" and where is not None:\n',
        '            if kind == "nonfinite" and where is not None and len(where) < B150_LOCATION_BOUND:\n',
        [(FIX, "b136_refusal")]),
    "M2d_target_kind_lost": (2, MPO,
        '    return "-Infinity" if v < 0 else "Infinity"\n\n\ndef _b150_target_record',
        '    return "NaN"\n\n\ndef _b150_target_record', [(FIX, "b136_refusal")]),
    "M3a_warnings_cut_at_20": (3, MPO,
        '    return out, len(out)\n\n\ndef _b150_json_rows',
        '    return out[:B150_LOCATION_BOUND], len(out)\n\n\ndef _b150_json_rows',
        [(FIX, "equality_boundary or past_the_sidecar_bound")]),
    "M3b_equality_warns": (3, MPO,
        '            if ft > threshold or fv > threshold:\n',
        '            if ft >= threshold or fv >= threshold:\n', [(FIX, "equality_boundary")]),
    "M3c_zeroed_not_counted": (3, MPO,
        '            "cells_filled_listed": int(filled + zeroed),\n',
        '            "cells_filled_listed": int(filled),\n', [(FIX, "zeroed")]),
    "M3d_missing_record_skipped": (3, MPO,
        '                st.setdefault("missing", []).append(\n',
        '                (lambda *a: None)(\n', [(FIX, "zeroed")]),
    "M3e_folds_past_bound_not_warned": (3, MPO,
        '        _all_cv = {**st.get("cv_over", {}), **st["cv"]}\n',
        '        _all_cv = dict(st["cv"])\n', [(FIX, "past_the_sidecar_bound")]),
    "M4a_bundle_check_removed": (4, IB,
        '        if _nf_why:\n            raise BundleError(',
        '        if False:\n            raise BundleError(', [(FIX, "q3")]),
    "M4b_step6_check_removed": (4, PG,
        '        if _nf_why:\n            raise self._nn_refusal(_nf_why + ".")\n',
        '        if False:\n            raise self._nn_refusal(_nf_why + ".")\n', [(FIX, "q3")]),
    "M4c_absent_zero_list_reads_as_empty": (4, IB,
        '        out["nan_fill_zero_columns"] = None if _zc is None else [int(j) for j in _zc]\n',
        '        out["nan_fill_zero_columns"] = [] if _zc is None else [int(j) for j in _zc]\n', [(FIX, "q3")]),
    "M5a_call_count_not_checked": (5, LD,
        'cf_ok and cf != cb and len(cf) == len(cb) and any(',
        'cf_ok and cf != cb and any(', [(FIX, "q7")]),
    "M5b_final_full_pair_not_checked": (5, LD,
        'cf[-1][j:j + 2] == ["--diagnostics-level", "full"] for j in range(len(cf[-1]) - 1)',
        'True for j in range(1)', [(FIX, "q7")]),
}


def farm(src: Path, dst: Path, rel: str, old: str, new: str):
    if dst.exists():
        shutil.rmtree(dst)
    subprocess.run(["cp", "-al", str(src), str(dst)], check=True)
    p = dst / rel
    text = p.read_text()
    n = text.count(old)
    if n != 1:
        raise SystemExit(f"{dst.name}: the edit hits {n} times in {rel}")
    p.unlink()                       # break the hard link: the NEW tree is never written
    p.write_text(text.replace(old, new))


def run(src: Path, scratch: Path, mid: str):
    item, rel, old, new, tests = MUTANTS[mid]
    dst = scratch / "farm" / mid
    farm(src, dst, rel, old, new)
    env = dict(os.environ, B150_ROOT=str(dst), PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="")
    outs = []
    killed = False
    for tf, sel in tests:
        log = scratch / "logs" / f"{mid}.log"
        p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(src / tf), "-k", sel,
                            "--basetemp", str(scratch / "bt" / mid)], cwd=str(src), env=env,
                           capture_output=True, text=True, timeout=3600)
        log.write_text(p.stdout + p.stderr)
        tail = (p.stdout.strip().splitlines() or ["?"])[-1]
        fails = [l.split(" ")[1] for l in p.stdout.splitlines() if l.startswith("FAILED ")]
        outs.append(f"{tf} -k '{sel}': rc {p.returncode}; {tail}; failed: {fails[:6]}")
        # KILLED only on a real test failure: pytest rc 1 with failed tests and no setup/collection error
        killed = killed or (p.returncode == 1 and bool(fails) and " error" not in tail)
    shutil.rmtree(dst)
    return mid, item, killed, outs


def main():
    src, scratch = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    ids = sys.argv[3:] or list(MUTANTS)
    (scratch / "logs").mkdir(parents=True, exist_ok=True)
    (scratch / "farm").mkdir(parents=True, exist_ok=True)
    (scratch / "bt").mkdir(parents=True, exist_ok=True)    # pytest needs the --basetemp parent
    with ThreadPoolExecutor(max_workers=int(os.environ.get("MUT_WORKERS", "4"))) as ex:
        res = list(ex.map(lambda m: run(src, scratch, m), ids))
    n_k = 0
    for mid, item, killed, outs in res:
        n_k += killed
        print(f"{mid} (item {item}): {'KILLED' if killed else 'SURVIVED'}")
        for o in outs:
            print(f"    {o}")
    print(f"{n_k}/{len(res)} killed")
    return 0 if n_k == len(res) else 1


if __name__ == "__main__":
    sys.exit(main())
