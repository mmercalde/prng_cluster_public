"""[S115] Step 5's train+val/test split is seeded (owner option (a), 2026-12-07 07:42,
OWNER_RULING_r22_package_finish_20261207.txt; already recorded as TODO-E2E-21, carried until now by the E2E shim).

Checks, CPU only, each run in its own copied code tree (tests/s115_step5_tree.py):
  S1 same data + same (default) seed, two separate processes: the same split.
  S2 the record (step5_split) names the seed, its source and the sha256 of the permutation actually used.
  S3 the split does not read or move numpy's global RNG.
  S4 another seed gives another split, recorded as source cli.
  S5 RandomState(seed).permutation equals np.random.seed(seed); np.random.permutation (what the E2E shim did), so
     seeded splits from before this change are reproduced by the same --split-seed.
  S6 the real Step 5 CLI writes step5_split into best_model.meta.json, equal to the in-process record.
  S7 through the E2E shim: the shim's seed reaches the module, and the shim's first_permutation sha256 is the
     module's permutation_sha256.
  [s122a R-3] through the shim with synthetic modules (no model training):
  S8 a double-quoted --split-seed declaration is detected, the seed is passed and demonstrably reaches the
     module's split (first_permutation = RandomState(shim seed).permutation).
  S9 a seedable module whose split ignores the passed seed fails loudly: exit 1, "the seed did not reach",
     split_seed_reached_module false.
  S10 a module without the option is run exactly as before (seed not passed, no reach check, the first global
     permutation still recorded).
  [s129a Q5, Beta X-R22-FINALFIT R1] the reach check reads the module's own record (the sidecar's step5_split):
  S11 the real CLI through the shim: one "single fit" sidecar check, ok.
  S12 compare mode (a synthetic parent that re-invokes itself per family, draws no split itself, archives each
     child's sidecar, the next child overwrites it): exit 0, reached true, one ok check per successful child.
  S13 compare mode with one child ignoring the seed: exit 1, reached false.
  S14 a single fit whose in-process permutation is right but whose sidecar records another split: exit 1.
  [B94 R2 Q4] S17 compare mode where the parent tells each child to write its sidecar into its family folder, as Step 5
     does: that file is checked, not the one in the output folder (a wrong split there does not fail the run, a right
     one there does not save a child that ignored the seed).
Mutants (strict): SM1 seed dropped (unseeded local generator) -> S1; SM2 the global numpy seed used -> S3;
SM3 the shim does not pass its seed -> S7; SM4 the shim detects only the single-quoted literal -> S8;
SM5 the shim's did-the-seed-reach check is skipped -> S9; SM6 compare children not checked (the R1 shim) -> S12;
SM7 the single fit's sidecar check ignored -> S14; SM9 the path the parent gave the child ignored -> S17.
  [s136b, Beta X-R22-FINALFIT R2 Q5] the shim finds the sidecar with the module's own parser, so every spelling
  argparse accepts resolves to the folder the module wrote; a stale sidecar planted in the default folder (one
  that would itself pass the seed check) is never the one read:
  S15 the real CLI through the shim with --output-d PATH (an argparse prefix of --output-dir): exit 0, one ok
      check on PATH/best_model.meta.json.
  S16 the same with --output-dir=PATH.
SM8 the literal-only lookup restored (the R2 shim: `--output-dir` / `--output-dir=` only) -> S15.
"""
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

import s115_step5_tree as T

SNIPPET = r'''
import json, sys
import numpy as np
sys.path.insert(0, sys.argv[1])
import meta_prediction_optimizer_anti_overfit as M
seed = None if sys.argv[3] == "none" else int(sys.argv[3])
np.random.seed(123)
before = np.random.get_state()[1].copy()
o = M.AntiOverfitMetaOptimizer(survivors_file=sys.argv[2], lottery_history=list(range(300)), holdout_draws=60,
                               model_type="lightgbm", device="cpu", split_seed=seed)
after = np.random.get_state()[1]
print("S115JSON " + json.dumps({"test_indices": [int(i) for i in o.test_indices],
                                "record": o.split_record, "global_untouched": bool((before == after).all()),
                                "n": int(len(o.X))}))
'''
SPLIT_LINE = "        indices = np.random.RandomState(self.split_seed).permutation(n_total)\n"
MUTANTS = {
    "SM1_seed_dropped": (("meta_prediction_optimizer_anti_overfit.py", SPLIT_LINE,
                          f"        indices = (np.random.RandomState() if {T.HIT} else None).permutation(n_total)\n"),
                         "S1_same_seed_same_split"),
    "SM2_global_seed": (("meta_prediction_optimizer_anti_overfit.py", SPLIT_LINE,
                         f"        indices = (np.random.seed(self.split_seed), {T.HIT}, "
                         f"np.random.permutation(n_total))[2]\n"),
                        "S3_global_rng_untouched"),
    "SM3_shim_drops_seed": ((T.SHIM_REL, '            rest = rest + ["--split-seed", str(a.split_seed)]\n',
                             f'            rest = rest if {T.HIT} else rest + ["--split-seed", str(a.split_seed)]\n'),
                            "S7_shim_seed_reaches_module"),
    # [s122a R-3] detection falls back to the old single-quote-only text match: a double-quoted declaration
    # is missed, the module runs on its own default seed and the shim records no first permutation -> S8
    "SM4_single_quote_detection_only": (
        (T.SHIM_REL,
         "    module_takes_seed = b\"'--split-seed'\" in _src or b'\"--split-seed\"' in _src\n",
         f"    module_takes_seed = b\"'--split-seed'\" in _src if {T.HIT} "
         f"else b\"'--split-seed'\" in _src or b'\"--split-seed\"' in _src\n"),
        "S8_dq_declaration_detected_and_seed_reaches"),
    # [s122a R-3] the did-the-seed-reach check is skipped: the wrong-seed module exits 0 silently -> S9
    "SM5_seed_reach_check_skipped": (
        (T.SHIM_REL, "        if rc == 0 and module_takes_seed and split_seed_passed:\n",
         f"        if rc == 0 and module_takes_seed and split_seed_passed and not {T.HIT}:\n"),
        "S9_seed_not_reaching_module_fails_loudly"),
    # [s129a Q5] the R1 shim: compare children are not recognised, the parent's missing permutation fails it
    "SM6_compare_children_unchecked": (
        (T.SHIM_REL, "            if compare_children:\n",
         f"            if compare_children and not {T.HIT}:\n"),
        "S12_compare_children_checked_on_their_sidecars"),
    # [s129a Q5] the single fit's sidecar check is ignored (only the in-process permutation counts)
    "SM7_single_fit_sidecar_ignored": (
        (T.SHIM_REL, '                seed_reached = first_perm["sha256"] == _exp and split_checks[-1]["ok"]\n',
         f'                seed_reached = first_perm["sha256"] == _exp and (split_checks[-1]["ok"] or {T.HIT})\n'),
        "S14_single_fit_sidecar_disagreeing_fails"),
    # [s136b R2-Q5] the literal-only output lookup: --output-d falls through to the default folder
    "SM8_literal_only_output_lookup": (
        (T.SHIM_REL, "    out_dir, err = _module_output_dir(module_args)\n",
         f"    out_dir, err = ((_opt(module_args, \"--output-dir\") or os.path.join(\"models\", \"reinforcement\"), "
         f"None) if {T.HIT} else _module_output_dir(module_args))\n"),
        "S15_output_d_abbrev_custom_folder"),
    # [B94 R2 Q4] the path the parent gave the child is ignored: the output folder's sidecar is read after each child
    "SM9_parent_named_path_ignored": (
        (T.SHIM_REL, "    if held:\n", f"    if held and not {T.HIT}:\n"),
        "S17_compare_child_read_where_the_parent_said"),
}
OUTDIR_CLI_TREES = ("base", "SM8_literal_only_output_lookup")
OTHER_SEED = 7
FAKE_N = 240
# [s129a Q5] every synthetic seedable module writes its own sidecar record (step5_split) like Step 5 does
FAKE_SIDECAR = '''
import hashlib, os, subprocess, sys
def write_sidecar(out_dir, seed, idx, n):
    os.makedirs(out_dir, exist_ok=True)
    sha = hashlib.sha256(np.ascontiguousarray(np.asarray(idx).astype(np.int64)).tobytes()).hexdigest()
    with open(os.path.join(out_dir, "best_model.meta.json"), "w") as f:
        json.dump({"step5_split": {"seed": seed, "n_total": n, "permutation_sha256": sha}}, f)
'''
FAKE_DQ = '''import argparse, json
import numpy as np
ap = argparse.ArgumentParser()
ap.add_argument("--split-seed", type=int, default=42)   # double-quoted declaration
ap.add_argument("--n", type=int, default=%d)
ap.add_argument("--output-dir", default="models/reinforcement")
a, _ = ap.parse_known_args()
indices = np.random.RandomState(a.split_seed).permutation(a.n)
''' % FAKE_N + FAKE_SIDECAR + '''
write_sidecar(a.output_dir, a.split_seed, indices, a.n)
print("FAKE " + json.dumps({"seed": a.split_seed, "head": [int(v) for v in indices[:5]]}))
'''
# [s129a Q5] the in-process split is right, but the sidecar records another split (seed 999)
FAKE_LIES = FAKE_DQ.replace("write_sidecar(a.output_dir, a.split_seed, indices, a.n)",
                            "write_sidecar(a.output_dir, a.split_seed, np.random.RandomState(999).permutation(a.n), a.n)")
# [s129a Q5] a compare parent: re-invokes this script once per family (each child a fresh process that draws the
# split and writes the canonical sidecar), archives each child's sidecar, draws no split itself. BAD_CHILD names
# a child (1-based) whose split ignores the seed.
FAKE_COMPARE = '''import argparse, json, shutil
import numpy as np
ap = argparse.ArgumentParser()
ap.add_argument("--split-seed", type=int, default=42)
ap.add_argument("--n", type=int, default=%d)
ap.add_argument("--output-dir", default="models/reinforcement")
ap.add_argument("--child", type=int, default=0)
ap.add_argument("--bad-child", type=int, default=0)
ap.add_argument("--held", type=int, default=0)
a, _ = ap.parse_known_args()
''' % FAKE_N + FAKE_SIDECAR + '''
if a.child:
    seed = 999 if a.child == a.bad_child else a.split_seed
    indices = np.random.RandomState(seed).permutation(a.n)
    held = os.environ.get("S88_COMPARE_CHILD_SIDECAR") if os.environ.get("S88_COMPARE_MODELS_CHILD") else None
    write_sidecar(os.path.dirname(held) if held else a.output_dir, a.split_seed, indices, a.n)
    sys.exit(0)
if a.held:   # [B94 R2 Q4] as Step 5 now does: the child is told to write into its family folder. The sidecar in the
    # output folder is another split's (held 1) or a right one (held 2): the shim must read neither
    write_sidecar(a.output_dir, a.split_seed, np.random.RandomState(999 if a.held == 1 else a.split_seed).permutation(a.n), a.n)
    for k in (1, 2):
        fam = os.path.join(a.output_dir, "compare_models", "run", "family%d" % k)
        os.makedirs(fam)
        subprocess.run([sys.executable, os.path.abspath(sys.argv[0]), "--split-seed", str(a.split_seed), "--n",
                        str(a.n), "--output-dir", a.output_dir, "--child", str(k), "--bad-child", str(a.bad_child)],
                       check=True, env={**os.environ, "S88_COMPARE_MODELS_CHILD": "1",
                                        "S88_COMPARE_CHILD_SIDECAR": os.path.join(fam, "best_model.meta.json")})
    sys.exit(0)
for k in (1, 2):
    subprocess.run([sys.executable, os.path.abspath(sys.argv[0]), "--split-seed", str(a.split_seed), "--n",
                    str(a.n), "--output-dir", a.output_dir, "--child", str(k), "--bad-child", str(a.bad_child)],
                   check=True)
    shutil.copyfile(os.path.join(a.output_dir, "best_model.meta.json"),
                    os.path.join(a.output_dir, "archived_child%d.json" % k))
print("FAKE compare done")
'''
# same module, but the split ignores the CLI seed (a bug the shim must catch, not pass silently)
FAKE_BAD = '''import argparse, json
import numpy as np
ap = argparse.ArgumentParser()
ap.add_argument("--split-seed", type=int, default=42)
ap.add_argument("--n", type=int, default=%d)
a, _ = ap.parse_known_args()
indices = np.random.RandomState(999).permutation(a.n)
print("FAKE " + json.dumps({"seed": a.split_seed, "head": [int(v) for v in indices[:5]]}))
''' % FAKE_N
FAKE_PLAIN = '''import numpy as np
n = %d
indices = np.random.permutation(n)
print("FAKE plain " + str(int(indices[0])))
''' % FAKE_N


def snippet(tree, s5, seed):
    p = subprocess.run([sys.executable, "-B", "-c", SNIPPET, str(tree), str(s5), "none" if seed is None else str(seed)],
                       cwd=tree, env=T.env_for(tree), capture_output=True, text=True, timeout=600)
    line = [l for l in p.stdout.splitlines() if l.startswith("S115JSON ")]
    assert p.returncode == 0 and line, p.stderr[-3000:]
    return json.loads(line[-1][len("S115JSON "):])


def legacy_perm(seed, n):
    np.random.seed(seed)
    return np.random.permutation(n)


def perm_sha(perm):
    import hashlib
    return hashlib.sha256(np.ascontiguousarray(np.asarray(perm).astype(np.int64)).tobytes()).hexdigest()


def run_shim_fake(tree, src, tag, seed=OTHER_SEED, rest=()):
    """[s122a R-3] One shim run against a synthetic module (no model training)."""
    (tree / "fake_step5.py").write_text(src)
    cap = tree / f"shim_fake_{tag}"
    argv = [sys.executable, "-B", str(tree / T.SHIM_REL), "--split-seed", str(seed),
            "--capture-dir", str(cap), "--script", str(tree / "fake_step5.py"), "--"] + list(rest)
    p = subprocess.run(argv, cwd=tree, env=T.env_for(tree), capture_output=True, text=True, timeout=600)
    summ = json.loads((cap / "shim_summary.json").read_text()) if (cap / "shim_summary.json").exists() else None
    return p, summ


def run_fakes(tree):
    od = lambda tag: ["--output-dir", str(tree / f"fake_out_{tag}")]
    return {"dq": run_shim_fake(tree, FAKE_DQ, "dq", rest=["--n", str(FAKE_N)] + od("dq")),
            "bad": run_shim_fake(tree, FAKE_BAD, "bad", rest=["--n", str(FAKE_N)]),
            "plain": run_shim_fake(tree, FAKE_PLAIN, "plain"),
            "lies": run_shim_fake(tree, FAKE_LIES, "lies", rest=["--n", str(FAKE_N)] + od("lies")),
            "cmp": run_shim_fake(tree, FAKE_COMPARE, "cmp", rest=["--n", str(FAKE_N)] + od("cmp")),
            "cmp_bad": run_shim_fake(tree, FAKE_COMPARE, "cmp_bad",
                                     rest=["--n", str(FAKE_N), "--bad-child", "2"] + od("cmp_bad")),
            "held": run_shim_fake(tree, FAKE_COMPARE, "held", rest=["--n", str(FAKE_N), "--held", "1"] + od("held")),
            "held_bad": run_shim_fake(tree, FAKE_COMPARE, "held_bad",
                                      rest=["--n", str(FAKE_N), "--held", "2", "--bad-child", "1"] + od("held_bad"))}


def fake_checks(fobs):
    n = FAKE_N
    exp7 = perm_sha(legacy_perm(OTHER_SEED, n))
    exp999 = perm_sha(np.random.RandomState(999).permutation(n))
    dq, bad, plain = fobs["dq"], fobs["bad"], fobs["plain"]
    lies, cmp_, cmp_bad = fobs["lies"], fobs["cmp"], fobs["cmp_bad"]
    held, held_bad = fobs["held"], fobs["held_bad"]
    ck = lambda r: (r[1] or {}).get("split_seed_checks")
    return {
        "S12_compare_children_checked_on_their_sidecars": (
            cmp_[0].returncode == 0 and (cmp_[1] or {}).get("split_seed_reached_module") is True
            and (cmp_[1] or {}).get("child_calls") == 2
            and [(c.get("who"), c.get("ok"), c.get("seed"), c.get("permutation_sha256")) for c in ck(cmp_) or []]
            == [("compare child 0", True, OTHER_SEED, exp7), ("compare child 1", True, OTHER_SEED, exp7)]
            and (cmp_[1] or {}).get("first_permutation") == {},
            f"rc {cmp_[0].returncode} reached {(cmp_[1] or {}).get('split_seed_reached_module')} checks {ck(cmp_)} "
            f"stderr {cmp_[0].stderr[-300:]!r}"),
        "S13_compare_child_off_seed_fails": (
            cmp_bad[0].returncode == 1 and (cmp_bad[1] or {}).get("split_seed_reached_module") is False
            and [c.get("ok") for c in ck(cmp_bad) or []] == [True, False] and "did not reach" in cmp_bad[0].stderr,
            f"rc {cmp_bad[0].returncode} reached {(cmp_bad[1] or {}).get('split_seed_reached_module')} "
            f"checks {ck(cmp_bad)}"),
        # [B94 R2 Q4] the child's sidecar is read where the parent told it to write, not in the output folder
        "S17_compare_child_read_where_the_parent_said": (
            held[0].returncode == 0 and (held[1] or {}).get("split_seed_reached_module") is True
            and [(c.get("ok"), Path(c["sidecar"]).parent.name) for c in ck(held) or []]
            == [(True, "family1"), (True, "family2")]
            and held_bad[0].returncode == 1 and (held_bad[1] or {}).get("split_seed_reached_module") is False
            and [c.get("ok") for c in ck(held_bad) or []] == [False, True],
            f"held rc {held[0].returncode} checks {ck(held)}; held_bad rc {held_bad[0].returncode} checks {ck(held_bad)} "
            f"stderr {held[0].stderr[-300:]!r}"),
        "S14_single_fit_sidecar_disagreeing_fails": (
            lies[0].returncode == 1 and (lies[1] or {}).get("split_seed_reached_module") is False
            and ((lies[1] or {}).get("first_permutation") or {}).get("sha256") == exp7
            and [c.get("ok") for c in ck(lies) or []] == [False] and "did not reach" in lies[0].stderr,
            f"rc {lies[0].returncode} reached {(lies[1] or {}).get('split_seed_reached_module')} checks {ck(lies)}"),
        "S8_dq_declaration_detected_and_seed_reaches": (
            dq[0].returncode == 0 and (dq[1] or {}).get("split_seed_passed_to_module") is True
            and (dq[1] or {}).get("split_seed_reached_module") is True
            and ((dq[1] or {}).get("first_permutation") or {}).get("sha256") == exp7
            and '"seed": 7' in dq[0].stdout,
            f"rc {dq[0].returncode} passed {(dq[1] or {}).get('split_seed_passed_to_module')} reached "
            f"{(dq[1] or {}).get('split_seed_reached_module')} fp "
            f"{((dq[1] or {}).get('first_permutation') or {}).get('sha256')}"),
        "S9_seed_not_reaching_module_fails_loudly": (
            bad[0].returncode != 0 and (bad[1] or {}).get("split_seed_reached_module") is False
            and ((bad[1] or {}).get("first_permutation") or {}).get("sha256") == exp999
            and "did not reach" in bad[0].stderr and (bad[1] or {}).get("exit_code") == 1,
            f"rc {bad[0].returncode} reached {(bad[1] or {}).get('split_seed_reached_module')} fp "
            f"{((bad[1] or {}).get('first_permutation') or {}).get('sha256')} stderr {bad[0].stderr[-300:]!r}"),
        "S10_non_seedable_module_run_as_before": (
            plain[0].returncode == 0 and (plain[1] or {}).get("split_seed_passed_to_module") is False
            and (plain[1] or {}).get("split_seed_reached_module") is None
            and ((plain[1] or {}).get("first_permutation") or {}).get("sha256") == exp7,
            f"rc {plain[0].returncode} passed {(plain[1] or {}).get('split_seed_passed_to_module')} "
            f"reached {(plain[1] or {}).get('split_seed_reached_module')} fp "
            f"{((plain[1] or {}).get('first_permutation') or {}).get('sha256')}"),
    }


def run_outdir_spelling(tree, s5, lot, tag, spelling, n):
    """[s136b R2-Q5] The real CLI through the shim, output to a custom folder given in `spelling`
    ("abbrev": --output-d PATH, "equals": --output-dir=PATH; both after step5_argv's own --output-dir, so argparse's
    last occurrence is the custom one). A stale sidecar that would pass the seed check is planted in the default
    folder first: reading it instead of PATH's is the bug."""
    custom = tree / f"out_{tag}"
    (tree / "holdout_history.json").write_text(json.dumps(list(range(60))))   # as T.run_step5
    stale_p = tree / "models" / "reinforcement" / "best_model.meta.json"
    stale_p.parent.mkdir(parents=True, exist_ok=True)
    stale_p.write_text(json.dumps({"stale": True, "step5_split": {
        "seed": OTHER_SEED, "n_total": n, "permutation_sha256": perm_sha(legacy_perm(OTHER_SEED, n))}}))
    extra = ["--output-d", str(custom)] if spelling == "abbrev" else [f"--output-dir={custom}"]
    cap = tree / f"shim_{tag}"
    argv = [sys.executable, "-B", str(tree / T.SHIM_REL), "--split-seed", str(OTHER_SEED), "--capture-dir", str(cap),
            "--script", str(tree / "meta_prediction_optimizer_anti_overfit.py"), "--"] + \
        T.step5_argv(tree, s5, lot, "lightgbm", 1, extra)
    p = subprocess.run(argv, cwd=tree, env=T.env_for(tree), capture_output=True, text=True, timeout=1800)
    (tree / f"{tag}.log").write_text(f"argv {argv}\nrc {p.returncode}\n--- stdout\n{p.stdout}\n--- stderr\n{p.stderr}")
    summ_p = cap / "shim_summary.json"
    meta_p = custom / "best_model.meta.json"
    return {"rc": p.returncode, "custom_sidecar": str(meta_p.resolve()),
            "meta": json.loads(meta_p.read_text()) if meta_p.exists() else None,
            "stale_untouched": json.loads(stale_p.read_text()).get("stale") is True,
            "summary": json.loads(summ_p.read_text()) if summ_p.exists() else {}}


def outdir_checks(od):
    res = {}
    for key, name in (("abbrev", "S15_output_d_abbrev_custom_folder"), ("equals", "S16_output_dir_equals_custom_folder")):
        r = od[key]
        sc = r["summary"].get("split_seed_checks") or []
        side = (r["meta"] or {}).get("step5_split") or {}
        res[name] = (
            r["rc"] == 0 and r["summary"].get("split_seed_reached_module") is True and len(sc) == 1
            and sc[0].get("who") == "single fit" and sc[0].get("ok") is True
            and sc[0].get("sidecar") == r["custom_sidecar"] and side.get("seed") == OTHER_SEED
            and sc[0].get("permutation_sha256") == side.get("permutation_sha256") and r["stale_untouched"],
            f"rc {r['rc']} checks {sc} custom {r['custom_sidecar']} custom sidecar split {side}")
    return res


def observe(tree, s5, lot, with_cli=True):
    a, b = snippet(tree, s5, None), snippet(tree, s5, None)
    c = snippet(tree, s5, OTHER_SEED)
    obs = {"a": a, "b": b, "c": c}
    if with_cli:
        obs["cli"] = T.run_step5(tree, s5, lot, trials=1, tag="cli_default")
        obs["shim"] = T.run_step5(tree, s5, lot, trials=1, shim_seed=OTHER_SEED, tag="shim7")
        sp = tree / "shim_shim7" / "shim_summary.json"
        obs["shim_summary"] = json.loads(sp.read_text()) if sp.exists() else {}
    return obs


def checks(obs):
    a, b, c = obs["a"], obs["b"], obs["c"]
    n = a["n"]
    leg = legacy_perm(42, n)
    leg7 = legacy_perm(OTHER_SEED, n)
    res = {
        "S1_same_seed_same_split": (a["test_indices"] == b["test_indices"] and len(a["test_indices"]) == int(n * 0.2),
                                    f"run1 head {a['test_indices'][:5]} run2 head {b['test_indices'][:5]}"),
        "S2_record_names_seed_and_permutation": (
            a["record"].get("seed") == 42 and a["record"].get("seed_source") == "default"
            and a["record"].get("permutation_sha256") == perm_sha(leg) and a["record"].get("n_total") == n,
            f"record {a['record']}"),
        "S3_global_rng_untouched": (a["global_untouched"] and c["global_untouched"],
                                    f"default {a['global_untouched']} seed7 {c['global_untouched']}"),
        "S4_other_seed_other_split": (c["test_indices"] != a["test_indices"] and c["record"].get("seed") == OTHER_SEED
                                      and c["record"].get("seed_source") == "cli",
                                      f"seed7 record {c['record']}"),
        "S5_equals_shim_seeded_global": (a["test_indices"] == [int(i) for i in leg[:len(a["test_indices"])]]
                                         and c["test_indices"] == [int(i) for i in leg7[:len(c["test_indices"])]],
                                         "RandomState(seed).permutation == np.random.seed(seed); permutation"),
    }
    if "cli" in obs:
        cli, sh, summ = obs["cli"], obs["shim"], obs["shim_summary"]
        res["S6_cli_sidecar_records_split"] = (
            cli["rc"] == 0 and (cli["meta"] or {}).get("step5_split") == a["record"],
            f"rc {cli['rc']} sidecar {(cli['meta'] or {}).get('step5_split')}")
        side = (sh["meta"] or {}).get("step5_split") or {}
        res["S7_shim_seed_reaches_module"] = (
            sh["rc"] == 0 and side.get("seed") == OTHER_SEED and side.get("seed_source") == "cli"
            and side.get("permutation_sha256") == c["record"]["permutation_sha256"]
            and (summ.get("first_permutation") or {}).get("sha256") == side.get("permutation_sha256")
            and summ.get("split_seed_passed_to_module") is True,
            f"rc {sh['rc']} sidecar {side} shim first_permutation {(summ.get('first_permutation') or {}).get('sha256')}")
        sc = summ.get("split_seed_checks") or []
        res["S11_single_fit_sidecar_checked"] = (
            sh["rc"] == 0 and summ.get("split_seed_reached_module") is True and len(sc) == 1
            and sc[0].get("who") == "single fit" and sc[0].get("ok") is True
            and sc[0].get("permutation_sha256") == side.get("permutation_sha256"),
            f"checks {sc}")
    return res


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    out = tmp_path_factory.mktemp("s115split")
    s5, lot = T.make_fixture(out)
    jobs = {"base": ()}
    jobs.update({m: (spec[0],) for m, spec in MUTANTS.items()})

    def go(item):
        name, muts = item
        tree = T.build_tree(out / name, muts)
        obs = observe(tree, s5, lot, with_cli=(name in ("base", "SM3_shim_drops_seed")))
        fobs = run_fakes(tree)
        od = None
        if name in OUTDIR_CLI_TREES:   # [s136b R2-Q5]
            n = obs["a"]["n"]
            od = {sp: run_outdir_spelling(tree, s5, lot, f"od_{sp}", sp, n) for sp in ("abbrev", "equals")}
        return name, {"obs": obs, "fobs": fobs, "od": od, "tree": tree, "marks": T.marks(tree)}

    with ThreadPoolExecutor(max_workers=len(jobs)) as ex:
        return dict(ex.map(go, jobs.items()))


def _all_checks(r):
    res = checks(r["obs"])
    res.update(fake_checks(r["fobs"]))
    if r.get("od"):
        res.update(outdir_checks(r["od"]))
    return res


def test_base(results):
    r = results["base"]
    res = _all_checks(r)
    for k, (ok, d) in res.items():
        print(f"[{'PASS' if ok else 'FAIL'}] base {k}: {d}")
    assert r["marks"] == 0
    assert all(ok for ok, _ in res.values()), {k: d for k, (ok, d) in res.items() if not ok}


@pytest.mark.parametrize("mutant", list(MUTANTS))
def test_mutant_killed_strict(results, mutant):
    r = results[mutant]
    credited = MUTANTS[mutant][1]
    res = _all_checks(r)
    failed = [k for k, (ok, _) in res.items() if not ok]
    print(f"[MUTANT] {mutant}: marks {r['marks']} failed {failed} credited {credited}: {res[credited][1]}")
    assert r["marks"] > 0, "mutated line never ran"
    assert credited in failed, f"credited check {credited} did not fire; failed={failed}"
