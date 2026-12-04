#!/usr/bin/env python3
"""
Self-test for LL-13: lineage fields on the selfplay candidate, carried through promotion.
CPU only. Synthetic candidate records only; no draw history is read. Nothing here measures
hit rate, and no gate judges a seed.

Source:  origin/selfplay-nn 1338194 (chapter_13_acceptance.py :66-82, :253-278, :755-785,
         :913-973), rebuilt on main; the hit_rate_shadow gate (LL-12) is NOT part of this.
Record:  docs/drafts/item6_v1/RECONCILIATION_SELFPLAY_20261203.md section 12 (Q4 table);
         docs/exchange/from_beta/X-SELFPLAY-DESIGN_R2_BETA_REVIEW.md Q4 (LL-13 row).
Owner:   logs/e2e_session/OWNER_RULING_defaults_20261123.txt item 4 (promote_lineage = keep as
         default ONLY when landed and with his yes then). Until then the default stays 'drop'.

  --promote-lineage drop|keep   (unset = watcher_policies.json selfplay.promote_lineage, else drop)

Gates
  L1 default parity   [DEF-ABSENT]  lineage absent: the real CLI (--validate-selfplay, --json,
                                    --promote) gives the same rc, stdout, stderr (log times
                                    stripped) and byte-identical files as the pristine file
                                    (blob of chapter_13_acceptance.py at BASE_COMMIT, sha256 pinned),
                                    clock frozen in both
                      [DEF-PRESENT] well-formed lineage present, default 'drop': same
                      [DEF-API]     to_dict without lineage = pristine; positional call form works
  L2 keep             [LIN-KEEP] [LIN-LOADER] [LIN-OLD] [LIN-POLICY] [LIN-CLI] [LIN-MODE]
                      [LIN-ONE-MODE]  validate and promote read the mode from one place (F7)
                      [DEF-MALFORMED-DROP] (in L1) malformed, wrongly typed, NaN, infinite and huge
                                      lineage under drop: byte parity with the pristine CLI (F2, F6)
  L3 malformed        [MAL-KEEP-TYPES] under keep, every malformed / wrongly typed / non-finite /
                                      huge field: REJECT naming it, no exception; promote_candidate
                                      returns False and writes nothing (F1, F3, F8)
                      [MAL-DROP-IGNORED] under drop the same records validate and promote, no
                                      lineage check runs (lead decision s90cf)
                      [MAL-CLI]       --promote --promote-lineage keep: rc 1, no traceback, every
                                      lineage reason printed and logged, no ACCEPT logged
                      [MAL-KEEP-ONLY] fingerprint mismatch / unknown section / schema-invalid
                                      transforms: refused under keep, old behaviour under drop
  L4 inert            [INERT-READERS] no other tracked .py names promote_lineage; the active file
                                      is read only by the selfplay policy loader
  L5 harness          [HARNESS-UNIQUE] four runs started together get four run folders (F5)

Run:  python3 -u tests/test_c13_lineage_ll13.py                all gates
      python3 -u tests/test_c13_lineage_ll13.py --only L2      one gate
      python3 -u tests/test_c13_lineage_ll13.py --mutants      every mutant against its gate
      L_CODE_ROOT=<tree> ...                                   test another code root

Mutants are applied in memory (never written as .py), in this process and in every CLI child.
KILLED = the credited gate fails on its own tag and the mutated text was found (hit counter > 0).
Outputs go under L_SELFTEST_DIR (default <repo>/logs/c13_lineage_ll13_selftest/<stamp>/,
git-ignored). The CLI children pin os.getpid (the telemetry record carries the PID) and freeze
the clock; nothing else is normalised except the log time prefix on stderr.
"""
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
import types
from datetime import datetime, timezone
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

REPO = Path(__file__).resolve().parents[1]
CODE = Path(os.environ.get("L_CODE_ROOT", REPO)).resolve()
PY = sys.executable
# Run folder unique per run (fix pass 1, F5): time to the second + PID + random suffix, so two
# runs started in the same second (lanes sharing a tree) never share or delete each other's folder.
WORK = Path(os.environ.get("L_SELFTEST_DIR",
                           REPO / "logs" / "c13_lineage_ll13_selftest" /
                           f"{time.strftime('run_%Y%m%dT%H%M%S')}_{os.getpid()}_{os.urandom(4).hex()}"))
MUTANT = os.environ.get("L_MUTANT") or None
MUT_HITS = {"n": 0}
F_ = "chapter_13_acceptance.py"
# Pristine: the last commit that touched chapter_13_acceptance.py before LL-13 (equal to HEAD
# f66b534's blob). Read with git show; the sha256 pin guards against a wrong blob.
BASE_COMMIT = "cd6804a0ea5720354fb21dd2c8661fb9af54fef3"
BASE_SHA256 = "e908476c6e78c2420a7e5c05fc025da387970335db9c9fadbd9ef92ce8f581a3"
FROZEN = datetime(2026, 12, 4, 1, 2, 3, 456789, tzinfo=timezone.utc)


def check(cond, tag, msg=""):
    if not cond:
        raise AssertionError(f"[{tag}] {msg}")


# ===================================================================== MUTANTS =============
MUTANTS = {
    "ML01": ('PROMOTE_LINEAGE_DEFAULT = "drop"', 'PROMOTE_LINEAGE_DEFAULT = "keep"',
             "L1", "the default becomes keep"),
    "ML02": ('            if d.get(k) is None:\n                d.pop(k, None)',
             '            if False:\n                d.pop(k, None)',
             "L1", "to_dict grows four null keys for an old candidate"),
    "ML03": ('            status=data.get("status", "unknown"),\n            **lineage',
             '            status=data.get("status", "unknown"),',
             "L2", "the parser drops the lineage fields (the old behaviour Beta found)"),
    "ML04": ('        if promote_lineage == "keep":\n            from policy_transform import compute_policy_fingerprint\n            transforms',
             '        if False:\n            from policy_transform import compute_policy_fingerprint\n            transforms',
             "L2", "keep does not write the lineage into the active file"),
    "ML05": ('                "fingerprint": compute_policy_fingerprint({"transforms": transforms}),',
             '                "fingerprint": candidate.fingerprint,',
             "L2", "the active fingerprint is copied, not recomputed (old candidate gets null)"),
    "ML06": ('            promote_lineage = sp.get("promote_lineage", PROMOTE_LINEAGE_DEFAULT)',
             '            promote_lineage = PROMOTE_LINEAGE_DEFAULT',
             "L2", "the watcher_policies.json setting is ignored"),
    "ML07": ('        if promote_lineage not in PROMOTE_LINEAGE_MODES:\n            raise ValueError',
             '        if False:\n            raise ValueError',
             "L2", "an unknown promote_lineage value is accepted"),
    "ML08": ('            success = engine.promote_candidate(candidate, promote_lineage=args.promote_lineage)',
             '            success = engine.promote_candidate(candidate)',
             "L2", "--promote-lineage keep validates under keep but promotes under drop"),
    "ML09": ('        violations.extend(self.lineage_violations(candidate, promote_lineage))',
             '        pass',
             "L3", "validation does not judge the lineage fields"),
    "ML10": ('        if bad:\n            logger.error(f"Promotion refused',
             '        if False:\n            logger.error(f"Promotion refused',
             "L3", "promote_candidate writes a malformed record"),
    "ML11": ('        if p is not None and not isinstance(p, str):',
             '        if False:',
             "L3", "a non-string parent is accepted"),
    "ML12": ('        fp_ok = f is None or (isinstance(f, str) and len(f) == 16',
             '        fp_ok = f is None or (isinstance(f, str) and len(f) > 0',
             "L3", "a fingerprint of the wrong length is accepted"),
    "ML13": ('                        and math.isfinite(d))',
             '                        and True)',
             "L3", "a NaN fitness_delta is accepted"),
    "ML14": ('                d_ok = (not isinstance(d, bool) and isinstance',
             '                d_ok = (True and isinstance',
             "L3", "a boolean fitness_delta is accepted"),
    "ML15": ('                    if sec in t and not isinstance(t[sec], dict):',
             '                    if False:',
             "L3", "a non-object transform section is accepted"),
    "ML16": ('            if not isinstance(t, dict):\n                v.append(f"lineage: transforms must be an object',
             '            if False:\n                v.append(f"lineage: transforms must be an object',
             "L3", "non-object transforms are accepted"),
    "ML17": ('                    if v.startswith("lineage: "):\n                        print(f"      - {v}")',
             '                    if False:\n                        print(f"      - {v}")',
             "L3", "the CLI refusal does not say why"),
    "ML18": ('        if got is not None and f is not None and fp_ok and got != f:',
             '        if False:',
             "L3", "keep accepts a fingerprint that does not match the transforms"),
    "ML19": ('        if promote_lineage != "keep":\n            return []',
             '        if False:\n            return []',
             "L3", "lineage checks run under drop (old behaviour changed; lead s90cf: drop runs none)"),
    "ML20": ('        if extra:\n            v.append(f"lineage: transforms names unknown section',
             '        if False:\n            v.append(f"lineage: transforms names unknown section',
             "L3", "keep accepts an unknown transform section"),
    "ML21": ('        if not ok:\n            v.extend(f"lineage: transforms invalid',
             '        if False:\n            v.extend(f"lineage: transforms invalid',
             "L3", "keep accepts transforms the selfplay loader would discard"),
    # fix pass 1 (s90cf): the five survivors of attack s90cx (F3 X1 X2 X4 X5 X6) and F1 F2 F7 F8
    "ML22": ('                for sec in LINEAGE_TRANSFORM_SECTIONS:\n                    if sec in t',
             '                for sec in ("filter",):\n                    if sec in t',
             "L3", "X1: only the filter section is type-checked"),
    "ML23": ('isinstance(f, str) and len(f) == 16', 'isinstance(f, str) and len(f) >= 16',
             "L3", "X2: a fingerprint longer than 16 characters is accepted"),
    "ML24": ('        if not ok:\n            v.extend(f"lineage: transforms invalid',
             '        if not ok and f is not None:\n            v.extend(f"lineage: transforms invalid',
             "L3", "X4: the schema check is skipped when the fingerprint is null"),
    "ML25": ('if v.startswith("lineage: "):\n                        print(f"      - {v}")',
             'if v.startswith("lineage: "):\n                        print(f"      - {v}"); break',
             "L3", "X5: the CLI prints only the first lineage reason"),
    "ML26": ('        if p is not None and not isinstance(p, str):',
             '        if p is not None and not isinstance(p, (str, list, dict)):',
             "L3", "X6: a list or object parent is accepted"),
    "ML27": ('        except Exception as e:   # a wrongly typed field the schema check',
             '        except ZeroDivisionError as e:   # a wrongly typed field the schema check',
             "L3", "F1: a wrongly typed transform crashes the schema check (traceback, rc 99)"),
    "ML28": ('        except Exception as e:\n            got = None',
             '        except ZeroDivisionError as e:\n            got = None',
             "L3", "F1: a transform that cannot be fingerprinted crashes validation"),
    "ML29": ('            got = compute_policy_fingerprint({"transforms": tr})\n        except',
             '            got = compute_policy_fingerprint({"transforms": tr}) if f is not None else None\n        except',
             "L3", "F1: fingerprint not computed at validation; ACCEPT logged, then promotion crashes"),
    "ML30": ('                    if isinstance(o, float) and not math.isfinite(o):',
             '                    if False:',
             "L3", "F8: NaN or infinity inside the transforms is accepted under keep"),
    "ML31": ('            except OverflowError:   # an int too large for a float',
             '            except ZeroDivisionError:   # an int too large for a float',
             "L3", "F2 under keep: a huge integer fitness_delta crashes (OverflowError)"),
    "ML32": ('            except Exception as e:   # e.g. an int past the str-digits limit',
             '            except ZeroDivisionError as e:   # e.g. an int past the str-digits limit',
             "L3", "the refusal message crashes on an int past the str-digits limit"),
    "ML33": ('        promote_lineage = self.resolve_promote_lineage(promote_lineage)\n        violations = []',
             '        promote_lineage = self.resolve_promote_lineage(promote_lineage if promote_lineage '
             'is not None else (policies.get("selfplay", {}) or {}).get("promote_lineage"))'
             '\n        violations = []',
             "L2", "F7: validate reads the mode from its policies argument, promote from the engine"),
}


def code_source():
    src = (CODE / F_).read_text(encoding="utf-8")
    m = MUTANTS.get(MUTANT)
    if m and m[0] in src:
        MUT_HITS["n"] += 1
        src = src.replace(m[0], m[1], 1)
    return src


def base_source():
    p = subprocess.run(["git", "-C", str(REPO), "show", f"{BASE_COMMIT}:{F_}"], capture_output=True, check=True)
    got = hashlib.sha256(p.stdout).hexdigest()
    if got != BASE_SHA256:
        raise RuntimeError(f"pristine blob sha256 {got} != pinned {BASE_SHA256}")
    return p.stdout.decode("utf-8")


class FrozenDT(datetime):
    @classmethod
    def now(cls, tz=None):
        return FROZEN if tz is not None else FROZEN.replace(tzinfo=None)

    @classmethod
    def utcnow(cls):
        return FROZEN.replace(tzinfo=None)


def load_c13(which, freeze=False):
    """Load chapter_13_acceptance from the pristine blob ('base') or the code root ('code',
    with the mutant applied). Other imports come from the code root (unchanged by LL-13)."""
    if str(CODE) not in sys.path:
        sys.path.insert(0, str(CODE))
    src = base_source() if which == "base" else code_source()
    mod = types.ModuleType("chapter_13_acceptance")
    mod.__file__ = str(CODE / F_)
    sys.modules["chapter_13_acceptance"] = mod
    exec(compile(src, str(CODE / F_), "exec"), mod.__dict__)
    if freeze:
        mod.datetime = FrozenDT
        import modules.learning_telemetry as lt
        lt.datetime = FrozenDT
    return mod


_MOD = {}


def C():
    if "c" not in _MOD:
        _MOD["c"] = load_c13("code")
    return _MOD["c"]


def launch(which, argv):
    """--launch mode: the real main() of the chosen source, clock frozen, PID pinned (the
    telemetry record and banner carry os.getpid(); this is a child process of its own)."""
    os.getpid = lambda: 4242
    mod = load_c13(which, freeze=True)
    sys.argv = [F_] + argv
    sys.stderr.write(f"L_MUTANT_HITS {MUT_HITS['n']}\n")
    sys.stderr.flush()
    return mod.main()


def run_cli(which, argv, cwd):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", L_CODE_ROOT=str(CODE))
    if which == "base":
        env.pop("L_MUTANT", None)
    p = subprocess.run([PY, "-u", str(Path(__file__).resolve()), "--launch", which] + argv,
                       cwd=str(cwd), env=env, capture_output=True, text=True, timeout=300)
    err = []
    for ln in p.stderr.splitlines():
        if ln.startswith("L_MUTANT_HITS "):
            if which == "code":
                MUT_HITS["n"] += int(ln.split()[1])
            continue
        err.append(re.sub(r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d ", "", ln))
    return p.returncode, p.stdout, "\n".join(err)


def tree(d):
    return {str(p.relative_to(d)): p.read_bytes() for p in sorted(Path(d).rglob("*")) if p.is_file()}


# ================================================================== fixtures ===============
def fp(transforms):
    sys.path.insert(0, str(CODE))
    from policy_transform import compute_policy_fingerprint
    return compute_policy_fingerprint({"transforms": transforms})


T_FILTER = {"filter": {"enabled": True, "field": "score", "operator": "gte", "threshold": 0.5,
                       "min_survivors": 100}}
T_EMPTY = {}
T_BAD_SCHEMA = {"filter": {"enabled": True, "operator": "gte"}}          # field missing
T_UNKNOWN = {"filter": {"enabled": False}, "shuffle": {"enabled": True}}


def cand(pid="c1", lineage=None, **over):
    d = {"schema_version": "1.1.0", "policy_id": pid, "created_at": "2026-12-04T00:00:00+00:00",
         "source": "selfplay", "model_type": "xgboost", "fitness": 0.6, "val_r2": 0.9,
         "metrics": {"survivor_count": 2000, "train_val_gap": 1.0, "fold_std": 0.001,
                     "training_time_ms": 100},
         "parameters": {"model_type": "xgboost", "n_estimators": 10}, "episode_id": "ep_1",
         "survivors_source": "fixture/survivors.json", "status": "candidate"}
    d.update(over)
    if lineage is not None:
        d.update(lineage)
    return d


def orch_lineage(transforms, parent="policy_p0", delta=0.0125):
    """The four fields as selfplay_orchestrator.py:1636-1680 writes them."""
    return {"parent_policy_id": parent, "fitness_delta": delta, "fingerprint": fp(transforms),
            "transforms": transforms}


ABSENT = {
    "good": cand("good"),
    "low_fitness": cand("low_fitness", fitness=0.1),
    "low_r2_and_survivors": cand("low_r2", val_r2=0.2,
                                 metrics={"survivor_count": 10, "train_val_gap": 9.0}),
    "escalate": cand("esc", metrics={"survivor_count": 2000, "train_val_gap": 1.0, "fold_std": 0.5,
                                     "training_time_ms": 90000}),
    "wrong_source": cand("ws", source="manual", status="active"),
    "sparse": {"policy_id": "sparse", "source": "selfplay", "status": "candidate", "fitness": 0.7,
               "val_r2": 0.95, "metrics": {"survivor_count": 5000}},
}
PRESENT = {
    "orch_empty": cand("orch_empty", orch_lineage(T_EMPTY)),
    "orch_filter": cand("orch_filter", orch_lineage(T_FILTER)),
    "orch_first_episode": cand("orch_first", {"parent_policy_id": None, "fitness_delta": None,
                                              "fingerprint": None, "transforms": {}}),
    "orch_reject": cand("orch_reject", orch_lineage(T_FILTER), fitness=0.1),
    # Consistency problems only judged under keep: drop keeps the old behaviour.
    "fp_mismatch": cand("fp_mismatch", dict(orch_lineage(T_FILTER), fingerprint="0" * 16)),
    "bad_schema": cand("bad_schema", orch_lineage(T_BAD_SCHEMA)),
    "unknown_section": cand("unknown_section", orch_lineage(T_UNKNOWN)),
}
MALFORMED = {   # name: (record, field the message must name)
    "transforms_list": (cand("m1", {"transforms": [1, 2]}), "transforms"),
    "transforms_str": (cand("m2", {"transforms": "filter"}), "transforms"),
    "section_str": (cand("m3", {"transforms": {"filter": "on"}}), "transforms.filter"),
    "parent_int": (cand("m4", {"parent_policy_id": 7}), "parent_policy_id"),
    # the format message itself (a mismatch message also names "fingerprint")
    "fp_short": (cand("m5", {"fingerprint": "abc"}), "16 lowercase hex"),
    "fp_upper": (cand("m6", {"fingerprint": "ABCDEF0123456789"}), "16 lowercase hex"),
    "fp_int": (cand("m7", {"fingerprint": 12345}), "16 lowercase hex"),
    "delta_str": (cand("m8", {"fitness_delta": "0.1"}), "fitness_delta"),
    "delta_nan": (cand("m9", {"fitness_delta": float("nan")}), "fitness_delta"),
    "delta_bool": (cand("m10", {"fitness_delta": True}), "fitness_delta"),
}
# Fix pass 1 (lead decision s90cf): under drop these are ignored exactly as f66b534 ignores them.
# Each is compared against the pristine file in L1 [DEF-MALFORMED-DROP]; under keep each must be a
# named "lineage:" refusal with no exception (L3 [MAL-KEEP-TYPES]).
#   name: (lineage, text the keep refusal must contain)
TYPE_CASES = {
    "minsurv_str": ({"transforms": {"filter": {"enabled": True, "field": "x", "operator": "gte",
                                               "threshold": 0.1, "min_survivors": "5"}},
                     "fingerprint": "0" * 16}, "transforms invalid"),
    "mask_int": ({"transforms": {"mask": {"exclude_features": 5}}}, "transforms invalid"),
    "mask_dicts": ({"transforms": {"mask": {"enabled": True, "exclude_features": [{"a": 1}]}}},
                   "transforms invalid"),
    "window_str": ({"transforms": {"window": {"enabled": True, "start_index": "a", "end_index": 3}}},
                   "transforms invalid"),
    "nan_window": ({"transforms": {"window": {"enabled": True, "start_index": float("nan"),
                                              "end_index": 3}}}, "NaN or infinity"),
    "inf_nested": ({"transforms": {"weight": {"enabled": False, "params": {"a": [1, float("-inf")]}}}},
                   "NaN or infinity"),
    "delta_inf": ({"fitness_delta": float("inf")}, "fitness_delta"),
    "delta_huge": ({"fitness_delta": 10 ** 400}, "fitness_delta"),
    "section_weight_list": ({"transforms": {"weight": [1]}}, "transforms.weight"),
    "section_mask_str": ({"transforms": {"mask": "x"}}, "transforms.mask"),
    "section_window_int": ({"transforms": {"window": 3}}, "transforms.window"),
    "fp_long": ({"fingerprint": "0" * 17}, "16 lowercase hex"),
    "parent_list": ({"parent_policy_id": ["p"]}, "parent_policy_id"),
    "parent_dict": ({"parent_policy_id": {"id": "p"}}, "parent_policy_id"),
    "bad_schema_nofp": (dict(transforms=T_BAD_SCHEMA, fingerprint=None), "transforms invalid"),
}
POLICIES = {
    "min100": {"selfplay": {"min_survivor_count": 100}},
    "none": {},
}


def fresh(name):
    d = WORK / name
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    return d


def setup_run(d, record, policies):
    d.mkdir(parents=True, exist_ok=True)
    (d / "cand.json").write_text(json.dumps(record, indent=2))
    if policies is not None:
        (d / "pol.json").write_text(json.dumps(policies, indent=2))
    else:
        shutil.copy2(REPO / "watcher_policies.json", d / "pol.json")


SEQ = [["--validate-selfplay", "cand.json"], ["--validate-selfplay", "cand.json", "--json"],
       ["--promote", "cand.json"], ["--history", "--json"]]


def parity(name, record, policies, tag, extra=()):
    """Run SEQ on the pristine file and on the code root; compare everything."""
    root = WORK / "parity" / name
    for which in ("base", "code"):
        setup_run(root / which, record, policies)
    for argv in SEQ:
        a = list(argv) + ["--policies", "pol.json"]
        rb = run_cli("base", a, root / "base")
        rc = run_cli("code", a + list(extra), root / "code")
        for i, what in enumerate(("rc", "stdout", "stderr")):
            check(rb[i] == rc[i], tag, f"{name} {argv}: {what} differs\nbase: {str(rb[i])[-600:]}\n"
                                        f"code: {str(rc[i])[-600:]}")
    tb, tc = tree(root / "base"), tree(root / "code")
    check(sorted(tb) == sorted(tc), tag, f"{name}: file sets differ {sorted(tb)} vs {sorted(tc)}")
    diff = [k for k in tb if tb[k] != tc[k]]
    check(not diff, tag, f"{name}: bytes differ in {diff}")
    return sorted(tb)


# ===================================================================== GATES ===============
def test_L1_default_parity():
    fresh("parity")
    files = set()
    for pol_name, pol in list(POLICIES.items()) + [("watcher_policies_json", None)]:
        for n, r in ABSENT.items():
            files.update(parity(f"absent_{n}_{pol_name}", r, pol, "DEF-ABSENT"))
    for n, r in PRESENT.items():
        files.update(parity(f"present_{n}", r, POLICIES["min100"], "DEF-PRESENT"))
    # fix pass 1 (F2, F6): malformed, wrongly typed, NaN, infinite and huge lineage under drop:
    # same rc, stdout, stderr and bytes as the pristine file, default and explicit drop
    for n, (r, _f) in MALFORMED.items():
        files.update(parity(f"maldrop_{n}", r, POLICIES["min100"], "DEF-MALFORMED-DROP"))
    for n, (lin, _w) in TYPE_CASES.items():
        files.update(parity(f"typedrop_{n}", cand(n, lin), POLICIES["min100"], "DEF-MALFORMED-DROP"))
    for n in ("delta_huge", "nan_window", "mask_int"):
        files.update(parity(f"typedrop_explicit_{n}", cand(n, TYPE_CASES[n][0]), POLICIES["min100"],
                            "DEF-MALFORMED-DROP", extra=("--promote-lineage", "drop")))
    check("learned_policy_active.json" in files and "acceptance_decisions.jsonl" in files
          and any(f.startswith("telemetry/") for f in files), "DEF-ABSENT",
          f"the comparison did not cover the promotion outputs: {sorted(files)}")
    print(f"   L1 compared files: {sorted(files)}", flush=True)
    base = load_c13("base")
    sys.modules.pop("chapter_13_acceptance", None)
    _MOD.clear()
    cur = C()
    for n, r in ABSENT.items():
        check(cur.SelfplayCandidate.from_dict(r).to_dict() == base.SelfplayCandidate.from_dict(r).to_dict(),
              "DEF-API", f"{n}: to_dict differs from the pristine one")
    os.chdir(fresh("api"))
    (WORK / "api" / "pol.json").write_text(json.dumps(POLICIES["min100"]))
    eng = cur.Chapter13AcceptanceEngine(policies_path="pol.json")
    dec = eng.validate_selfplay_candidate(cur.SelfplayCandidate.from_dict(ABSENT["good"]), POLICIES["min100"])
    check(dec.result.value == "accept", "DEF-API", f"positional call: {dec.result.value} {dec.violations}")


def _engine(d, policies):
    os.chdir(d)
    (d / "pol.json").write_text(json.dumps(policies))
    return C().Chapter13AcceptanceEngine(policies_path=str(d / "pol.json"))


def test_L2_keep():
    m = C()
    d = fresh("keep")
    eng = _engine(d, POLICIES["min100"])
    c = m.SelfplayCandidate.from_dict(cand("k1", orch_lineage(T_FILTER)))
    dec = eng.validate_selfplay_candidate(c, promote_lineage="keep")
    check(dec.result.value == "accept", "LIN-KEEP", f"{dec.result.value} {dec.violations}")
    proj = d / "proj"
    proj.mkdir()
    act_path = proj / "learned_policy_active.json"
    check(eng.promote_candidate(c, output_path=str(act_path), promote_lineage="keep") is True,
          "LIN-KEEP", "promote returned False")
    act = json.loads(act_path.read_text())
    check(act.get("transforms") == T_FILTER and act.get("fingerprint") == fp(T_FILTER)
          and act.get("parent_policy_id") == "policy_p0" and act.get("fitness_delta") == 0.0125
          and act.get("promote_lineage") == "keep", "LIN-KEEP", f"active policy {act}")
    # the selfplay loader (the only reader of the active file) takes it as valid
    sys.path.insert(0, str(CODE))
    import policy_conditioned_episode as pce
    pol, loaded = pce.load_active_policy(str(proj))
    check(loaded and pol.get("transforms") == T_FILTER, "LIN-LOADER", f"loader: loaded={loaded} {pol}")
    # an old candidate (no lineage) still promotes under keep, with transforms {}
    old = m.SelfplayCandidate.from_dict(cand("k_old"))
    p_old = d / "active_old.json"
    check(eng.validate_selfplay_candidate(old, promote_lineage="keep").result.value == "accept"
          and eng.promote_candidate(old, output_path=str(p_old), promote_lineage="keep"),
          "LIN-OLD", "old candidate did not promote under keep")
    a_old = json.loads(p_old.read_text())
    check(a_old.get("transforms") == {} and a_old.get("fingerprint") == fp({})
          and a_old.get("parent_policy_id") is None, "LIN-OLD", f"old candidate active {a_old}")
    # the watcher_policies.json setting is honoured when no argument is given
    d2 = fresh("keep_policy")
    eng2 = _engine(d2, {"selfplay": {"min_survivor_count": 100, "promote_lineage": "keep"}})
    p2 = d2 / "active.json"
    check(eng2.promote_candidate(c, output_path=str(p2)) and
          json.loads(p2.read_text()).get("transforms") == T_FILTER, "LIN-POLICY",
          "policies selfplay.promote_lineage=keep not applied")
    check("transforms" not in json.loads(
        (lambda p: (eng.promote_candidate(c, output_path=str(p)), p)[1])(d / "active_drop.json").read_text()),
        "LIN-POLICY", "default (drop) promotion kept the transforms")
    # an unknown mode is refused, by argument and by policies file
    for bad_call in (lambda: eng.validate_selfplay_candidate(c, promote_lineage="maybe"),
                     lambda: _engine(fresh("keep_badmode"), {"selfplay": {"promote_lineage": "yes"}})
                     .promote_candidate(c, output_path=str(WORK / "keep_badmode" / "a.json"))):
        try:
            bad_call()
            raise AssertionError("[LIN-MODE] an unknown promote_lineage value was accepted")
        except ValueError as e:
            check("promote_lineage must be one of" in str(e), "LIN-MODE", str(e))
    check(not (WORK / "keep_badmode" / "a.json").exists(), "LIN-MODE", "file written under a bad mode")
    # F7: validation and promotion read the mode from one place (argument, else the engine's
    # policies file); the policies argument of validate sets thresholds only
    fpm = m.SelfplayCandidate.from_dict(PRESENT["fp_mismatch"])
    dk = eng2.validate_selfplay_candidate(fpm, POLICIES["min100"])          # engine says keep
    check(dk.result.value == "reject" and any("fingerprint mismatch" in v for v in dk.violations),
          "LIN-ONE-MODE", f"engine keep, policies arg without the key: {dk.result.value} {dk.violations}")
    dd = eng.validate_selfplay_candidate(                                   # engine says drop
        fpm, {"selfplay": {"min_survivor_count": 100, "promote_lineage": "keep"}})
    p_dd = d / "active_one_mode.json"
    check(dd.result.value == "accept" and eng.promote_candidate(fpm, output_path=str(p_dd))
          and "transforms" not in json.loads(p_dd.read_text()), "LIN-ONE-MODE",
          f"engine drop, policies arg keep: {dd.result.value} {dd.violations}")
    # the CLI flag, end to end
    d3 = fresh("keep_cli")
    setup_run(d3, cand("k_cli", orch_lineage(T_FILTER)), POLICIES["min100"])
    rc, out, err = run_cli("code", ["--promote", "cand.json", "--policies", "pol.json",
                                    "--promote-lineage", "keep"], d3)
    check(rc == 0, "LIN-CLI", f"rc {rc}\n{out[-500:]}\n{err[-800:]}")
    a3 = json.loads((d3 / "learned_policy_active.json").read_text())
    check(a3.get("transforms") == T_FILTER and a3.get("fingerprint") == fp(T_FILTER), "LIN-CLI",
          f"CLI keep active {a3}")


def safe(tag, fn):
    """Run fn; any exception is a tagged gate failure (a crash is not a refusal)."""
    try:
        return fn()
    except Exception as e:
        raise AssertionError(f"[{tag}] raised {type(e).__name__}: {e}")


def test_L3_malformed():
    m = C()
    d = fresh("malformed")
    eng = _engine(d, POLICIES["min100"])
    # keep: every malformed field is a named refusal; promote_candidate returns False, writes nothing
    keep_cases = {n: (rec, field) for n, (rec, field) in MALFORMED.items()}
    keep_cases.update({f"t_{n}": (cand(n, lin), why) for n, (lin, why) in TYPE_CASES.items()})
    keep_cases["delta_past_str_limit"] = (cand("dpl", {"fitness_delta": 10 ** 5000}), "fitness_delta")
    for n, (rec, field) in keep_cases.items():
        c = m.SelfplayCandidate.from_dict(rec)
        dec = safe("MAL-KEEP-TYPES", lambda: eng.validate_selfplay_candidate(c, promote_lineage="keep"))
        check(dec.result.value == "reject" and any(v.startswith("lineage: ") and field in v
                                                   for v in dec.violations),
              "MAL-KEEP-TYPES", f"keep {n}: {dec.result.value} {dec.violations}")
        p = d / f"active_keep_{n}.json"
        ok = safe("MAL-KEEP-TYPES", lambda: eng.promote_candidate(c, output_path=str(p), promote_lineage="keep"))
        check(ok is False and not p.exists(), "MAL-KEEP-TYPES", f"keep {n}: promote_candidate wrote {p}")
    # drop (lead decision s90cf): no lineage check runs; the same records validate and promote
    # as the old file does (byte parity with the pristine CLI is L1 [DEF-MALFORMED-DROP])
    for n, (rec, _f) in keep_cases.items():
        c = m.SelfplayCandidate.from_dict(rec)
        dec = safe("MAL-DROP-IGNORED", lambda: eng.validate_selfplay_candidate(c, promote_lineage="drop"))
        check(dec.result.value == "accept" and not any(v.startswith("lineage") for v in dec.violations),
              "MAL-DROP-IGNORED", f"drop {n}: {dec.result.value} {dec.violations}")
        p = d / f"active_drop_{n}.json"
        check(safe("MAL-DROP-IGNORED", lambda: eng.promote_candidate(c, output_path=str(p))) is True
              and "transforms" not in json.loads(p.read_text()), "MAL-DROP-IGNORED", f"drop {n}: not promoted")
    # the CLI under keep says why (every lineage reason), logs it, never ACCEPTs, never a traceback
    two = cand("two", {"parent_policy_id": 7, "fitness_delta": "x"})
    cli_cases = [("section_str", MALFORMED["section_str"][0], ["transforms.filter"]),
                 ("delta_nan", MALFORMED["delta_nan"][0], ["fitness_delta"]),
                 ("two_fields", two, ["parent_policy_id", "fitness_delta"]),
                 ("mask_int", cand("mi", TYPE_CASES["mask_int"][0]), ["transforms invalid"]),
                 ("minsurv_str", cand("ms", TYPE_CASES["minsurv_str"][0]), ["transforms invalid"]),
                 ("nan_window", cand("nw", TYPE_CASES["nan_window"][0]), ["NaN or infinity"])]
    for n, rec, fields in cli_cases:
        dc = d / f"cli_{n}"
        setup_run(dc, rec, POLICIES["min100"])
        rc, out, err = run_cli("code", ["--promote", "cand.json", "--policies", "pol.json",
                                        "--promote-lineage", "keep"], dc)
        check(rc == 1 and "Traceback" not in err, "MAL-CLI", f"{n}: rc {rc}\n{out[-600:]}\n{err[-600:]}")
        reasons = [ln for ln in out.splitlines() if ln.strip().startswith("- lineage: ")]
        for fld in fields:
            check(any(fld in ln for ln in reasons), "MAL-CLI", f"{n}: '{fld}' not among printed reasons {reasons}")
        check(not (dc / "learned_policy_active.json").exists(), "MAL-CLI", f"{n}: active file written")
        log = [json.loads(x) for x in (dc / "acceptance_decisions.jsonl").read_text().splitlines() if x.strip()]
        check(log and all(e.get("result") != "accept" for e in log), "MAL-CLI", f"{n}: ACCEPT logged {log}")
        check(all(any(fld in json.dumps(e) for e in log) for fld in fields), "MAL-CLI", f"{n}: log {log}")
    # consistency problems: refused under keep, the old behaviour under drop
    for n, why in (("fp_mismatch", "fingerprint mismatch"), ("bad_schema", "transforms invalid"),
                   ("unknown_section", "unknown section")):
        c = m.SelfplayCandidate.from_dict(PRESENT[n])
        dk = eng.validate_selfplay_candidate(c, promote_lineage="keep")
        check(dk.result.value == "reject" and any(why in v for v in dk.violations), "MAL-KEEP-ONLY",
              f"keep {n}: {dk.result.value} {dk.violations}")
        pk = d / f"active_keep_{n}.json"
        check(eng.promote_candidate(c, output_path=str(pk), promote_lineage="keep") is False
              and not pk.exists(), "MAL-KEEP-ONLY", f"keep {n}: written")
        dd = eng.validate_selfplay_candidate(c, promote_lineage="drop")
        check(dd.result.value == "accept", "MAL-KEEP-ONLY", f"drop {n}: {dd.result.value} {dd.violations}")
        pd = d / f"active_drop_{n}.json"
        check(eng.promote_candidate(c, output_path=str(pd)) is True and pd.exists(), "MAL-KEEP-ONLY",
              f"drop {n}: not promoted")


def test_L4_inert():
    p = subprocess.run(["git", "-C", str(REPO), "grep", "-l", "promote_lineage", "--", "*.py"],
                       capture_output=True, text=True)
    hits = [h for h in p.stdout.split() if h != F_ and not h.startswith("tests/")]
    check(not hits, "INERT-READERS", f"tracked code outside Chapter 13 names promote_lineage: {hits}")
    p = subprocess.run(["git", "-C", str(REPO), "grep", "-l", "learned_policy_active", "--", "*.py"],
                       capture_output=True, text=True)
    readers = sorted(h for h in p.stdout.split() if not h.startswith("tests/"))
    allowed = ["chapter_13_acceptance.py", "policy_conditioned_episode.py", "selfplay_orchestrator.py"]
    check(readers == allowed, "INERT-READERS",
          f"files naming the active policy file changed: {readers} (expected {allowed}); re-check "
          f"that no counted path reads the lineage before accepting")


def test_L5_harness():
    """F5: two runs of this file started together get distinct run folders."""
    env = {k: v for k, v in os.environ.items() if k != "L_SELFTEST_DIR"}
    ps = [subprocess.Popen([PY, "-u", str(Path(__file__).resolve()), "--print-work"], env=env,
                           stdout=subprocess.PIPE, text=True) for _ in range(4)]
    outs = [p.communicate(timeout=120)[0].strip() for p in ps]
    check(all(outs) and len(set(outs)) == len(outs), "HARNESS-UNIQUE", f"run folders collide: {outs}")


GATES = [test_L1_default_parity, test_L2_keep, test_L3_malformed, test_L4_inert, test_L5_harness]


def _gate_id(fn):
    return fn.__name__.split("_")[1]


def run_gate(fn):
    try:
        fn()
        return {"gate": fn.__name__, "status": "PASS"}
    except AssertionError as e:
        return {"gate": fn.__name__, "status": "FAIL", "class": "BEHAVIOUR", "error": str(e)}
    except Exception as e:
        return {"gate": fn.__name__, "status": "FAIL", "class": "CRASH", "error": f"{type(e).__name__}: {e}",
                "tb": traceback.format_exc()[-1500:]}
    finally:
        os.chdir(REPO)


def main(argv):
    if argv[:1] == ["--launch"]:
        return launch(argv[1], argv[2:])
    if argv[:1] == ["--print-work"]:
        print(WORK, flush=True)
        return 0
    WORK.mkdir(parents=True, exist_ok=True)
    if "--mutants" in argv:
        return run_mutants()
    sel = GATES
    if "--only" in argv:
        pfx = argv[argv.index("--only") + 1]
        sel = [g for g in GATES if _gate_id(g) == pfx]
    results = []
    for fn in sel:
        t = time.time()
        r = run_gate(fn)
        r["seconds"] = round(time.time() - t, 2)
        results.append(r)
        line = f"{r['status']:4s} {fn.__name__:30s} {r['seconds']:7.2f}s"
        if r["status"] == "FAIL":
            line += f"  {r['class']}: {r['error'][:600]}"
            if r.get("tb"):
                line += "\n" + r["tb"]
        print(line, flush=True)
    summary = {"work": str(WORK), "code": str(CODE), "mutant": MUTANT, "mutant_hits": MUT_HITS["n"],
               "results": results}
    (WORK / (f"result_{MUTANT}.json" if MUTANT else "result.json")).write_text(
        json.dumps(summary, indent=2, default=str))
    print(f"RESULT_JSON {json.dumps({'mutant': MUTANT, 'hits': MUT_HITS['n'], 'status': [(r['gate'], r['status'], r.get('error', '')[:300]) for r in results]})}", flush=True)
    n_fail = sum(r["status"] == "FAIL" for r in results)
    print(f"{len(results) - n_fail} passed, {n_fail} failed; outputs {WORK}", flush=True)
    return 1 if n_fail else 0


def run_mutants():
    from concurrent.futures import ThreadPoolExecutor
    src = (CODE / F_).read_text(encoding="utf-8")
    bad = [k for k, m in MUTANTS.items() if src.count(m[0]) != 1]
    if bad:
        print(f"mutant anchors not found exactly once: {bad}", flush=True)
        return 2

    def one(item):
        mid, (_o, _n, gid, desc) = item
        env = dict(os.environ, L_MUTANT=mid, L_SELFTEST_DIR=str(WORK / f"mut_{mid}"), CUDA_VISIBLE_DEVICES="")
        p = subprocess.run([PY, "-u", __file__, "--only", gid], capture_output=True, text=True, env=env,
                           timeout=1800)
        line = next((x for x in p.stdout.splitlines() if x.startswith("RESULT_JSON ")), None)
        if line is None:
            return (mid, gid, desc, "ERROR", p.stderr[-300:])
        res = json.loads(line[len("RESULT_JSON "):])
        stat = res["status"][0] if res["status"] else (gid, "NONE", "")
        tags = {"L1": ("DEF-",), "L2": ("LIN-",), "L3": ("MAL-",), "L4": ("INERT-",), "L5": ("HARNESS-",)}[gid]
        if res["hits"] == 0:
            verdict = "NOT APPLIED"
        elif stat[1] == "PASS":
            verdict = "SURVIVED"
        elif any(f"[{t}" in stat[2] for t in tags):
            verdict = "KILLED"
        else:
            verdict = "FAILED OTHERWISE"
        return (mid, gid, desc, verdict, stat[2][:200])

    n_par = max(1, min(len(MUTANTS), (os.cpu_count() or 2) // 2))
    with ThreadPoolExecutor(max_workers=n_par) as ex:
        rows = list(ex.map(one, MUTANTS.items()))
    for r in rows:
        print(f"{r[0]} {r[1]} {r[3]:10s} {r[2]} | {r[4][:160]}", flush=True)
    (WORK / "mutants.json").write_text(json.dumps(rows, indent=2))
    n_k = sum(r[3] == "KILLED" for r in rows)
    print(f"MUTANTS {n_k}/{len(rows)} killed", flush=True)
    return 0 if n_k == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
