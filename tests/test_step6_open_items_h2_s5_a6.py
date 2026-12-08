#!/usr/bin/env python3
"""[s117a] tests/test_step6_open_items_h2_s5_a6.py — the four recorded Step 6 open items
(docs/TODO_CONSOLIDATED.md:101-104, Beta X-HASH-POLICY R2 Q8): H2 (a non-UTF-8 checkpoint path),
S5 (a FIFO config), A6 (a named config that fails to read/parse), and the non-path checkpoint_path.

Each gate runs the real Step 6 CLI (prediction_generator.py) in a scratch folder on the e2e fixture,
CPU only, and checks that Step 6 fails closed: exit non-zero, one clear "STEP 6 REFUSED:" line, no
traceback, the earlier canonical prediction retired unchanged (never overwritten), and never a vote
with silently changed settings. A config that is genuinely absent keeps today's defaults (A6
controls).

  H2  sidecar checkpoint_path with a lone surrogate (a JSON \\udcff escape naming a checkpoint file
      whose name carries a raw non-UTF-8 byte): refused by name ("not UTF-8 encodable"), exit 1, no
      traceback, earlier pool retired — with and without step5_identity. Before the fix the boundary
      hashed the file (os.open encodes with surrogateescape) and the loader raised
      UnicodeEncodeError (attack s70x H2).
  NP  sidecar checkpoint_path a non-path (an int): refused by name ("is not a path (type int)"),
      exit 1, no traceback — with and without step5_identity. Before the fix: TypeError traceback.
  S5  a FIFO as --config or as the upstream config: refused by name ("is a FIFO"), exit 1,
      no traceback, never blocked — run with a 90 s time limit so a regression cannot hang the
      suite (attacks s68x S5, s70x: 30 s timeouts). A directory as --config is refused the same
      way. [s124b R1] the refusal now comes from the read itself, the one-open checkpoint pattern
      (_open_config_checked: O_NONBLOCK open, the OPEN fd fstat'ed, refused non-regular, read from
      that fd), so a FIFO swapped in after any earlier check cannot block Step 6 (attack s122c
      risk 1).
  A6  a named config that exists but cannot be read or parsed is refused, exit 1, nothing written:
      upstream unparseable / a directory / bad UTF-8 / a JSON list; main config unparseable / a JSON
      list. Controls: a missing main config keeps the code defaults (exit 0, k=10, no config
      entries) and a missing upstream config keeps the run's own settings (exit 0, k=20,
      step6_config recorded, no upstream entry) — absence is the only allowance (attacks s66x A6,
      s68x: "empty main config: warning, code defaults (k=10), no config entries").
  R2  [s124b, attack s122c risk 2] a checkpoint the loader cannot open is refused by name at the
      boundary even when the sidecar records no step5_identity: a FIFO (90 s time limit), /dev/zero,
      an empty checkpoint_path and a directory each get one clear line, exit 1, no traceback, and
      the earlier pool retired — the same refusal as with a recorded identity. Before the fix the
      pre-load check was skipped without an identity: the FIFO blocked the loader, the rest ended
      in a loader traceback, and the earlier pool was not retired.
  AL  [s125b, owner ruling 2026-12-07
      (logs/e2e_session/OWNER_RULING_step6_absent_config_log_20261207.txt)] a config named as a
      dangling symlink, and --config "" (also upstream_config_file ""), stay "no config": the code
      defaults (main) or the run's own settings (upstream), exit 0, the same pool as main — and
      each adds one stdout line naming the setting, the value given and why it counts as absent
      (dangling link / empty value). The standard warning stays for the --config cases. A
      genuinely absent config (the setting not given) prints nothing new. [s133a, Beta R1 Q4]
      each case prints exactly one absent-reason line (stdout), none on stderr.
  CO  [s133a, Beta X-STEP6-OPEN-ITEMS R1 Q1] the config-only 'scored' route (no --survivor-source,
      the config names survivor_source 'scored') with a malformed main config: refused by name,
      exit 1, earlier pool retired — not argparse exit 2 with the pool left in place. Also with
      no route paths at all. Control: the valid config-only route runs (exit 0).

Mutants (each must turn its gate red for its reason):
  MH2_ENC       the UTF-8 encodability check removed: the surrogate path reaches the loader and
                tracebacks (UnicodeEncodeError) instead of refusing
  MNP_TYPE      the non-path check removed: the int checkpoint_path reaches the loader path and
                tracebacks instead of refusing
  MS5_GUARD     the non-regular-file check inside the one-open config read removed: a FIFO config
                is refused as unparseable instead of by name (and a device would be read)
  MR1_BLOCK     the config open is blocking again: a FIFO at --config hangs Step 6 (the case's
                time limit catches it)
  MR2_BOUNDARY  the boundary hash is skipped again without step5_identity: a FIFO checkpoint hangs
                the loader (the R2 case's time limit catches it)
  MA6_JSON      the upstream read swallows json.JSONDecodeError again: an unparseable upstream
                config is dropped and the run votes (exit 0)
  MA6_FALLBACK  main falls back to PredictionConfig() on any config error again: a corrupt main
                config votes with the default k and exits 0
  MAL_LOG       the absent-reason print is removed: the dangling/empty named-config cases run on
                defaults with no line naming the setting, the value given and the reason
  MCO_PEEK      the s125b peek restored (a parse failure read as None): the config-only scored
                route with a malformed config exits 2 at argparse, earlier pool left in place

Run: python3 tests/test_step6_open_items_h2_s5_a6.py [--only H2,S5] [--no-mutants] [--jobs N]
     or pytest tests/test_step6_open_items_h2_s5_a6.py (gates only).
Red-on-base proof: S117A_BASE=1 python3 tests/test_step6_open_items_h2_s5_a6.py --no-mutants
runs every gate against the unmodified file (git show HEAD:prediction_generator.py) and must go
red for every gate.
Work dir: logs/test_step6_open_items_h2_s5_a6/ (git-ignored). Never commits, never launches anything.
Fixtures are synthetic; nothing here is evidence about hit rate.
"""
import contextlib
import hashlib
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""   # CPU only, set before anything imports torch
REPO = Path(__file__).resolve().parents[1]
PY = sys.executable
WORK = REPO / "logs" / "test_step6_open_items_h2_s5_a6"
PG = "prediction_generator.py"
MUTANT = os.environ.get("S117A_MUTANT", "")
BASELINE = os.environ.get("S117A_BASE", "")
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES="", S88_FORCE_LGBM_CPU="1", PYTHONDONTWRITEBYTECODE="1",
           PYTHONPATH=str(REPO))
ENV.pop("S117A_MUTANT", None)
ENV.pop("S117A_BASE", None)


class GateFail(Exception):
    pass


def check(cond, msg):
    if not cond:
        raise GateFail(msg)


# ------------------------------------------------------------------------------------------------
# mutants: (anchor text in prediction_generator.py, replacement, gate, reason)
# ------------------------------------------------------------------------------------------------
_H2_ENC_CHECK = (
    "            try:\n"
    "                checkpoint_path.encode(\"utf-8\")\n"
    "            except UnicodeEncodeError:\n"
    "                raise _CheckpointIdentityRefusal(\n"
    "                    f\"the model sidecar's checkpoint_path ({checkpoint_path!r}) is not UTF-8 \"\n"
    "                    f\"encodable; Step 6 refuses to load a checkpoint it cannot open as spelled\")\n")
_NP_TYPE_CHECK = (
    "            if not isinstance(checkpoint_path, str):\n"
    "                raise _CheckpointIdentityRefusal(\n"
    "                    f\"the model sidecar's checkpoint_path ({checkpoint_path!r}) is not a path \"\n"
    "                    f\"(type {type(checkpoint_path).__name__}); Step 6 refuses to load a \"\n"
    "                    f\"checkpoint it cannot verify\")\n")
# [s124b R1] the config reads use the one-open checkpoint pattern: _open_config_checked does the
# O_NONBLOCK open + fstat on the OPEN fd + refusal by name, then the read from that fd. Two
# mutants pick the two halves apart: MS5_GUARD drops the fstat refusal (a FIFO is then refused as
# unparseable, not by name), MR1_BLOCK drops the O_NONBLOCK flag (a FIFO blocks the open again).
_CK_OPEN_BLOCK = (
    "    try:\n"
    "        fd = os.open(path, os.O_RDONLY | getattr(os, \"O_NONBLOCK\", 0))\n"
    "    except FileNotFoundError:\n"
    "        raise\n"
    "    except (OSError, ValueError) as e:\n"
    "        raise _ConfigRefusal(f\"{role} {path!r} cannot be opened ({type(e).__name__}: {e})\") from e\n")
_CK_REGULAR_CHECK = (
    "        st = os.fstat(fd)\n"
    "        if not stat.S_ISREG(st.st_mode):\n"
    "            kind = (\"FIFO\" if stat.S_ISFIFO(st.st_mode) else\n"
    "                    \"directory\" if stat.S_ISDIR(st.st_mode) else\n"
    "                    \"socket\" if stat.S_ISSOCK(st.st_mode) else\n"
    "                    \"non-regular file\")\n"
    "            note = \" (a FIFO would block the open)\" if kind == \"FIFO\" else \"\"\n"
    "            raise _ConfigRefusal(f\"{role} {path!r} is a {kind}; Step 6 refuses to open it{note}\")\n")
_BOUNDARY_HASH = "                _pre_ck_sha = _boundary_checkpoint_sha256(_pre_ck_path)\n"
_UP_EXCEPT = (
    "        except FileNotFoundError:\n"
    "            # [s125b, owner ruling 2026-12-07] an upstream config named as a dangling symlink or\n"
    "            # an empty value keeps today's behaviour (no inheritance, the run's own settings,\n"
    "            # exit 0) and adds the one absent-reason line; a genuinely absent upstream (the\n"
    "            # setting not given, a plain missing path) prints nothing new.\n"
    "            _log_absent_config_reason(\"upstream_config_file\", upstream_config)\n"
    "        except _ConfigRefusal:\n"
    "            raise\n"
    "        except Exception as e:\n"
    "            raise _ConfigRefusal(\n"
    "                f\"upstream config {upstream_config!r} cannot be read or parsed \"\n"
    "                f\"({type(e).__name__}: {e})\") from e\n")
_MAIN_EXCEPT = (
    "    except _ConfigRefusal as e:\n"
    "        return _config_refusal(str(e))\n"
    "    except Exception as e:\n"
    "        return _config_refusal(f\"config {args.config!r} cannot be read or parsed \"\n"
    "                               f\"({type(e).__name__}: {e})\")\n")
# [s125b] the one absent-reason print inside _log_absent_config_reason: removing it leaves the
# dangling/empty named-config cases running on defaults with no line naming setting/value/reason.
_ABSENT_REASON_LINE = (
    "    print(f\"Warning: {setting} {value!r} counts as absent ({reason}); treated as not given\")\n")

# [s133a, Beta X-STEP6-OPEN-ITEMS R1 Q1] the early survivor_source peek refuses a malformed main
# config through the shared load; the mutant restores the s125b peek, which read a parse failure
# as None, so the config-only 'scored' route stopped at argparse (exit 2) with the pool in place.
_CO_PEEK = (
    "    try:\n"
    "        section, _sha = _load_main_config_section(path)\n"
    "    except FileNotFoundError:\n"
    "        return None\n"
    "    return section.get('survivor_source')\n")
_CO_PEEK_OLD = (
    "    import io\n"
    "    try:\n"
    "        with _open_config_checked(path, \"config\") as f:\n"
    "            data = json.load(io.TextIOWrapper(f))\n"
    "    except _ConfigRefusal:\n"
    "        raise\n"
    "    except Exception:                                            # noqa: BLE001\n"
    "        return None\n"
    "    if not isinstance(data, dict):\n"
    "        return None\n"
    "    section = data.get('prediction', data)\n"
    "    return section.get('survivor_source') if isinstance(section, dict) else None\n")

MUTANTS = {
    "MH2_ENC": (PG, _H2_ENC_CHECK, "", "H2",
                "the UTF-8 encodability check is gone: the surrogate path reaches the loader and "
                "tracebacks (UnicodeEncodeError) instead of refusing"),
    "MNP_TYPE": (PG, _NP_TYPE_CHECK, "", "NP",
                 "the non-path check is gone: the int checkpoint_path reaches the loader path and "
                 "tracebacks instead of refusing"),
    "MS5_GUARD": (PG, _CK_REGULAR_CHECK, "", "S5",
                  "the fstat regular-file check inside the one-open config read is gone: a FIFO "
                  "config is refused as unparseable instead of by name (and a device would be "
                  "read)"),
    "MR1_BLOCK": (PG, _CK_OPEN_BLOCK,
                  _CK_OPEN_BLOCK.replace("os.O_RDONLY | getattr(os, \"O_NONBLOCK\", 0)",
                                         "os.O_RDONLY"),
                  "S5",
                  "the config open is blocking again: a FIFO at --config hangs Step 6 (the "
                  "case's time limit catches it)"),
    "MR2_BOUNDARY": (PG, _BOUNDARY_HASH,
                     "                _pre_ck_sha = (_boundary_checkpoint_sha256(_pre_ck_path)\n"
                     "                               if isinstance(_want_pre, str) else None)\n",
                     "R2",
                     "the boundary hash is skipped again without step5_identity: a FIFO "
                     "checkpoint hangs the loader (the R2 case's time limit catches it)"),
    "MA6_JSON": (PG, _UP_EXCEPT, "        except (FileNotFoundError, json.JSONDecodeError):\n            pass\n",
                 "A6", "the upstream read swallows JSONDecodeError again: an unparseable upstream "
                       "config is dropped and the run votes"),
    "MA6_FALLBACK": (PG, _MAIN_EXCEPT,
                     "    except Exception as e:\n"
                     "        print(f\"Warning: Could not load config: {e}\")\n"
                     "        config = PredictionConfig()\n",
                     "A6", "main falls back to PredictionConfig() on any config error again: a "
                           "corrupt config votes with the default k and exits 0"),
    "MAL_LOG": (PG, _ABSENT_REASON_LINE, "    pass\n", "AL",
                "the absent-reason print is gone: the dangling/empty named-config cases run on "
                "defaults with no line naming the setting, the value given and the reason"),
    "MCO_PEEK": (PG, _CO_PEEK, _CO_PEEK_OLD, "CO",
                 "the s125b peek again reads a malformed main config as None: the config-only "
                 "'scored' route exits 2 at argparse and the earlier canonical pool stays in "
                 "place"),
}


def src_text(rel):
    real = REPO / rel
    if BASELINE:
        return subprocess.run(["git", "-C", str(REPO), "show", f"HEAD:{rel}"],
                              capture_output=True, text=True, check=True).stdout
    text = real.read_text()
    if MUTANT and MUTANTS[MUTANT][0] == rel:
        _, old, new, _, _ = MUTANTS[MUTANT]
        for o, n in (old if isinstance(old, tuple) else ((old, new),)):
            if text.count(o) != 1:
                raise RuntimeError(f"mutant {MUTANT}: anchor not found once in {rel}: {o[:60]!r}")
            text = text.replace(o, n)
    return text


def src_for(rel):
    """The source to execute for repo file rel: the .py, or a mutated/baseline .src copy."""
    if BASELINE or (MUTANT and MUTANTS[MUTANT][0] == rel):
        tag = "base" if BASELINE else MUTANT
        p = WORK / (MUTANT or "live") / "src" / f"{rel}.{tag}.src"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(src_text(rel))
        return p
    return REPO / rel


BOOT = ("import sys; src=open(sys.argv[1]).read(); f=sys.argv[2]; sys.argv=[f]+sys.argv[3:]; "
        "import os; sys.path.insert(0, os.path.dirname(f)); g={'__name__':'__main__','__file__':f}; "
        "exec(compile(src, f+'@src', 'exec'), g)")


def run_cli(rel, args, cwd, timeout=600, src=None, tag=""):
    cmd = [PY, "-c", BOOT, str(src or src_for(rel)), str(REPO / rel)] + [str(a) for a in args]
    p = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, errors="replace",
                       timeout=timeout, env=ENV)
    (Path(cwd) / f"cli_{Path(rel).stem}{tag}.txt").write_text(
        f"rc {p.returncode}\nargv {args}\n--- stdout\n{p.stdout[-20000:]}\n--- stderr\n{p.stderr[-20000:]}\n")
    return p


# ------------------------------------------------------------------------------------------------
# fixture: the e2e_vote_harness fixture (lightgbm model, dataset, scored survivors, both configs),
# with the data_context fix-up tests/test_hash_policy_b1_b6.py applies (the W2 identity check).
# ------------------------------------------------------------------------------------------------
_F = {}


def fixture():
    if "F" not in _F:
        spec = importlib.util.spec_from_file_location("tvh_fixture_s117a", REPO / "tests" / "test_e2e_vote_harness.py")
        tvh = importlib.util.module_from_spec(spec)
        sys.modules["tvh_fixture_s117a"] = tvh
        root = WORK / (MUTANT or "live") / "fixture"
        if root.exists():
            shutil.rmtree(root)
        root.mkdir(parents=True)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            spec.loader.exec_module(tvh)
            F = tvh.build_fixture(root)
        ds = json.loads((F["fx"] / "dataset.json").read_text())
        mp = Path(F["models"]["lightgbm"]) / "best_model.meta.json"
        sc = json.loads(mp.read_text())
        dc = sc.setdefault("data_context", {})
        dc["training_window"] = {"start_draw": 1, "end_draw": len(ds) - 20, "draw_count": len(ds) - 20}
        dc["holdout_window"] = {"start_draw": len(ds) - 19, "end_draw": len(ds), "draw_count": 20}
        sv = F["fx"] / "survivors_with_scores.json"
        dc["survivor_source"] = {"file": sv.name, "file_path": str(sv.resolve()),
                                 "survivor_count": len(json.loads(sv.read_text()))}
        mp.write_text(json.dumps(sc, indent=2))
        _F["F"] = F
    return _F["F"]


def fresh(name):
    d = WORK / (MUTANT or "live") / name
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    return d


def sha(p):
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def s6_dir(name):
    """A run folder with the fixture inputs and a copy of the lightgbm model dir; the sidecar's
    checkpoint_path points at the copy."""
    F = fixture()
    d = fresh(name)
    for f in ("prediction_config.json", "optimal_window_config.json", "dataset.json",
              "survivors_with_scores.json"):
        shutil.copy(F["fx"] / f, d / f)
    m = d / "models"
    shutil.copytree(F["models"]["lightgbm"], m)
    sc = json.loads((m / "best_model.meta.json").read_text())
    sc["checkpoint_path"] = str(m / Path(sc["checkpoint_path"]).name)
    (m / "best_model.meta.json").write_text(json.dumps(sc, indent=2))
    return d, m


def set_identity(m, ck_sha, ck_file="best_model.txt"):
    sc = json.loads((m / "best_model.meta.json").read_text())
    sc["step5_identity"] = {"checkpoint_file": ck_file, "checkpoint_sha256": ck_sha}
    (m / "best_model.meta.json").write_text(json.dumps(sc, indent=2))


def s6_args(m, extra=()):
    return ["--config", "prediction_config.json", "--survivor-source", "scored",
            "--survivors-scored", "survivors_with_scores.json", "--lottery-history", "dataset.json",
            "--models-dir", m, "--log-level", "WARNING"] + list(extra)


def run_s6(d, m, extra=(), timeout=600, src=None, tag=""):
    return run_cli(PG, s6_args(m, extra), d, timeout=timeout, src=src, tag=tag)


def canon(d):
    return d / "predictions" / "next_draw_prediction.json"


def refusal_lines(p):
    return [ln for ln in p.stderr.splitlines() if ln.startswith("STEP 6 REFUSED:")]


def place_earlier(d, label):
    old = canon(d)
    old.parent.mkdir(parents=True)
    earlier = json.dumps({"earlier_run": label}).encode()
    old.write_bytes(earlier)
    return earlier


def check_retired(d, earlier, key):
    check(not canon(d).exists(), f"{key}: the earlier canonical file is still in place")
    moved = sorted((d / "predictions" / "history").glob("retired_after_refusal_*_next_draw_prediction.json"))
    check(len(moved) == 1 and moved[0].read_bytes() == earlier,
          f"{key}: retired files {[x.name for x in moved]}, bytes preserved={bool(moved and moved[0].read_bytes() == earlier)}")


def check_refused_common(p, key, want_in_refusal):
    check(p.returncode == 1 and refusal_lines(p), f"{key}: rc {p.returncode}: {p.stderr[-300:]}")
    check("Traceback" not in p.stderr, f"{key}: traceback instead of a named refusal")
    check(any(want_in_refusal in ln for ln in refusal_lines(p)),
          f"{key}: refusal text {refusal_lines(p) or p.stderr[-300:]}")


# ------------------------------------------------------------------------------------------------
# gates
# ------------------------------------------------------------------------------------------------
def test_H2_surrogate_checkpoint():
    """[s117a H2] a checkpoint_path whose name carries a raw non-UTF-8 byte (a lone surrogate after
    the sidecar's JSON parse): refused by name before the loader, in both modes, with the earlier
    pool retired byte for byte."""
    F = fixture()
    for identity in (True, False):
        key = f"H2_{'identity' if identity else 'noid'}"
        d, m = s6_dir(f"h2_{'identity' if identity else 'noid'}")
        ck = m / "best_model.txt"
        bad = os.fsencode(m) + b"/best_model_\xff.txt"   # a RAW byte 0xff, not the character U+00FF
        os.rename(ck, bad)
        if identity:
            set_identity(m, sha(bad), ck_file=os.fsdecode(b"best_model_\xff.txt"))
        sc = json.loads((m / "best_model.meta.json").read_text())
        sc["checkpoint_path"] = os.fsdecode(bad)
        (m / "best_model.meta.json").write_text(json.dumps(sc, indent=2))
        earlier = place_earlier(d, key)
        p = run_s6(d, m, tag=f"_{key}")
        check_refused_common(p, key, "is not UTF-8 encodable")
        check(any("checkpoint_path" in ln for ln in refusal_lines(p)),
              f"{key}: refusal does not name checkpoint_path: {refusal_lines(p)}")
        check_retired(d, earlier, key)
    return "surrogate checkpoint_path refused by name, earlier pool retired, both modes"


def test_NP_non_path_checkpoint():
    """[s117a non-path] a checkpoint_path that is not a path (an int): refused by name before any
    resolve, in both modes; nothing written."""
    for identity in (True, False):
        key = f"NP_{'identity' if identity else 'noid'}"
        d, m = s6_dir(f"np_{'identity' if identity else 'noid'}")
        if identity:
            set_identity(m, sha(m / "best_model.txt"))
        sc = json.loads((m / "best_model.meta.json").read_text())
        sc["checkpoint_path"] = 7
        (m / "best_model.meta.json").write_text(json.dumps(sc, indent=2))
        p = run_s6(d, m, tag=f"_{key}")
        check_refused_common(p, key, "is not a path (type int)")
        check(not canon(d).exists(), f"{key}: a prediction file was written")
    return "non-path checkpoint_path refused by name, nothing written, both modes"


def test_S5_fifo_config():
    """[s117a S5] a FIFO as --config or as the upstream config (and a directory as --config):
    refused before any open, under a time limit, with the earlier pool retired."""
    # (a) FIFO as --config
    d, m = s6_dir("s5_fifo_main")
    fifo = d / "fifo_config.json"
    os.mkfifo(fifo)
    earlier = place_earlier(d, "fifo_main")
    try:
        p = run_s6(d, m, extra=["--config", "fifo_config.json"], timeout=90, tag="_fifo_main")
    except subprocess.TimeoutExpired:
        check(False, "S5_fifo_main: Step 6 blocked on the FIFO --config (90 s)")
    check_refused_common(p, "S5_fifo_main", "config 'fifo_config.json' is a FIFO")
    check_retired(d, earlier, "S5_fifo_main")
    # (b) FIFO as the upstream config
    d, m = s6_dir("s5_fifo_up")
    up = d / "up_fifo.json"
    os.mkfifo(up)
    cfg = json.loads((d / "prediction_config.json").read_text())
    cfg["prediction"]["upstream_config_file"] = "up_fifo.json"
    (d / "prediction_config.json").write_text(json.dumps(cfg))
    earlier = place_earlier(d, "fifo_up")
    try:
        p = run_s6(d, m, timeout=90, tag="_fifo_up")
    except subprocess.TimeoutExpired:
        check(False, "S5_fifo_up: Step 6 blocked on the FIFO upstream config (90 s)")
    check_refused_common(p, "S5_fifo_up", "upstream config 'up_fifo.json' is a FIFO")
    check_retired(d, earlier, "S5_fifo_up")
    # (c) a directory as --config: same refusal family, never opened
    d, m = s6_dir("s5_dir")
    dcfg = d / "dir_config.json"
    dcfg.mkdir()
    p = run_s6(d, m, extra=["--config", "dir_config.json"], tag="_dir")
    check_refused_common(p, "S5_dir", "config 'dir_config.json' is a directory")
    check(not canon(d).exists(), "S5_dir: a prediction file was written")
    return "FIFO --config, FIFO upstream config and a directory refused before any open"


def _a6_run(name, mutate_main=None, mutate_up=None):
    d, m = s6_dir(f"a6_{name}")
    if mutate_main:
        mutate_main(d)
    if mutate_up:
        mutate_up(d)
    return d, m


def _a6_refused(d, m, key, want_in_refusal, earlier=None):
    if earlier is not None:
        earlier = place_earlier(d, key)
    p = run_s6(d, m, tag=f"_{key}")
    check_refused_common(p, key, want_in_refusal)
    check(not canon(d).exists(), f"{key}: a prediction file was written")
    if earlier is not None:
        check_retired(d, earlier, key)


def test_A6_bad_config_refused():
    """[s117a A6] any read or parse failure of a config that was named refuses (exit 1, one line,
    nothing written); only a genuinely absent config keeps today's defaults."""
    F = fixture()
    # refused: upstream exists but cannot be read or parsed
    d, m = _a6_run("up_unparseable",
                   mutate_up=lambda d: (d / "optimal_window_config.json").write_text("{bad"))
    _a6_refused(d, m, "A6_up_unparseable", "upstream config 'optimal_window_config.json' cannot be read or parsed")
    d, m = _a6_run("up_dir",
                   mutate_up=lambda d: ((d / "optimal_window_config.json").unlink(),
                                        (d / "optimal_window_config.json").mkdir()))
    _a6_refused(d, m, "A6_up_dir", "upstream config 'optimal_window_config.json' is a directory",
                earlier=True)
    d, m = _a6_run("up_bad_utf8",
                   mutate_up=lambda d: (d / "optimal_window_config.json").write_bytes(b'{"prng_type": "\xff"}'))
    _a6_refused(d, m, "A6_up_bad_utf8", "upstream config 'optimal_window_config.json' cannot be read or parsed")
    d, m = _a6_run("up_list", mutate_up=lambda d: (d / "optimal_window_config.json").write_text("[]"))
    _a6_refused(d, m, "A6_up_list", "upstream config 'optimal_window_config.json' cannot be read or parsed")
    # refused: the main config exists but cannot be read or parsed
    d, m = _a6_run("main_unparseable",
                   mutate_main=lambda d: (d / "prediction_config.json").write_text("{bad"))
    _a6_refused(d, m, "A6_main_unparseable", "config 'prediction_config.json' cannot be read or parsed")
    d, m = _a6_run("main_list", mutate_main=lambda d: (d / "prediction_config.json").write_text("[]"))
    _a6_refused(d, m, "A6_main_list", "config 'prediction_config.json' is not a JSON object")
    # controls: absence keeps today's behaviour
    d, m = _a6_run("main_missing", mutate_main=lambda d: (d / "prediction_config.json").unlink())
    p = run_s6(d, m, tag="_main_missing")
    check(p.returncode == 0, f"A6_main_missing: rc {p.returncode}: {p.stderr[-300:]}")
    obj = json.loads(canon(d).read_text())
    roles = [e.get("role") for e in obj.get("agent_metadata", {}).get("inputs", [])]
    check(len(obj.get("predictions", [])) == 10 and "step6_config" not in roles,
          f"A6_main_missing: default vote changed ({len(obj.get('predictions', []))} preds, roles {roles})")
    d, m = _a6_run("up_missing", mutate_up=lambda d: (d / "optimal_window_config.json").unlink())
    p = run_s6(d, m, tag="_up_missing")
    check(p.returncode == 0, f"A6_up_missing: rc {p.returncode}: {p.stderr[-300:]}")
    obj = json.loads(canon(d).read_text())
    roles = [e.get("role") for e in obj.get("agent_metadata", {}).get("inputs", [])]
    check(len(obj.get("predictions", [])) == 20 and "step6_config" in roles
          and "upstream_config" not in roles,
          f"A6_up_missing: run's own settings lost ({len(obj.get('predictions', []))} preds, roles {roles})")
    return "bad named configs refused (6 cases); absent main/upstream keep today's defaults"


def _al_one_line(p, key):
    """[s133a, Beta X-STEP6-OPEN-ITEMS R1 Q4] the owner ruling asks for ONE log line: exactly one
    absent-reason line on stdout, and none on stderr."""
    n_out = sum("counts as absent" in ln for ln in p.stdout.splitlines())
    n_err = sum("counts as absent" in ln for ln in p.stderr.splitlines())
    check(n_out == 1 and n_err == 0,
          f"{key}: {n_out} absent-reason lines on stdout, {n_err} on stderr (want exactly 1, 0)")


def test_AL_absent_config_log():
    """[s125b, owner ruling 2026-12-07] a --config named as a dangling symlink, --config "" and
    upstream_config_file "" stay "no config": defaults (main) / the run's own settings
    (upstream), exit 0, the same pool as main — and each prints the one absent-reason line
    naming the setting, the value given and the reason (dangling link / empty value). The
    standard warning stays beside it for the --config cases. A genuinely absent config (the
    setting not given, a plain missing path) prints nothing new."""
    # (a) --config named as a dangling symlink
    d, m = s6_dir("al_dangling_main")
    (d / "dangling_config.json").symlink_to("missing_target.json")
    p = run_s6(d, m, extra=["--config", "dangling_config.json"], tag="_al_dangling_main")
    check(p.returncode == 0, f"AL_dangling_main: rc {p.returncode}: {p.stderr[-300:]}")
    obj = json.loads(canon(d).read_text())
    roles = [e.get("role") for e in obj.get("agent_metadata", {}).get("inputs", [])]
    check(len(obj.get("predictions", [])) == 10 and "step6_config" not in roles,
          f"AL_dangling_main: defaults not used ({len(obj.get('predictions', []))} preds, "
          f"roles {roles})")
    check("Warning: --config 'dangling_config.json' counts as absent (dangling link); treated "
          "as not given" in p.stdout,
          f"AL_dangling_main: absent-reason line missing: {p.stdout[-400:]}")
    check("Warning: Could not load config:" in p.stdout,
          "AL_dangling_main: the standard warning is gone")
    _al_one_line(p, "AL_dangling_main")
    # (b) --config "" (empty value)
    d, m = s6_dir("al_empty_main")
    p = run_s6(d, m, extra=["--config", ""], tag="_al_empty_main")
    check(p.returncode == 0, f"AL_empty_main: rc {p.returncode}: {p.stderr[-300:]}")
    obj = json.loads(canon(d).read_text())
    roles = [e.get("role") for e in obj.get("agent_metadata", {}).get("inputs", [])]
    check(len(obj.get("predictions", [])) == 10 and "step6_config" not in roles,
          f"AL_empty_main: defaults not used ({len(obj.get('predictions', []))} preds, "
          f"roles {roles})")
    check("Warning: --config '' counts as absent (empty value); treated as not given" in p.stdout,
          f"AL_empty_main: absent-reason line missing: {p.stdout[-400:]}")
    check("Warning: Could not load config:" in p.stdout,
          "AL_empty_main: the standard warning is gone")
    _al_one_line(p, "AL_empty_main")
    # (c) upstream_config_file "" (empty value)
    d, m = s6_dir("al_empty_up")
    cfg = json.loads((d / "prediction_config.json").read_text())
    cfg["prediction"]["upstream_config_file"] = ""
    (d / "prediction_config.json").write_text(json.dumps(cfg))
    p = run_s6(d, m, tag="_al_empty_up")
    check(p.returncode == 0, f"AL_empty_up: rc {p.returncode}: {p.stderr[-300:]}")
    obj = json.loads(canon(d).read_text())
    roles = [e.get("role") for e in obj.get("agent_metadata", {}).get("inputs", [])]
    check(len(obj.get("predictions", [])) == 20 and "step6_config" in roles
          and "upstream_config" not in roles,
          f"AL_empty_up: run's own settings lost ({len(obj.get('predictions', []))} preds, "
          f"roles {roles})")
    check("Warning: upstream_config_file '' counts as absent (empty value); treated as not "
          "given" in p.stdout, f"AL_empty_up: absent-reason line missing: {p.stdout[-400:]}")
    check("Warning: Could not load config:" not in p.stdout,
          "AL_empty_up: the main config wrongly warned")
    _al_one_line(p, "AL_empty_up")
    # (d) upstream_config_file named as a dangling symlink
    d, m = s6_dir("al_dangling_up")
    (d / "dangling_up.json").symlink_to("missing_up.json")
    cfg = json.loads((d / "prediction_config.json").read_text())
    cfg["prediction"]["upstream_config_file"] = "dangling_up.json"
    (d / "prediction_config.json").write_text(json.dumps(cfg))
    p = run_s6(d, m, tag="_al_dangling_up")
    check(p.returncode == 0, f"AL_dangling_up: rc {p.returncode}: {p.stderr[-300:]}")
    obj = json.loads(canon(d).read_text())
    roles = [e.get("role") for e in obj.get("agent_metadata", {}).get("inputs", [])]
    check(len(obj.get("predictions", [])) == 20 and "step6_config" in roles
          and "upstream_config" not in roles,
          f"AL_dangling_up: run's own settings lost ({len(obj.get('predictions', []))} preds, "
          f"roles {roles})")
    check("Warning: upstream_config_file 'dangling_up.json' counts as absent (dangling link); "
          "treated as not given" in p.stdout,
          f"AL_dangling_up: absent-reason line missing: {p.stdout[-400:]}")
    _al_one_line(p, "AL_dangling_up")
    # (e) control: a genuinely absent --config prints nothing new (the standard warning alone)
    d, m = s6_dir("al_missing_main")
    (d / "prediction_config.json").unlink()
    p = run_s6(d, m, tag="_al_missing_main")
    check(p.returncode == 0 and "counts as absent" not in p.stdout,
          f"AL_missing_main: rc {p.returncode} or a new line printed: {p.stdout[-400:]}")
    # (f) control: a genuinely absent upstream prints nothing new
    d, m = s6_dir("al_missing_up")
    (d / "optimal_window_config.json").unlink()
    p = run_s6(d, m, tag="_al_missing_up")
    check(p.returncode == 0 and "counts as absent" not in p.stdout,
          f"AL_missing_up: rc {p.returncode} or a new line printed: {p.stdout[-400:]}")
    return ("dangling/empty --config and upstream_config_file run on defaults with one "
            "absent-reason line each; genuinely absent prints nothing new")


def test_CO_config_only_malformed():
    """[s133a, Beta X-STEP6-OPEN-ITEMS R1 Q1] the config-only 'scored' route (no --survivor-source;
    the config names survivor_source 'scored'; --survivors-scored and --lottery-history given)
    with a malformed main config: refused by name (exit 1, one STEP 6 REFUSED line, no
    traceback, nothing written) and the earlier canonical pool retired unchanged — the same as
    with --survivor-source scored on the command line. Before the fix the early peek read the
    parse error as None, argparse asked for --survivors-forward (exit 2) and the pool stayed.
    Also: the same malformed config with no route paths at all (exit 1, retired, not exit 2),
    and the valid config-only control (exit 0, a pool written)."""
    def co_args(m, extra=()):
        return ["--config", "prediction_config.json", "--survivors-scored",
                "survivors_with_scores.json", "--lottery-history", "dataset.json",
                "--models-dir", m, "--log-level", "WARNING"] + list(extra)
    def scored_cfg(d):
        cfg = json.loads((d / "prediction_config.json").read_text())
        cfg["prediction"]["survivor_source"] = "scored"
        return json.dumps(cfg, indent=2)
    # (a) malformed config (the valid scored config, truncated), config-only route, earlier pool
    d, m = s6_dir("co_truncated")
    text = scored_cfg(d)
    (d / "prediction_config.json").write_text(text[: len(text) // 2])
    earlier = place_earlier(d, "co_truncated")
    p = run_cli(PG, co_args(m), d, tag="_co_truncated")
    check(p.returncode != 2, f"CO_truncated: argparse exit 2 before the config refusal: "
                             f"{p.stderr[-300:]}")
    check_refused_common(p, "CO_truncated", "config 'prediction_config.json' cannot be read or parsed")
    check(len(refusal_lines(p)) == 1, f"CO_truncated: refusal lines {refusal_lines(p)}")
    check_retired(d, earlier, "CO_truncated")
    # (b) the same malformed config with no route paths at all: still the config refusal
    d, m = s6_dir("co_truncated_nopaths")
    text = scored_cfg(d)
    (d / "prediction_config.json").write_text(text[: len(text) // 2])
    earlier = place_earlier(d, "co_truncated_nopaths")
    p = run_cli(PG, ["--config", "prediction_config.json", "--models-dir", m,
                     "--log-level", "WARNING"], d, tag="_co_truncated_nopaths")
    check_refused_common(p, "CO_truncated_nopaths",
                         "config 'prediction_config.json' cannot be read or parsed")
    check_retired(d, earlier, "CO_truncated_nopaths")
    # (c) control: the valid config-only scored route runs (exit 0, a pool written)
    d, m = s6_dir("co_valid")
    (d / "prediction_config.json").write_text(scored_cfg(d))
    p = run_cli(PG, co_args(m), d, tag="_co_valid")
    check(p.returncode == 0 and canon(d).exists(),
          f"CO_valid: rc {p.returncode}, canonical written={canon(d).exists()}: {p.stderr[-300:]}")
    check(not refusal_lines(p), f"CO_valid: refused: {refusal_lines(p)}")
    return ("config-only scored route: malformed config refused by name with the earlier pool "
            "retired (also with no route paths); valid config-only route runs")


def test_R2_checkpoint_without_identity():
    """[s124b R2, attack s122c risk 2] a checkpoint the loader cannot open is refused by name at
    the boundary even when the sidecar records no step5_identity: a FIFO (90 s time limit),
    /dev/zero, an empty checkpoint_path and a directory each get one clear line, exit 1, no
    traceback, and the earlier pool retired — the same refusal as with a recorded identity.
    The FIFO case runs first, so a regression blocks under the time limit before any case that
    could read a device."""
    # (a) a FIFO at checkpoint_path, no identity
    d, m = s6_dir("r2_fifo")
    ck = m / "best_model.txt"
    ck.unlink()
    os.mkfifo(ck)
    earlier = place_earlier(d, "r2_fifo")
    try:
        p = run_s6(d, m, timeout=90, tag="_r2_fifo")
    except subprocess.TimeoutExpired:
        check(False, "R2_fifo: Step 6 blocked on the FIFO checkpoint (90 s)")
    check_refused_common(p, "R2_fifo", "is not a regular file")
    check_retired(d, earlier, "R2_fifo")
    # (b) /dev/zero at checkpoint_path, no identity
    d, m = s6_dir("r2_devzero")
    sc = json.loads((m / "best_model.meta.json").read_text())
    sc["checkpoint_path"] = "/dev/zero"
    (m / "best_model.meta.json").write_text(json.dumps(sc, indent=2))
    earlier = place_earlier(d, "r2_devzero")
    p = run_s6(d, m, tag="_r2_devzero")
    check_refused_common(p, "R2_devzero", "is not a regular file")
    check_retired(d, earlier, "R2_devzero")
    # (c) an empty checkpoint_path, no identity
    d, m = s6_dir("r2_empty")
    sc = json.loads((m / "best_model.meta.json").read_text())
    sc["checkpoint_path"] = ""
    (m / "best_model.meta.json").write_text(json.dumps(sc, indent=2))
    earlier = place_earlier(d, "r2_empty")
    p = run_s6(d, m, tag="_r2_empty")
    check_refused_common(p, "R2_empty", "is an empty path")
    check_retired(d, earlier, "R2_empty")
    # (d) a directory at checkpoint_path, no identity
    d, m = s6_dir("r2_dir")
    ck = m / "best_model.txt"
    ck.unlink()
    ck.mkdir()
    earlier = place_earlier(d, "r2_dir")
    p = run_s6(d, m, tag="_r2_dir")
    check_refused_common(p, "R2_dir", "is not a regular file")
    check_retired(d, earlier, "R2_dir")
    # (e) the same FIFO with a recorded identity: refused the same way
    d, m = s6_dir("r2_fifo_id")
    ck = m / "best_model.txt"
    ck.unlink()
    os.mkfifo(ck)
    set_identity(m, "0" * 64)
    earlier = place_earlier(d, "r2_fifo_id")
    try:
        p = run_s6(d, m, timeout=90, tag="_r2_fifo_id")
    except subprocess.TimeoutExpired:
        check(False, "R2_fifo_id: Step 6 blocked on the FIFO checkpoint (90 s)")
    check_refused_common(p, "R2_fifo_id", "is not a regular file")
    check_retired(d, earlier, "R2_fifo_id")
    return "no-identity FIFO//dev/zero/empty/dir checkpoints refused by name, earlier pool retired"


GATES = {"H2": test_H2_surrogate_checkpoint, "NP": test_NP_non_path_checkpoint,
         "S5": test_S5_fifo_config, "A6": test_A6_bad_config_refused,
         "AL": test_AL_absent_config_log, "CO": test_CO_config_only_malformed,
         "R2": test_R2_checkpoint_without_identity}


def run_gates(only):
    res = {}
    for g in only:
        try:
            res[g] = ("PASS", GATES[g]())
        except GateFail as e:
            res[g] = ("FAIL", str(e))
        except Exception as e:
            res[g] = ("ERROR", f"{type(e).__name__}: {e}")
    return res


def _run_mutant(name):
    gate = MUTANTS[name][3]
    p = subprocess.run([PY, __file__, "--only", gate, "--json"], capture_output=True, text=True,
                       env=dict(os.environ, S117A_MUTANT=name), timeout=3600)
    line = next((l for l in p.stdout.splitlines() if l.startswith("GATES ")), None)
    return json.loads(line[6:]).get(gate) if line else ("ERROR", p.stderr[-300:])


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=",".join(GATES))
    ap.add_argument("--no-mutants", action="store_true")
    ap.add_argument("--jobs", type=int, default=4, help="mutants run side by side")
    ap.add_argument("--json", action="store_true", help="(child) print gate results as JSON")
    a = ap.parse_args()
    only = [g for g in a.only.split(",") if g]
    res = run_gates(only)
    if a.json:
        print("GATES " + json.dumps(res))
        return 0
    bad = 0
    for g, (st, det) in res.items():
        print(f"{st:5} {g}  {det}", flush=True)
        bad += st != "PASS"
    if bad or a.no_mutants:
        print(f"gates: {len(res) - bad}/{len(res)} PASS")
        return 1 if bad else 0
    from concurrent.futures import ThreadPoolExecutor
    names = [n for n, m in MUTANTS.items() if m[3] in only]
    with ThreadPoolExecutor(max_workers=max(1, a.jobs)) as ex:
        results = dict(zip(names, ex.map(_run_mutant, names)))
    mut_bad = 0
    for name in names:
        r = results[name]
        red = r[0] == "FAIL"
        mut_bad += not red
        print(f"{'RED  ' if red else 'GREEN'} {name} -> {MUTANTS[name][3]} ({MUTANTS[name][4]}): {str(r[1])[:220]}")
    print(f"gates: {len(res)}/{len(res)} PASS; mutants red: {len(names) - mut_bad}/{len(names)}")
    return 1 if mut_bad else 0


if __name__ == "__main__":
    sys.exit(main())
