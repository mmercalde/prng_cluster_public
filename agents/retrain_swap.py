"""Paired held-back pool comparison and staged bundle checks."""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
import json
import math
import re
from pathlib import Path
import stat
import subprocess
import sys

from pool_contract import (
    DRAW_SPACE,
    canonical_json,
    grade_draw,
    sha256_bytes,
    sha256_file,
    time_order_key,
    valid_target,
    validate_pool_values,
)


class SwapRefusal(ValueError):
    def __init__(self, code, reason):
        self.code = code
        super().__init__(f"{code}: {reason}")


def _digest(value):
    return sha256_bytes(canonical_json(value).encode("ascii"))


# Paths and ids that belong to one run. They name files whose bytes are recorded elsewhere.
RUN_ONLY = {"survivors", "lottery_data", "lottery_file", "train_history", "holdout_history", "config",
            "jobs_file", "output_file", "output_dir", "step2_config", "step3_binding",
            "binding_run_id", "binding_run_started_at", "binding_model_id", "parent_run_id",
            "diagnostics_run_id", "diagnostics_run_started_at", "study_name", "storage", "device",
            "training_curves"}  # what Chapter 14 writes down; the model is the same (row B128 c)
PROGRAMS = ("run_step3_full_scoring.sh", "generate_step3_scoring_jobs.py", "scripts_coordinator.py",
            "full_scoring_worker.py", "utils/step3_results.py", "holdout_quality.py",
            "survivor_scorer.py", "prng_registry.py", "models/global_state_tracker.py",
            "utils/step2_config.py", "utils/survivor_loader.py",
            "meta_prediction_optimizer_anti_overfit.py", "train_single_trial.py",
            "subprocess_trial_coordinator.py",
            "models/feature_manifest.py", "models/feature_manifest.json",
            "utils/nn_feature_scaler.py", "utils/nn_nan_fill.py", "models/wrappers/*.py")


def recipe_of(root, step2, applied):
    """One fingerprint of how a model is made: survivors file, Step 2 pin, the settings of Steps 3
    and 5 and their program files. `applied` holds the Step 5 settings that were really used; a
    setting it does not name counts at its manifest default. None: the recipe cannot be told."""
    from agents.watcher_loop import aligned_workspace

    root = Path(root)
    try:
        pin = step2["pin_digest"]
        survivors = step2["survivors_npz_sha256"]
        if not all(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value)
                   for value in (pin, survivors)):
            return None
        settings = {}
        for name, used in (("full_scoring", {}), ("reinforcement", applied)):
            path = root / "agent_manifests" / f"{name}.json"
            defaults = json.loads(path.read_bytes())["default_params"]
            settings[name] = {key: used.get(key, value) for key, value in defaults.items()
                              if key not in RUN_ONLY}
            # Step 5 refuses rows of the other kind, so its switch is Step 3's switch too.
            settings[name]["step2_apply"] = applied.get("step2_apply") or "off"
        # A Step 5 setting the manifest does not know: a run that uses one is another recipe.
        settings["other"] = {key: repr(value) for key, value in applied.items()
                             if key not in settings["reinforcement"] and key not in RUN_ONLY}
        programs = {}
        programs_used = PROGRAMS
        if aligned_workspace(root) is not None:     # practice only; off adds nothing to a recipe
            settings["sequence_alignment"] = "practice"
            programs_used = PROGRAMS + ("utils/sequence_alignment.py",)
        for pattern in programs_used:
            found = sorted(root.glob(pattern))
            if not found:
                return None
            programs.update({str(path.relative_to(root)): sha256_file(path) for path in found})
        return _digest({"pin": pin, "survivors": survivors, "settings": settings, "programs": programs})
    except (OSError, KeyError, TypeError, AttributeError, ValueError, RecursionError):
        return None


def recipe_of_run(root, args, step2=None, cli_default=lambda key: None):
    """Step 5's own call, before any fitting. A setting left at its command line default counts as
    not given, unless the manifest names it. A run with step2_apply off reads no pin, so the pin
    and the survivors file beside it are read here; if they do not fit together, None."""
    try:
        if step2 is None:
            from utils.step2_config import load_pinned

            scoring = json.loads((Path(root) / "agent_manifests" / "full_scoring.json").read_bytes())
            step2 = load_pinned(args.step2_config, compare_current_space=False,
                                expect_npz=scoring["default_params"]["survivors"]).step5_record()
        manifest = json.loads((Path(root) / "agent_manifests" / "reinforcement.json").read_bytes())
        return recipe_of(root, step2, {key: value for key, value in vars(args).items()
                                       if key in manifest["default_params"] or value != cli_default(key)})
    except Exception as exc:  # A missing recipe never stops a training; the check then says so.
        print(f"[item 26] the recipe of this model is not kept: {type(exc).__name__}: {exc}")
        return None


def _relative(name):
    path = Path(name)
    if path.is_absolute() or not path.parts or ".." in path.parts:
        raise ValueError(f"unsafe relative path: {name}")
    return path


def _local_file(root, name):
    path = root / _relative(name)
    if path.resolve(strict=True) != path:
        raise ValueError(f"redirected artifact: {name}")
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or not info.st_size:
        raise ValueError(f"artifact must be a nonempty private regular file: {name}")
    return path


def verify_bundle(directory, names, expected, probe):
    """Check a staged bundle and run a synchronous reader probe on the checked paths.

    The Step 5 sidecar must name the selected model and bind its hash.
    The caller supplies all required artifacts and the reader probe.
    """
    try:
        required = {"model", "scored", "sidecar"}
        if not isinstance(names, Mapping) or not isinstance(expected, Mapping):
            raise ValueError("bundle paths and digests must be mappings")
        if set(expected) != set(names) or not required <= names.keys():
            raise ValueError("incomplete bundle manifest")
        if len({_relative(name) for name in names.values()}) != len(names):
            raise ValueError("repeated bundle paths")
        root = Path(directory).resolve(strict=True)
        paths = {role: _local_file(root, name) for role, name in names.items()}
        parsed = {}
        for role, path in paths.items():
            if role in {"sidecar", "scored"}:
                raw = path.read_bytes()
                actual = sha256_bytes(raw)
                parsed[role] = json.loads(raw)
            else:
                actual = sha256_file(path)
            if actual != expected[role]:
                raise ValueError(f"bundle digest mismatch: {role}")
        sidecar, scored = parsed["sidecar"], parsed["scored"]
        if not isinstance(sidecar, dict):
            raise ValueError("sidecar must be an object")
        signal_quality = sidecar.get("signal_quality", {})
        if not isinstance(signal_quality, dict) or not signal_quality.get("prediction_allowed", True):
            raise ValueError("sidecar forbids prediction or has invalid signal quality")
        selected = sidecar["checkpoint_path"]
        if (Path(selected) not in (_relative(names["model"]), paths["model"])
                or sidecar["step5_identity"]["checkpoint_sha256"] != expected["model"]):
            raise ValueError("sidecar selected a different model")
        training = sidecar["data_context"]["training_input"]
        if isinstance(scored, dict):
            scored = scored.get("survivors")
        if (not isinstance(scored, list) or not scored or training["file_sha256"] != expected["scored"]
                or type(training["rows"]) is not int or training["rows"] != len(scored)):
            raise ValueError("sidecar does not bind the scored rows")
        try:
            loaded = probe(dict(paths))
        except Exception as exc:
            raise ValueError(f"reader probe raised {type(exc).__name__}: {exc}") from exc
        if loaded is not True:
            raise ValueError("reader probe failed")
        for role, name in names.items():
            if sha256_file(_local_file(root, name)) != expected[role]:
                raise ValueError(f"artifact changed during probe: {role}")
        return _digest({role: {"path": str(names[role]), "sha256": expected[role]}
                        for role in names})
    except Exception as exc:
        raise SwapRefusal("BUNDLE_INVALID", f"{type(exc).__name__}: {exc}") from exc


def _read_with_step6(sidecar, scored, model, expected):
    import logging

    from prediction_generator import (
        PredictionConfig, PredictionGenerator, _b5_checkpoint_refusal,
        _load_scored_rows, _loaded_checkpoint_sha256, _w2_training_input_binding,
    )

    config = PredictionConfig(models_dir=str(Path(sidecar).parent), require_feature_schema=True)
    generator = PredictionGenerator(config, logging.getLogger(__name__))
    checkpoint, digest = _loaded_checkpoint_sha256(generator, config.models_dir)
    reason = _b5_checkpoint_refusal(generator, checkpoint, digest)
    if reason:
        raise ValueError(reason)
    if checkpoint is None or Path(checkpoint).resolve() != Path(model) or digest != expected:
        raise ValueError("Step 6 did not load the pinned model")
    rows = _load_scored_rows(scored)
    _w2_training_input_binding(len(rows), generator.model_meta["data_context"], scored)


def verify_step6_bundle(directory, names, expected, *, timeout):
    """Exercise Step 6's checkpoint and scored-input readers on a trusted staged bundle."""
    code = ("import sys; sys.path.insert(0, sys.argv[1]); "
            "from agents.retrain_swap import _read_with_step6; _read_with_step6(*sys.argv[2:])")
    repository = Path(__file__).resolve().parents[1]

    def probe(paths):
        if (type(timeout) not in (int, float) or timeout <= 0
                or (type(timeout) is float and not math.isfinite(timeout))):
            raise ValueError("a positive finite reader timeout is required")
        if paths["sidecar"].name != "best_model.meta.json":
            raise ValueError("Step 6 requires best_model.meta.json")
        argv = [sys.executable, "-B", "-c", code, repository, paths["sidecar"],
                paths["scored"], paths["model"], expected["model"]]
        try:
            subprocess.run(argv, cwd=Path(directory).resolve(), check=True,
                           capture_output=True, text=True, timeout=timeout)
        except subprocess.CalledProcessError as exc:
            detail = exc.stderr.strip().splitlines()
            raise ValueError(detail[-1] if detail else str(exc)) from exc
        return True

    return verify_bundle(directory, names, expected, probe)


@dataclass(frozen=True)
class ReplayFrame:
    training: tuple
    targets: tuple
    full: tuple
    incumbent: bool = True          # False: a first deployment, there is no live model to compare with

    @property
    def target_sha256(self):
        return _digest(self.targets)


def _draw_key(value):
    if isinstance(value, str):
        parts = re.split(r"[:_\s]+", value.strip(), maxsplit=2)
    elif isinstance(value, (tuple, list)):
        parts = value
    elif isinstance(value, Mapping):
        parts = (value.get("date"), value.get("session"))
    else:
        parts = ()
    if len(parts) < 2 or not isinstance(parts[1], str):
        raise ValueError(f"invalid draw key {value!r}")
    try:
        day = datetime.strptime(str(parts[0]).strip(), "%Y-%m-%d").date().isoformat()
    except ValueError as exc:
        raise ValueError(f"invalid draw key {value!r}") from exc
    session = parts[1].strip().lower()
    if not valid_target(day, session):
        raise ValueError(f"invalid draw key {value!r}")
    return day, session


def freeze_frame(ordered_keys, *, cutoff, targets, reserved, trained_keys, incumbent_trained_keys):
    """Freeze the release and confirm both fits used only pre-holdback draws. No live model:
    incumbent_trained_keys is None."""
    try:
        keys, targets = tuple(map(_draw_key, ordered_keys)), tuple(map(_draw_key, targets))
        reserved = set(map(_draw_key, reserved))
        chronology = tuple(map(time_order_key, keys))
        if any(left >= right for left, right in zip(chronology, chronology[1:])):
            raise ValueError("release keys must be strictly increasing")
        end_of_trial = len(keys) if cutoff is None else keys.index(_draw_key(cutoff))
        start = keys.index(targets[0])
        end = start + len(targets)
        if (not start or end > end_of_trial or keys[start:end] != targets
                or reserved.intersection(targets) or set(keys[end:end_of_trial]) - reserved):
            raise ValueError("targets must be a contiguous unreserved block just before cutoff")
        eligible = set(keys[:start])
        held_back = set(targets)
        release = set(keys)
        for role, history in (("challenger", trained_keys), ("incumbent", incumbent_trained_keys)):
            if role == "incumbent" and history is None:
                continue
            training = tuple(history)
            if not training:
                raise ValueError(f"{role} training draws are missing")
            for raw in training:
                try:
                    key = _draw_key(raw)
                except ValueError as exc:
                    raise ValueError(f"{role}: {exc}") from exc
                if key in held_back:
                    raise ValueError(f"{role} used held-back draw {raw!r} ({key!r})")
                if key not in release:
                    raise ValueError(f"{role} used unknown draw {raw!r}")
                if key not in eligible:
                    raise ValueError(f"{role} used later draw {raw!r}")
    except (IndexError, TypeError, ValueError, MemoryError) as exc:
        raise SwapRefusal("FRAME_INVALID", str(exc)) from exc
    return ReplayFrame(training=keys[:start], targets=targets, full=keys,
                       incumbent=incumbent_trained_keys is not None)


def missing_thresholds(loss_margin, broken_floor):
    return [name for name, value in (("loss margin", loss_margin),
                                     ("broken hit floor", broken_floor)) if value is None]


def settings_error(settings):
    """What compare_pools would refuse in the policy's limits, in plain words, or None."""
    draws = settings.get("holdback_draws")
    if type(draws) is not int or draws <= 0:
        return f"holdback_draws is {draws!r}; it must be a whole number above 0"
    for name, low, high in (("k_record", 1, DRAW_SPACE), ("k_worse", 1, DRAW_SPACE), ("k_broken", 1, DRAW_SPACE),
                            ("broken_floor", 0, draws), ("loss_margin", 0, draws)):
        value = settings.get(name)
        if type(value) is not int or not low <= value <= high:
            return f"{name} is {value!r}; it must be a whole number from {low} to {high}"
    if type(settings.get("refit_on_all_draws", False)) is not bool:
        return f"refit_on_all_draws is {settings['refit_on_all_draws']!r}; it must be true or false"
    if not settings["k_record"] < settings["k_worse"] < settings["k_broken"]:
        return (f"the pool sizes must rise from k_record over k_worse to k_broken, they are "
                f"{settings['k_record']}, {settings['k_worse']} and {settings['k_broken']}")
    return None


def ordering_from_value_scores(scores, survivor_count, pool_size):
    """Read the vote harness's first-position scores, excluding unvoted values."""
    if (type(survivor_count) is not int or survivor_count <= 0
            or type(pool_size) is not int or not 0 < pool_size <= DRAW_SPACE
            or not isinstance(scores, list) or len(scores) != DRAW_SPACE):
        raise SwapRefusal("RETRAIN_SWAP_UNDECIDED", "Invalid full-vote ordering")
    absent = -(survivor_count + 1)
    if any(type(score) is not int or not absent <= score < 0 for score in scores):
        raise SwapRefusal("RETRAIN_SWAP_UNDECIDED", "Invalid full-vote score")
    voted = [value for value, score in enumerate(scores) if score != absent]
    if len(voted) < pool_size:
        raise SwapRefusal("RETRAIN_SWAP_UNDECIDED", f"Only {len(voted)} numbers received a vote")
    if len({scores[value] for value in voted}) != len(voted):
        raise SwapRefusal("RETRAIN_SWAP_UNDECIDED", "Repeated full-vote positions")
    return sorted(voted, key=scores.__getitem__, reverse=True)[:pool_size]


def compare_pools(frame, paired, *, ks, holdback_draws, loss_margin=None, broken_floor=None):
    """Score paired pools and require both owner thresholds for a verdict. In a frame without a live
    model every incumbent ordering is None and the broken floor alone decides."""
    def undecided(reason):
        return {"status": "not decided", "reason": reason, "totals": {}, "observations": []}

    try:
        if not isinstance(frame, ReplayFrame):
            return undecided("a frozen replay frame is required")
        targets, paired, ks = frame.targets, tuple(paired), tuple(ks)
        if any(_draw_key(key) != key for key in targets):
            return undecided("expected canonical held-back targets")
        if not targets or len(set(targets)) != len(targets):
            return undecided("expected distinct held-back targets")
    except (TypeError, ValueError, MemoryError) as exc:
        return undecided(str(exc))
    if type(holdback_draws) is not int or holdback_draws <= 0:
        return undecided("a positive holdback_draws setting is required")
    if len(targets) != holdback_draws:
        return undecided(f"expected {holdback_draws} held-back draws, got {len(targets)}")
    if (len(ks) != 3 or any(type(k) is not int or not 0 < k <= DRAW_SPACE for k in ks)
            or not ks[0] < ks[1] < ks[2]):
        return undecided("three increasing pool sizes are required")
    for name, threshold in (("loss margin", loss_margin), ("broken floor", broken_floor)):
        if threshold is not None and (type(threshold) is not int or not 0 <= threshold <= holdback_draws):
            return undecided(f"invalid {name}")
    if len(paired) != len(targets):
        return undecided("every target requires one paired observation")
    totals = {k: {"incumbent_hits": 0, "challenger_hits": 0,
                  "denominator": len(targets), "reference": k / DRAW_SPACE} for k in ks}
    observations = []
    for target, observation in zip(targets, paired):
        try:
            key, outcome, incumbent, challenger = observation
            if key != target:
                raise ValueError("observation does not match the frozen target order")
            validate_pool_values([outcome])
            if (incumbent is None) == frame.incumbent:
                raise ValueError("the live model's ordering does not fit the frame")
            for ordering in (incumbent, challenger) if frame.incumbent else (challenger,):
                _, length, duplicates = validate_pool_values(ordering)
                if length < ks[-1] or duplicates:
                    raise ValueError("each arm needs a complete distinct ordering")
        except (TypeError, ValueError, MemoryError) as exc:
            return undecided(f"{target}: {exc}")

        comparison = {}
        for k in ks:
            left, right = (incumbent or [])[:k], challenger[:k]
            left_hit, right_hit = grade_draw(left, outcome) if left else 0, grade_draw(right, outcome)
            totals[k]["incumbent_hits"] += left_hit
            totals[k]["challenger_hits"] += right_hit
            comparison[k] = {"incumbent": left, "challenger": right,
                             "incumbent_hit": left_hit, "challenger_hit": right_hit,
                             "incumbent_denominator": 1, "challenger_denominator": 1,
                             "difference": right_hit - left_hit}
        observations.append({"target": target, "outcome": outcome, "pools": comparison})

    for row in totals.values():
        row["difference"] = row["challenger_hits"] - row["incumbent_hits"] if frame.incumbent else None
        if not frame.incumbent:
            row["incumbent_hits"] = None
    _, k_worse, k_broken = ks
    reason = None
    missing = missing_thresholds(loss_margin, broken_floor)
    if missing:
        status = "not decided"
        reason = "missing " + " and ".join(missing)
    elif totals[k_broken]["challenger_hits"] < broken_floor:
        status = "broken"
    elif frame.incumbent and totals[k_worse]["difference"] < -loss_margin:
        status = "worse"
    else:
        status = "pass"
    result = {"status": status, "totals": totals, "observations": observations}
    if reason is not None:
        result["reason"] = reason
    return result
