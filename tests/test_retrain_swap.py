"""Synthetic fixtures for the unwired per-retrain comparison and file check."""

from datetime import date, timedelta
import json
from pathlib import Path

import pytest

from agents import retrain_swap as rs
from pool_contract import sha256_file


KEYS = tuple(((date(2000, 1, 1) + timedelta(days=i)).isoformat(), "midday") for i in range(310))
TARGETS = KEYS[-300:]
KS = (20, 100, 300)
POOL = list(range(300))
MISS_20 = [*range(1, 21), 0, *range(21, 300)]
MISS_100 = [*range(99), 100, 99, *range(101, 300)]
MISS_300 = [*range(299), 300]
REORDER = [1, 0, *range(2, 300)]


@pytest.mark.parametrize(
    "case, pool, outcome, count, floor, expected, differences",
    [
        ("equal", POOL, 0, 300, 300, "pass", (0, 0, 0)),
        ("equal without a floor", POOL, 0, 300, None, "not decided", (0, 0, 0)),
        ("one fewer at 100", MISS_100, 99, 300, 300, "worse", (0, -1, 0)),
        ("one fewer at 100, floor unset", MISS_100, 99, 300, None, "not decided", (0, -1, 0)),
        ("one fewer at 300 above or at floor", MISS_300, 299, 300, 299, "pass", (0, 0, -1)),
        ("floor crossed", MISS_300, 299, 300, 300, "broken", (0, 0, -1)),
        ("one fewer at 300, floor unset", MISS_300, 299, 300, None,
         "not decided", (0, 0, -1)),
        ("one fewer at 20 only", MISS_20, 0, 300, 300, "pass", (-1, 0, 0)),
        ("short block", POOL, 0, 299, 299, "not decided", None),
        ("missing pool", None, 0, 300, 300, "not decided", None),
        ("empty pool", [], 0, 300, 300, "not decided", None),
        ("empty hits with no floor", POOL, 999, 300, None, "not decided", (0, 0, 0)),
        ("empty hits below floor", POOL, 999, 300, 1, "broken", (0, 0, 0)),
        ("different order with same top-k membership", REORDER, 0, 300, 300, "pass", (0, 0, 0)),
    ],
)
def test_owner_cases(case, pool, outcome, count, floor, expected, differences):
    targets = TARGETS[:count]
    paired = [(key, outcome, POOL, POOL) for key in targets]
    paired[-1] = (targets[-1], outcome, POOL, pool)
    result = rs.compare_pools(_frame(targets), paired, ks=KS, holdback_draws=300, loss_margin=0, broken_floor=floor)
    assert result["status"] == expected, (case, result.get("reason"))
    if differences is not None:
        assert tuple(result["totals"][k]["difference"] for k in KS) == differences
    if expected == "not decided":
        assert result["reason"]


def _frame(targets):
    cutoff = KEYS[KEYS.index(targets[-1]) + 1] if targets[-1] != KEYS[-1] else None
    return rs.freeze_frame(KEYS, cutoff=cutoff, targets=targets, reserved=(),
                           trained_keys=KEYS[:10], incumbent_trained_keys=KEYS[:10])


def test_pool_rows_must_match_frame():
    rows = [(key, 0, POOL, POOL) for key in TARGETS]
    for paired in (rows[:-1], rows[::-1], rows[:-1] + [(TARGETS[-1], 0, POOL, [0] * 300)]):
        result = rs.compare_pools(_frame(TARGETS), paired, ks=KS, holdback_draws=300, loss_margin=0, broken_floor=300)
        assert result["status"] == "not decided"
        assert result["reason"]


def test_explicit_margin_and_floor_boundaries():
    paired = [(key, 99, POOL, POOL) for key in TARGETS[:-1]]
    paired.append((TARGETS[-1], 99, POOL, MISS_100))
    for margin, expected in ((0, "worse"), (1, "pass")):
        result = rs.compare_pools(_frame(TARGETS), paired, ks=KS, holdback_draws=300,
                                  loss_margin=margin, broken_floor=300)
        assert result["status"] == expected


def test_shifted_holdback_and_corrected_history():
    # A correction changes the payload, not the identity of its draw.
    original = {key: 12 for key in KEYS[:9]}
    corrected = {**original, KEYS[8]: 42}
    shifted = KEYS[9:-1]
    frame = rs.freeze_frame(KEYS, cutoff=KEYS[-1], targets=shifted, reserved=(),
                            trained_keys=original, incumbent_trained_keys=original)
    updated = rs.freeze_frame(KEYS, cutoff=KEYS[-1], targets=shifted, reserved=(),
                              trained_keys=corrected, incumbent_trained_keys=original)
    assert frame == updated
    assert frame.training == KEYS[:9]
    assert frame.targets == shifted
    assert frame.full == KEYS


@pytest.mark.parametrize("corrected_value", [12, 42])
def test_overlapping_history_names_the_draw(corrected_value):
    history = {key: 12 for key in KEYS[:10]}
    history[TARGETS[0]] = corrected_value
    with pytest.raises(rs.SwapRefusal, match=rf"FRAME_INVALID:.*{TARGETS[0][0]}"):
        rs.freeze_frame(KEYS, cutoff=None, targets=TARGETS, reserved=(), trained_keys=history, incumbent_trained_keys=KEYS[:10])


def test_end_of_release_includes_newest_draw():
    frame = _frame(TARGETS)
    assert frame.training == KEYS[:10]
    assert frame.targets[-1] == frame.full[-1] == KEYS[-1]


@pytest.mark.parametrize("reserved_gap", [False, True])
def test_only_reserved_gap_is_allowed(reserved_gap):
    args = dict(cutoff=None, targets=KEYS[5:-1], reserved={KEYS[-1]} if reserved_gap else (),
                trained_keys=KEYS[:5], incumbent_trained_keys=KEYS[:5])
    if reserved_gap:
        assert rs.freeze_frame(KEYS, **args).targets == KEYS[5:-1]
    else:
        with pytest.raises(rs.SwapRefusal, match="contiguous unreserved block"):
            rs.freeze_frame(KEYS, **args)


def test_real_key_chronology():
    keys = (("2026-01-01", "midday"), ("2026-01-01", "evening"), ("2026-01-02", "midday"))
    assert rs.freeze_frame(keys, cutoff=None, targets=keys[1:], reserved=(),
                           trained_keys=keys[:1], incumbent_trained_keys=keys[:1]).full == keys
    with pytest.raises(rs.SwapRefusal, match="strictly increasing"):
        rs.freeze_frame(keys[::-1], cutoff=None, targets=keys[1:], reserved=(), trained_keys=keys[:1], incumbent_trained_keys=keys[:1])


@pytest.mark.parametrize("hits,status", [(75, "pass"), (74, "broken")])
def test_without_a_live_model_only_the_floor_decides(hits, status):
    frame = rs.freeze_frame(KEYS, cutoff=None, targets=TARGETS, reserved=(), trained_keys=KEYS[:10],
                            incumbent_trained_keys=None)
    rows = [(key, 0 if i < hits else 999, None, POOL) for i, key in enumerate(TARGETS)]
    settings = dict(ks=KS, holdback_draws=300, loss_margin=0, broken_floor=75)
    result = rs.compare_pools(frame, rows, **settings)
    assert result["status"] == status
    assert result["totals"][100] == {"incumbent_hits": None, "challenger_hits": hits, "denominator": 300,
                                     "reference": 0.1, "difference": None}
    # A missing vote of a live model is not a first deployment, and the other way round.
    assert rs.compare_pools(_frame(TARGETS), rows, **settings)["status"] == "not decided"
    rows = [(key, outcome, POOL, new) for key, outcome, _, new in rows]
    assert rs.compare_pools(frame, rows, **settings)["status"] == "not decided"


def _bundle(root):
    names = {"model": "model.pth", "scored": "scored.json",
             "sidecar": "best_model.meta.json", "preprocess": "preprocess.json"}
    (root / names["model"]).write_bytes(b"synthetic model")
    (root / names["scored"]).write_text('[{"seed":1,"features":{"synthetic":0.0}}]')
    (root / names["preprocess"]).write_text("{}")
    sidecar = {"checkpoint_path": names["model"],
               "step5_identity": {"checkpoint_sha256": sha256_file(root / names["model"])},
               "data_context": {"training_input": {
                   "file_sha256": sha256_file(root / names["scored"]), "rows": 1}}}
    (root / names["sidecar"]).write_text(json.dumps(sidecar))
    return names, sidecar


def _hashes(root, names):
    return {role: sha256_file(root / name) for role, name in names.items()}


def test_bundle_good(tmp_path):
    names, _ = _bundle(tmp_path)
    assert len(rs.verify_bundle(tmp_path, names, _hashes(tmp_path, names), lambda paths: True)) == 64


@pytest.mark.parametrize("failure, reason", [
    ("disabled", "sidecar forbids prediction"),
    ("no scored", "incomplete bundle manifest"),
    ("redirect", "redirected artifact"),
    ("digest", "bundle digest mismatch"),
    ("mutated", "artifact changed during probe"),
    ("error", "LibraryError"),
    ("truthy", "reader probe failed"),
])
def test_bundle_faults(tmp_path, failure, reason):
    class LibraryError(Exception):
        pass

    names, sidecar = _bundle(tmp_path)
    if failure == "disabled":
        sidecar["signal_quality"] = {"prediction_allowed": False}
        (tmp_path / names["sidecar"]).write_text(json.dumps(sidecar))
    if failure == "no scored":
        del names["scored"]
    hashes = _hashes(tmp_path, names)
    if failure == "redirect":
        path = tmp_path / names["model"]
        path.rename(tmp_path / "another-model")
        path.symlink_to(tmp_path / "another-model")
    if failure == "digest":
        hashes["model"] = "0" * 64

    def probe(paths):
        if failure == "error":
            raise LibraryError("bad model file")
        if failure == "mutated":
            paths["preprocess"].write_text("changed")
            return True
        if failure == "truthy":
            return 1
        pytest.fail("invalid manifest reached the reader")

    with pytest.raises(rs.SwapRefusal, match=rf"BUNDLE_INVALID:.*{reason}"):
        rs.verify_bundle(tmp_path, names, hashes, probe)


@pytest.mark.parametrize("damage", [None, "model", "scored", "scaler"])
def test_step6_loads_cpu_fixture(tmp_path, damage):
    import torch
    from models.wrappers.neural_net_wrapper import SurvivorQualityNet
    from utils.training_input import SCHEMA

    names, sidecar = _bundle(tmp_path)
    net = SurvivorQualityNet(input_size=1, hidden_layers=[4], dropout=0.0)
    checkpoint = {
        "state_dict": net.state_dict(), "feature_count": 1, "hidden_layers": [4],
        "dropout": 0.0, "normalize_features": True, "scaler_mean": [0.0],
        "scaler_scale": [0.0 if damage == "scaler" else 1.0], "y_mean": 0.0, "y_std": 1.0,
    }
    model_path = tmp_path / names["model"]
    torch.save(checkpoint, model_path)
    if damage == "model":
        model_path.write_bytes(b"invalid checkpoint")
    scored_path = tmp_path / names["scored"]
    if damage == "scored":
        scored_path.write_text("[{}]")
    sidecar.update(model_type="neural_net", feature_schema={"per_seed_feature_names": ["synthetic"]})
    sidecar["step5_identity"]["checkpoint_sha256"] = sha256_file(model_path)
    sidecar["data_context"]["training_input"].update(schema=SCHEMA, file_sha256=sha256_file(scored_path))
    (tmp_path / names["sidecar"]).write_text(json.dumps(sidecar))
    hashes = _hashes(tmp_path, names)
    if damage:
        with pytest.raises(rs.SwapRefusal, match="BUNDLE_INVALID"):
            rs.verify_step6_bundle(tmp_path, names, hashes, timeout=30)
    else:
        assert len(rs.verify_step6_bundle(tmp_path, names, hashes, timeout=30)) == 64


@pytest.mark.parametrize("role", ["challenger", "incumbent"])
@pytest.mark.parametrize("leak", [
    ("2026-1-1", "Midday"),
    "2026-01-01 midday",
    ("2026-01-01", "midday", 42),
    ("2026-01-02", "midday"),
    ("2026-01-03", "midday"),
])
def test_both_training_histories_reject_ineligible_keys(role, leak):
    keys = (("2025-12-31", "evening"), ("2026-01-01", "midday"),
            ("2026-01-01", "evening"), ("2026-01-02", "midday"))
    training = {"trained_keys": keys[:1], "incumbent_trained_keys": keys[:1]}
    field = "trained_keys" if role == "challenger" else "incumbent_trained_keys"
    training[field] += (leak,)
    with pytest.raises(rs.SwapRefusal, match=rf"FRAME_INVALID:.*{role}.*{leak[0] if isinstance(leak, tuple) else leak}"):
        rs.freeze_frame(keys, cutoff=keys[-1], targets=keys[1:-1], reserved=(), **training)


def test_comparison_reads_frozen_frame():
    frame = _frame(TARGETS)
    rows = [(key, 0, POOL, POOL) for key in TARGETS]
    assert rs.compare_pools(frame, rows, ks=KS, holdback_draws=300, loss_margin=0, broken_floor=1)["status"] == "pass"


def test_step5_three_artifact_bundle_accepts_path_objects(tmp_path):
    from pathlib import Path

    names, _ = _bundle(tmp_path)
    del names["preprocess"]
    names = {role: Path(name) for role, name in names.items()}
    assert len(rs.verify_bundle(tmp_path, names, _hashes(tmp_path, names), lambda paths: True)) == 64


@pytest.mark.parametrize("names", [[], ["model", "scored", "sidecar", "preprocess"]])
def test_malformed_bundle_names_have_a_named_refusal(tmp_path, names):
    original, _ = _bundle(tmp_path)
    with pytest.raises(rs.SwapRefusal, match="BUNDLE_INVALID"):
        rs.verify_bundle(tmp_path, names, _hashes(tmp_path, original), lambda paths: True)


@pytest.mark.parametrize(("margin", "floor", "missing"), [
    (None, 300, "loss margin"), (0, None, "broken hit floor"),
    (None, None, "loss margin"),
])
def test_missing_owner_threshold_holds_even_when_pools_lose(margin, floor, missing):
    paired = [(key, 99, POOL, MISS_100) for key in TARGETS]
    result = rs.compare_pools(_frame(TARGETS), paired, ks=KS, holdback_draws=300,
                              loss_margin=margin, broken_floor=floor)
    assert result["status"] == "not decided"
    assert missing in result["reason"]


@pytest.mark.parametrize("hits, loss, verdict", [
    (74, 0, "broken"), (75, 0, "pass"), (75, 11, "worse"), (75, 10, "pass"),
])
def test_shipped_retrain_edges(hits, loss, verdict):
    from pathlib import Path

    settings = json.loads((Path(__file__).resolve().parents[1] /
                           "watcher_policies.json").read_text())["retrain_swap"]
    frame = rs.freeze_frame(KEYS, cutoff=None, targets=TARGETS, reserved=(),
                            trained_keys=KEYS[:-300], incumbent_trained_keys=KEYS[:-300])
    observations = [(key, 99 if i < hits else 999, POOL,
                     MISS_100 if i < loss else POOL) for i, key in enumerate(TARGETS)]
    result = rs.compare_pools(frame, observations, ks=KS,
                              holdback_draws=settings["holdback_draws"],
                              broken_floor=settings["broken_floor"], loss_margin=settings["loss_margin"])
    assert result["status"] == verdict
    assert result["totals"][300]["challenger_hits"] == hits
    assert result["totals"][100]["difference"] == -loss


@pytest.mark.parametrize("count", [299, 300])
def test_full_vote_order_excludes_values_without_a_vote(count):
    votes = [-(701 + 1)] * 1000
    for rank, value in enumerate(range(999, 999 - count, -1), 1):
        votes[value] = -rank
    if count < 300:
        with pytest.raises(rs.SwapRefusal, match="Only 299 numbers received a vote"):
            rs.ordering_from_value_scores(votes, 701, 300)
    else:
        assert rs.ordering_from_value_scores(votes, 701, 300) == list(range(999, 699, -1))


def test_recipe_tracks_settings_program_bytes_and_pinned_survivors(tmp_path):
    programs = [name.replace("*", "one") for name in rs.PROGRAMS]
    for name in programs:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("synthetic program")
    manifests = tmp_path / "agent_manifests"
    manifests.mkdir()
    score = manifests / "full_scoring.json"
    score.write_text('{"default_params":{"chunk_size":10}}')
    (manifests / "reinforcement.json").write_text(
        '{"default_params":{"trials":1,"step2_apply":null,"output_dir":"one"}}')
    step2 = {"pin_digest": "1" * 64, "survivors_npz_sha256": "2" * 64}
    used = {"step2_apply": "on"}
    receipt = rs.recipe_of(tmp_path, step2, used)
    assert len(receipt) == 64
    assert rs.recipe_of(tmp_path, step2, dict(used, trials=1, output_dir="two")) == receipt
    for other in ({}, dict(used, trials=2), dict(used, test_holdout=0.3)):
        assert rs.recipe_of(tmp_path, step2, other) != receipt
    assert rs.recipe_of(tmp_path, dict(step2, pin_digest="3" * 64), used) != receipt
    assert rs.recipe_of(tmp_path, dict(step2, survivors_npz_sha256="4" * 64), used) != receipt
    score.write_text('{"description":"new words","default_params":{"chunk_size":10}}')
    assert rs.recipe_of(tmp_path, step2, used) == receipt
    score.write_text('{"default_params":{"chunk_size":11}}')
    assert rs.recipe_of(tmp_path, step2, used) != receipt
    score.write_text('{"default_params":{"chunk_size":10}}')
    (tmp_path / programs[-1]).write_text("different synthetic program")
    assert rs.recipe_of(tmp_path, step2, used) != receipt
    score.unlink()
    assert rs.recipe_of(tmp_path, step2, used) is None


@pytest.mark.parametrize("extra, same", [((), True), (("--test-holdout", "0.3"), False)])
def test_step5_records_the_recipe_watcher_expects(tmp_path, monkeypatch, extra, same):
    """Step 5's real main(), called as run_step calls it from the shipped manifest, stopped at the fit."""
    import os
    from pathlib import Path
    import sys

    import meta_prediction_optimizer_anti_overfit as step5

    repository = Path(step5.__file__).resolve().parent
    defaults = json.loads((repository / "agent_manifests" / "reinforcement.json").read_bytes())["default_params"]
    defaults.update(step2_apply="on", survivors="rows.json", lottery_data="train.json", output_dir="made")
    argv = ["step5"]
    for key, value in defaults.items():
        flag = "--" + key.replace("_", "-")
        argv += [flag] if value is True else [] if value in (None, False, "") else [flag, str(value)]
    monkeypatch.chdir(tmp_path)
    rows = [{"seed": i, "features": {"a": float(i), "holdout_quality": i / 40}} for i in range(40)]
    Path("rows.json").write_text(json.dumps(rows))
    Path("train.json").write_text("[1, 2, 3]")
    Path("holdout_history.json").write_text("[4]")
    step2 = {"pin_digest": "1" * 64, "survivors_npz_sha256": "2" * 64}
    monkeypatch.setattr(step5, "_item4_row_stamp_check", lambda *a: None)
    monkeypatch.setattr(step5, "_item4_step2_check", lambda *a: dict(step2))
    monkeypatch.setattr(step5, "initialize_cuda_early", lambda: False)
    monkeypatch.setenv("S88_RETRAIN_RECIPE", "")
    monkeypatch.delenv("S88_COMPARE_MODELS_CHILD", raising=False)
    seen = []
    monkeypatch.setattr(step5, "_s88_run_compare_models",
                        lambda *a, **k: seen.append(os.environ["S88_RETRAIN_RECIPE"]))
    monkeypatch.setattr(sys, "argv", argv + list(extra))
    try:
        step5.main()
    except SystemExit:
        pass
    expected = rs.recipe_of(repository, step2, {"step2_apply": "on"})
    assert len(seen) == 1 and len(expected) == 64
    assert (seen[0] == expected) is same

    # a compare child writes that recipe into its record, not one of its own flags
    class Fit(Exception):
        pass

    def fit(self, **_):
        assert self.data_context["retrain_recipe"] == seen[0]
        raise Fit

    monkeypatch.setattr(step5.AntiOverfitMetaOptimizer, "run", fit)
    monkeypatch.setenv("S88_COMPARE_MODELS_CHILD", "1")
    monkeypatch.setattr(sys, "argv", [a for a in argv if a != "--compare-models"] + ["--trials", "2"])
    with pytest.raises(Fit):
        step5.main()


def test_recipe_names_every_program_the_step3_script_starts():
    import re

    root = Path(__file__).resolve().parents[1]
    started = set(re.findall(r'"\$PYTHON_LOCAL"\s+([\w/]+\.py)', (root / "run_step3_full_scoring.sh").read_text()))
    assert "generate_step3_scoring_jobs.py" in started
    assert started - {"step23_endpoints.py"} <= set(rs.PROGRAMS)     # that one only finds the rigs' addresses
    assert all(list(root.glob(name)) for name in rs.PROGRAMS)
    # What those programs load themselves: the training target, and the trials of a neural net.
    assert {"holdout_quality.py", "subprocess_trial_coordinator.py"} <= set(rs.PROGRAMS)


@pytest.mark.parametrize("value, error", [(None, False), (False, False), (True, False), ("yes", True), (1, True)])
def test_refit_setting_is_known(value, error):
    """s924a: refit_on_all_draws is true or false; missing is off; the shipped value is on."""
    from pathlib import Path

    shipped = json.loads((Path(__file__).resolve().parents[1] / "watcher_policies.json").read_text())["retrain_swap"]
    assert shipped["refit_on_all_draws"] is True and rs.settings_error(shipped) is None
    settings = {key: item for key, item in shipped.items() if key != "refit_on_all_draws"}
    if value is not None:
        settings["refit_on_all_draws"] = value
    assert (rs.settings_error(settings) == f"refit_on_all_draws is {value!r}; it must be true or false") == error
    assert (rs.settings_error(settings) is None) != error
