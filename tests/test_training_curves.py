"""[B128 c] Full training curves: a switch, off by default (training_diagnostics.py TrainingCurves).

Made-up data only, in the folder pytest makes. The test_fit_* tests do small CPU trainings:
    CUDA_VISIBLE_DEVICES= python3 -m pytest -q tests/test_training_curves.py
Without any training: add  -k "not fit"
"""
import ast
import json
import os
import shutil
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import training_diagnostics as td  # noqa: E402

FAMILIES = {"neural_net": ".pth", "xgboost": ".json", "lightgbm": ".txt", "catboost": ".cbm"}
STEP5 = "meta_prediction_optimizer_anti_overfit.py"
# LightGBM and CatBoost train on several threads, LightGBM on any OpenCL card it finds (CUDA_VISIBLE_DEVICES does not
# hide that), and then differ from run to run with the switch off too.
ONE_THREAD = {
    "lightgbm": "import lightgbm\ntrain = lightgbm.train\n"
                "lightgbm.train = lambda params, *a, **k: train({**params, 'device': 'cpu', 'num_threads': 1, 'force_row_wise': True}, *a, **k)\n",
    "catboost": "import catboost, functools\n"
                "catboost.CatBoostRegressor = functools.partial(catboost.CatBoostRegressor, thread_count=1)\n"}
SEEDED = ("import hashlib, runpy, sys\nimport numpy as np, torch\n"
          "np.random.seed(7); torch.manual_seed(7)\nsys.path.insert(0, sys.argv[1])\nsys.argv = sys.argv[2:]\n"
          "try:\n    runpy.run_path(sys.argv[0], run_name='__main__')\n"
          "finally:\n    s = np.random.get_state()\n"
          "    print('RNG', hashlib.sha256(torch.get_rng_state().numpy().tobytes() + s[1].tobytes() "
          "+ str(s[2:]).encode()).hexdigest())\n")


def args(**kw):
    return types.SimpleNamespace(**{"enable_diagnostics": True, "diagnostics_level": "full",
                                    "diagnostics_run_id": "r1", "diagnostics_run_started_at": "t", **kw})


# ---- the switch on its way ----------------------------------------------------------------------
def test_switch_travels_in_the_options_and_off_adds_nothing(caplog):
    plain, off, on = (td.diagnostics_options_from_args(a) for a in
                      (args(), args(training_curves=False), args(training_curves=True)))
    assert plain == off and "training_curves" not in off and on == {**off, "training_curves": True}
    assert td.diagnostics_child_flags(on) == td.diagnostics_child_flags(off) + ["--training-curves"]
    caplog.clear()
    assert td.diagnostics_options_from_args(args(training_curves=True, diagnostics_level="legacy")) is None
    assert "not recorded" in caplog.text


def _store_true(script):
    for node in ast.walk(ast.parse((REPO / script).read_text())):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "add_argument" and node.args and \
                getattr(node.args[0], "value", None) == "--training-curves":
            return next(k.value.value for k in node.keywords if k.arg == "action")


def test_manifest_registry_allowlist_and_both_programs_know_the_switch():
    from agents.registry.parameter_registry import ParamType, get_registry_for_agent
    from agents.watcher_applied_types import spec_for
    manifest = json.loads((REPO / "agent_manifests/reinforcement.json").read_text())
    assert manifest["default_params"]["training_curves"] is False
    assert _store_true(STEP5) == _store_true("train_single_trial.py") == "store_true"
    spec = get_registry_for_agent("reinforcement_agent").get_param("training_curves")
    assert (spec.cli_flag, spec.param_type, spec.default) == ("--training-curves", ParamType.BOOL, False)
    assert spec_for(5, "training_curves") == spec_for(5, "enable_diagnostics")
    assert spec_for(3, "training_curves") is None


# ---- the recorder, without a training -------------------------------------------------------------
def small_net(bias=True):
    import torch
    torch.manual_seed(1)
    return torch.nn.Sequential(torch.nn.Linear(3, 4, bias=bias), torch.nn.ReLU(), torch.nn.Linear(4, 1))


def nn_with_curves(net=None):
    diag = td.NNDiagnostics(diagnostics_level="full", training_curves=True)
    diag.attach(net or small_net())
    return diag


def one_epoch(diag, net, epoch, batches, val_loss=1.0):
    """The training loop of train_single_trial.py without an optimiser step."""
    import torch
    net.train()
    for X, y in batches:
        net.zero_grad()
        torch.nn.functional.mse_loss(net(X).squeeze(-1), y).backward()
        diag.on_backward_end()
    net.eval()
    with torch.no_grad():
        net(torch.full((2, batches[0][0].shape[1]), 3.0))       # the validation pass
    diag.on_round_end(epoch, 1.0, val_loss, learning_rate=0.1)


def test_beta_example_the_epoch_is_the_mean_over_batches_not_the_last_one():
    """X-DESIGN-1219 R1, Q2 (a): output norms 1 and 0 give 0.5; both parameter gradients are zero."""
    import torch
    net = torch.nn.Linear(1, 1)
    torch.nn.init.zeros_(net.weight), torch.nn.init.zeros_(net.bias)
    wrapped = torch.nn.Sequential(net)
    diag = nn_with_curves(wrapped)
    one_epoch(diag, wrapped, 0, [(torch.ones(4, 1), torch.tensor([1.0, -1, 1, -1])), (torch.ones(2, 1), torch.zeros(2))])
    layer = diag._curves.layers["0"]
    assert layer["output_grad_l2"] == [0.5] and layer["output_grad_batch_max_abs"] == [0.25]
    assert layer["weight_grad_l2"] == layer["bias_grad_l2"] == [0.0]
    assert diag._curves.batches == [{"from_round": 0, "count": 2, "sizes": [[4, 1], [2, 1]]}]
    assert layer["train_output_mean"] == [0.0] and layer["train_output_zero_fraction"] == [1.0]
    assert diag._round_data[0]["layers"]["0"]["norm"] == 0.0            # the old field is still the last batch


def test_every_figure_equals_an_independent_calculation():
    """Uneven batches; the validation pass and the CD-03 probe are not counted in."""
    import torch
    net = small_net()
    diag = nn_with_curves(net)
    diag.set_gradient_probe(torch.rand(5, 3), torch.zeros(5), torch.nn.MSELoss())
    batches = [(torch.rand(n, 3) - 0.5, torch.rand(n)) for n in (8, 8, 3)]
    want = {name: [] for name in ("0", "2")}
    for X, y in batches:
        net.zero_grad()
        hidden = net[0](X)
        out = net[2](net[1](hidden))
        hidden.retain_grad(), out.retain_grad()
        torch.nn.functional.mse_loss(out.squeeze(-1), y).backward()
        for name, value in (("0", hidden), ("2", out)):
            grads = [value.grad, net[int(name)].weight.grad, net[int(name)].bias.grad]
            want[name].append([f(g) for g in grads for f in (torch.norm, lambda g: g.abs().mean(), lambda g: g.abs().max())]
                              + [value.mean(), value.std(), (value == 0).float().mean()])
    diag._curves._sums, diag._curves._sizes = {}, []                     # the passes above went through the hooks
    for epoch in range(2):
        one_epoch(diag, net, epoch, batches, val_loss=2.0 - epoch)
    keys = [f"{q}_grad_{k}" for q in ("output", "weight", "bias") for k in ("l2", "mean_abs", "batch_max_abs")] + [
        "train_output_mean", "train_output_std", "train_output_zero_fraction"]
    block = diag._curves.block()
    for name, rows in want.items():
        for at, key in enumerate(keys):
            value = float(sum(float(row[at]) for row in rows) / len(rows))
            assert block["layers"][name][key] == pytest.approx([value, value], rel=1e-5, abs=1e-9), (name, key)
        weight = net[int(name)].weight.detach().double().numpy()
        for key, value in (("mean", weight.mean()), ("std", weight.std()), ("min", weight.min()), ("max", weight.max()),
                           ("l2", np.linalg.norm(weight))):
            assert block["layers"][name][f"weight_{key}"] == pytest.approx([value] * 2, rel=1e-5)
        counts = [int(c) for c in block["weight_histograms"]["counts"][name]["weight"][1].split()]
        assert counts == np.histogram(weight, bins=32)[0].tolist()
        assert sum(counts) == block["weight_histograms"]["elements"][name]["weight"] == weight.size
    assert "dead_unit_pct" in block["layers"]["0"] and "dead_unit_pct" not in block["layers"]["2"]
    assert block["batches"] == [{"from_round": 0, "count": 3, "sizes": [[8, 2], [3, 1]]}]      # the same in both epochs
    assert block["states"] == {"terminal": {"round": 1, "epoch_number": 2}, "restored_best": {"round": 1, "epoch_number": 2}}
    assert not block["gaps"] and not block["faults"] and set(block["layers"]["0"]) == set(td.NN_LAYER_FIGURES)


def test_a_missing_or_nonfinite_batch_is_a_gap_and_is_counted(tmp_path):
    import torch
    net = small_net(bias=False)
    diag = nn_with_curves(net)
    good = (torch.rand(4, 3), torch.rand(4))
    one_epoch(diag, net, 0, [good, (torch.full((4, 3), float("nan")), torch.rand(4))], val_loss=float("nan"))
    one_epoch(diag, net, 1, [good, good])
    net.train()
    net(good[0])                                                         # a batch without a backward pass
    one_epoch(diag, net, 2, [good])
    report = json.loads(Path(diag.save(str(tmp_path / "r.json"))).read_text())
    block, first = report["training_curves"], report["training_curves"]["layers"]["0"]
    assert [v is None for v in first["output_grad_l2"]] == [v is None for v in first["weight_grad_l2"]] == [True, False, True]
    assert [v is None for v in first["train_output_zero_fraction"]] == [True, False, False]
    assert first["dead_unit_pct"][0] is None and None not in first["weight_l2"]
    assert block["val_loss"] == [None, 1.0, 1.0] and block["states"]["restored_best"]["round"] == 1
    assert block["gaps"]["0.output_grad_l2"] == {"count": 2, "first_round": 0} and block["gaps"]["val_loss"]["count"] == 1
    assert not any(k.startswith("bias_") for k in first) and "bias_grad_l2" in block["layers"]["2"]


def test_weights_that_have_no_histogram_still_have_their_figures():
    import torch
    net = small_net()
    with torch.no_grad():
        net[0].weight.fill_(1e30)
        net[0].weight[0, 0] = float(np.nextafter(np.float32(1e30), np.float32(2e30)))
        net[2].weight.fill_(1e30)                                        # numpy cannot part value +- 0.5 into 32 bins
    diag = nn_with_curves(net)
    diag.on_round_end(0, 1.0, 1.0)
    block = diag._curves.block()
    assert block["layers"]["2"]["weight_max"] == [1e30]
    assert block["weight_histograms"]["counts"]["2"]["weight"] == [None] and block["gaps"]["2.weight_histogram"]["count"] == 1
    assert block["faults"]["weight_histograms"]["count"] >= 1 and "weight_statistics" not in block["faults"]


def made_up_curves(rounds, elements=99999, layers=4):
    """A record as large as they get: long numbers, full histograms."""
    curves, rng = td.TrainingCurves(), np.random.RandomState(0)
    curves.columns = {"round": list(range(rounds)), "learning_rate": [0.0012345678901234567] * rounds,
                      "train_loss": rng.rand(rounds).tolist(), "val_loss": rng.rand(rounds).tolist()}
    curves.rounds_run, curves._last, curves._best = rounds, rounds - 1, rounds // 2 + 1
    curves.loss = {"function": "MSELoss", "reduction": "mean"}
    curves.batches = [{"from_round": 0, "count": 4, "sizes": [[64, 3], [48, 1]]}]
    text = " ".join([str(elements // 32)] * 31 + [str(elements - 31 * (elements // 32))])
    for at in range(layers):
        name = f"network.{4 * at}"
        curves.layers[name] = {k: [float(f"{v:.6g}") for v in rng.rand(rounds) / 1000] for k in td.NN_LAYER_FIGURES}
        curves.histograms[name] = {part: [text] * rounds for part in ("weight", "bias")}
        curves.elements[name] = {"weight": elements, "bias": elements}
    return curves


@pytest.mark.parametrize("rounds", [500, 5000])
def test_the_record_stays_in_its_limit_and_the_losses_are_never_thinned(rounds):
    block = made_up_curves(rounds).block()
    assert len(json.dumps({"training_curves": block}, indent=2)) <= td.TRAINING_CURVES_MAX_BYTES < 2 * 1024 * 1024
    assert len(block["round"]) == len(block["train_loss"]) == len(block["val_loss"]) == rounds and block["every_round"]
    hist = block["weight_histograms"]
    assert block["layer_stride"] == 1 if rounds == 500 else block["layer_stride"] > 1          # the histograms go first
    for stride, held in ((hist["stride"], hist["rounds"]), (block["layer_stride"], block["layer_rounds"])):
        assert held == [r for r in range(rounds) if r % stride == 0 or r in (rounds // 2 + 1, rounds - 1)]
    assert all(len(v) == len(block["layer_rounds"]) for layer in block["layers"].values() for v in layer.values())
    assert all(len(v) == len(hist["rounds"]) for layer in hist["counts"].values() for v in layer.values())


def test_the_output_gradients_go_last():
    """Owner 2026-12-19, X-B128C-CURVES R1 Q1: the histograms give way first, then the parameters' gradients, and only
    then the output gradients. Beta's case: 1,000 rounds, four layers."""
    seen = {}
    for rounds in (700, 1000, 5000):
        block = made_up_curves(rounds).block()
        assert len(json.dumps({"training_curves": block}, indent=2)) <= td.TRAINING_CURVES_MAX_BYTES
        for layer in block["layers"].values():
            assert len(layer["output_grad_l2"]) == len(block["layer_rounds"])
            held = [k for k in layer if k.startswith(("weight_grad_", "bias_grad_"))]
            assert held == ([] if "layer_figures_left_out" in block else td.PARAMETER_GRADIENTS)
        seen[rounds] = ("layer_figures_left_out" in block, block["layer_stride"] > 1, block["weight_histograms"]["stride"] > 1)
        if rounds == 1000:
            assert block["layer_rounds"] == list(range(1000))                       # every output observation
            told = block["layer_figures_left_out"]
            assert told["figures"] == td.PARAMETER_GRADIENTS and "over its limit" in told["reason"]
    assert seen == {700: (False, False, True), 1000: (True, False, True), 5000: (True, True, True)}


def test_a_fault_is_told_in_the_record_and_the_losses_are_still_there(tmp_path, monkeypatch):
    diag = nn_with_curves()
    monkeypatch.setattr(diag._curves, "_parameters", lambda *a: 1 / 0)
    monkeypatch.setattr(diag._curves, "parameter_gradients", lambda: 1 / 0)
    diag.on_backward_end()
    for epoch in range(12):
        diag.on_round_end(epoch, 1.0 / (epoch + 1), 2.0, learning_rate=0.1)
    report = json.loads(Path(diag.save(str(tmp_path / "r.json"))).read_text())
    block = report["training_curves"]
    assert block["round"] == list(range(12)) and block["every_round"]
    assert block["learning_rate"] == [0.1] * 12 and block["layers"]["0"]["weight_l2"] == [None] * 12
    assert block["faults"]["weight_statistics"]["count"] == 24 and block["faults"]["parameter_gradients"]["count"] == 1
    assert report["round_data_sample"] == [
        {"round": r, "train_loss": 1.0 / (r + 1), "val_loss": 2.0, "learning_rate": 0.1} for r in range(2, 12)]


def test_an_epoch_that_breaks_off_is_in_no_list_and_the_others_are_whole(monkeypatch):
    diag = nn_with_curves()
    figures = dict(td.NN_LAYER_FIGURES)

    class BreaksHalfWay(dict):
        def __iter__(self):
            for at, key in enumerate(figures):
                if at == 5:
                    raise RuntimeError("half an epoch")
                yield key
    for epoch in range(3):
        with monkeypatch.context() as patch:
            if epoch == 1:
                patch.setattr(td, "NN_LAYER_FIGURES", BreaksHalfWay(figures))
                diag._curves._sizes = [4]           # a batch size that only the broken epoch has
            diag.on_round_end(epoch, 1.0, 2.0 - epoch, learning_rate=0.1)
    block = diag._curves.block()
    assert block["round"] == block["layer_rounds"] == [0, 2] and block["rounds_run"] == 3 and not block["every_round"]
    assert block["batches"] == [{"from_round": 0, "count": 0, "sizes": []}]
    assert all(len(block[key]) == 2 for key in ("train_loss", "val_loss", "learning_rate"))
    assert all(len(v) == 2 for layer in block["layers"].values() for v in layer.values())
    assert all(len(v) == 2 for layer in block["weight_histograms"]["counts"].values() for v in layer.values())
    assert block["gaps"]["0.output_grad_l2"] == {"count": 2, "first_round": 0}       # the lists' own gaps, no others
    assert block["faults"]["curves"] == {"count": 1, "first_error": "RuntimeError: half an epoch"}


def test_an_error_in_a_layer_hook_is_told_in_faults(monkeypatch):
    import torch
    net = small_net()
    diag = nn_with_curves(net)
    monkeypatch.setattr(diag._curves, "batch", lambda *a, **k: 1 / 0)
    one_epoch(diag, net, 0, [(torch.rand(4, 3), torch.rand(4))])
    faults = diag._curves.block()["faults"]
    assert {k: v["count"] for k, v in faults.items()} == {"forward_hook": 2, "backward_hook": 2}
    assert faults["forward_hook"]["first_error"].startswith("ZeroDivisionError")


def test_both_batch_paths_call_the_gradient_reader_between_backward_and_step():
    lines = [line.split("#")[0].strip() for line in (REPO / "train_single_trial.py").read_text().splitlines()]
    at = [i for i, line in enumerate(lines) if line == "loss.backward()"]
    assert len(at) == 2                                                  # the whole batch, and small batches
    for i in at:
        assert lines[i + 1:i + 4] == ["if _nn_diag is not None:", "_nn_diag.on_backward_end()", "optimizer.step()"]


class Refuses(dict):
    def __setitem__(self, key, value):
        raise RuntimeError("hook broke")


@pytest.mark.parametrize("broken", [False, True])
def test_the_hooks_change_nothing_and_a_broken_one_does_not_reach_the_net(broken):
    """One backward pass, no optimiser step."""
    import torch
    from models.wrappers.neural_net_wrapper import SurvivorQualityNet
    torch.manual_seed(1)
    model, X = SurvivorQualityNet(5, [6, 4], 0.3), torch.rand(20, 5)
    with torch.no_grad():
        model.network[0].weight[2] = 0.0                                    # unit 2 of the first layer is dead
        model.network[0].bias[2] = 0.0
    diag = td.NNDiagnostics(diagnostics_level="full", training_curves=True)
    diag.set_gradient_probe(X[:8], torch.zeros(8), torch.nn.MSELoss())
    if broken:
        diag._curves.dead_units = Refuses()
    diag.attach(model)
    model.train()
    model(X).pow(2).mean().backward()
    before = [p.grad.clone() for p in model.parameters()]
    diag.on_backward_end()
    assert not diag._curves.dead_units and not diag._curves.faults       # only the validation pass counts
    grads = before
    state = {k: v.clone() for k, v in model.state_dict().items()}
    for training in (False, True):
        model.eval()
        model(X)
        model.train(training)
        rng = torch.get_rng_state()
        diag.on_round_end(0, 1.0, 1.0)
        assert torch.equal(rng, torch.get_rng_state()) and model.training is training
    assert all(torch.equal(g, p.grad) for g, p in zip(grads, model.parameters()))
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in state.items())
    first = diag._curves.layers["network.0"]
    assert first["weight_grad_l2"][0] == pytest.approx(float(grads[0].norm()), rel=1e-5)
    assert first["weight_grad_l2"][1] is None                            # no training batch in the second round
    if broken:
        assert "hook broke" in diag._curves.faults["dead_units"]["first_error"]
        assert first["dead_unit_pct"] == [None, None]
    else:
        assert not diag._curves.faults and first["dead_unit_pct"][0] >= 100 / 6 - 1e-3
    diag.detach()
    assert not any(m._forward_hooks or m._backward_hooks for m in model.modules())


def small_disk(folder, room):
    """open() for a disk with `room` bytes under `folder`: what does not fit is cut off with an error."""
    def opener(path, mode="r", *a, **k):
        f = open(path, mode, *a, **k)
        real = f.write

        class File:
            __enter__, __exit__ = (lambda s: s), (lambda s, *x: f.close())

            def __getattr__(self, name):
                return getattr(f, name)

            def write(self, data):
                f.flush()
                free = max(0, room - sum(p.stat().st_size for p in folder.rglob("*") if p.is_file()))
                real(data[:free])
                if len(data) > free:
                    raise OSError(28, "No space left on device")
        return File() if "w" in mode else f
    return opener


@pytest.mark.parametrize("bound", [False, True])
def test_on_a_small_disk_every_copy_of_the_report_is_whole(tmp_path, monkeypatch, bound):
    outcomes = set()
    off = td.NNDiagnostics(diagnostics_level="full")
    off._layer_names = ["0", "2"]
    off.save(str(tmp_path / "off.json"))
    for room in range(6_000, 90_000, 4_000):
        folder = tmp_path / str(room)
        (folder / "s").mkdir(parents=True)
        diag = nn_with_curves()
        diag._curves.columns["round"] = list(range(1500))
        with monkeypatch.context() as patch:
            patch.setattr(td, "open", small_disk(folder, room), raising=False)
            if bound:
                diag.save_bound(str(folder / "s/r.json"), [str(folder / "a.json"), str(folder / "b.json")], {})
            else:
                diag.save(str(folder / "a.json"))
                shutil.copyfile(folder / "a.json", folder / "b.json")         # the worker's canonical copy
        files = [p for p in folder.rglob("*") if p.is_file()]
        assert sum(p.stat().st_size for p in files) <= room and {p.suffix for p in files} == {".json"}
        texts = {p.read_text() for p in files}
        assert len(texts) == 1
        report = json.loads(texts.pop())
        if "training_curves" not in report:                      # the report of the switch off, nothing more
            main = json.loads((tmp_path / "off.json").read_text())
            assert {**report, "generated_at": 0} == {**main, "generated_at": 0}
        outcomes.add("training_curves" in report)
    assert outcomes == {True, False}


@pytest.mark.parametrize("rounds, whole", [(30, True), (800, True), (6000, False)])
def test_trees_above_500_rounds_are_whole_and_the_old_fields_stay(monkeypatch, rounds, whole):
    def curves(model, kind, *data, max_points=500, lgb_val_record=None):
        points, stride = td._stage_points(rounds, max_points)
        loss = [1.0 / p for p in points]
        return {"rounds": [p - 1 for p in points], "train": loss, "val": loss, "used_rounds": rounds,
                "rounds_run": rounds, "stride": stride, "source": "made up"}
    monkeypatch.setattr(td, "tree_curves", curves)
    monkeypatch.setattr(td, "tree_importance", lambda *a: (np.zeros(2), "gain"))
    X, y = np.random.RandomState(0).rand(6, 2), np.zeros(6)
    off, on = (td.build_tree_diagnostics_full(object(), "catboost", X, y, X, y, options=o)
               for o in ({}, {"training_curves": True}))
    old, new = off.get_report(), on.get_report()
    assert new["diagnostics_settings"].pop("training_curves") is True
    assert old == new
    block = on._curves.block()
    assert (block["every_round"], block["rounds_run"]) == (whole, rounds)
    assert block["round"] == list(range(rounds)) if whole else block["round_stride"] == 2


def test_a_fault_in_the_tree_curves_leaves_the_report(monkeypatch, tmp_path):
    diag = td.TrainingDiagnostics.create("xgboost", diagnostics_level="full", training_curves=True)
    monkeypatch.setattr(diag._curves, "block", lambda: 1 / 0)
    report = json.loads(Path(diag.save(str(tmp_path / "r.json"))).read_text())
    assert report["status"] == "partial" and "ZeroDivisionError" in str(report["training_curves"]["faults"])


# ---- off, the output gradients alone, both (owner 2026-12-19, X-DESIGN-1219 R1 Q2) ------------------
def small_loop(mode, sizes):
    """A loop of its own with dropout, Adam, early stopping and the best epoch put back: all that it computed, as bytes.
    `output`: the reader of the parameters' gradients is passed by, here in the test only; there is no switch for it."""
    import io
    import torch
    torch.manual_seed(5)
    X, y = torch.rand(6, 3), torch.rand(6)
    net = torch.nn.Sequential(torch.nn.Linear(3, 8), torch.nn.ReLU(), torch.nn.Dropout(0.3), torch.nn.Linear(8, 1))
    step, loss_of = torch.optim.Adam(net.parameters(), lr=0.05), torch.nn.MSELoss()
    diag = td.NNDiagnostics(diagnostics_level="full", training_curves=mode != "off")
    diag.attach(net)
    if mode == "output":
        diag._curves.parameter_gradients = lambda: None
    seen, best, kept, waited = [], float("inf"), None, 0

    def state():
        out = io.BytesIO()
        torch.save([net.state_dict(), step.state_dict(), torch.get_rng_state()], out)
        return out.getvalue()
    for epoch in range(40):
        net.train()
        for rows in torch.randperm(6).split(sizes):
            step.zero_grad()
            loss = loss_of(net(X[rows]).squeeze(-1), y[rows])
            loss.backward()
            diag.on_backward_end()
            step.step()
            seen.append(loss.item())
        net.eval()
        with torch.no_grad():
            val = loss_of(net(X).squeeze(-1), 1 - y).item()          # gets worse as the net learns y: an early stop
        diag.on_round_end(epoch, loss.item(), val, learning_rate=0.05)
        seen += [val, state()]
        if val < best:
            best, waited, kept = val, 0, (epoch, {k: v.clone() for k, v in net.state_dict().items()})
        else:
            waited += 1
        if waited == 3:
            break
    diag.detach()
    net.load_state_dict(kept[1])
    with torch.no_grad():
        seen += [kept[0], epoch, state(), net(X).numpy().tobytes()]
    assert epoch < 39 and not any(m._forward_hooks or m._backward_hooks for m in net.modules())
    return seen, diag._curves and diag._curves.block()


def three_ways(blocks):
    """What the two recorders hold: the output gradients both, the parameters' gradients only the last one."""
    output, both = blocks
    for name, layer in both["layers"].items():
        assert layer["output_grad_l2"] == output["layers"][name]["output_grad_l2"] and None not in layer["output_grad_l2"]
        assert None not in layer["weight_grad_l2"] and set(output["layers"][name]["weight_grad_l2"]) == {None}


@pytest.mark.parametrize("sizes", [6, 4])
def test_off_output_alone_and_both_compute_the_same_in_a_small_loop(sizes):
    """The whole batch, and small batches with a short tail (4 + 2)."""
    off, output, both = (small_loop(mode, sizes) for mode in ("off", "output", "both"))
    assert off[0] == output[0] == both[0] and off[1] is None
    three_ways((output[1], both[1]))


# ---- small trainings (not run on the Kamrui) --------------------------------------------------------
def made_up(folder):
    rng = np.random.RandomState(3)
    X = rng.rand(300, 12).astype(np.float32)
    X[:, 11] = 1.0
    y = (X[:, 0] + 0.3 * X[:, 1] ** 2 + 0.05 * rng.rand(300)).astype(np.float32)
    path = Path(folder) / "made_up.npz"
    np.savez(path, X_train=X[:240], y_train=y[:240], X_val=X[240:], y_val=y[240:],
             feature_names=np.array([f"made_up_{i}" for i in range(12)]))
    return path


def model_bytes(path, family):
    """The model file. CatBoost stamps an id and the finish time (whose length varies) into every file; both are
    given one fixed value."""
    if family == "catboost":
        import catboost
        model = catboost.CatBoostRegressor().load_model(str(path))
        for key in ("model_guid", "train_finish_time"):
            assert model.get_metadata()[key]
            model.get_metadata()[key] = "-"
        path = Path(path).with_suffix(".same_stamps.cbm")
        model.save_model(str(path))
    return Path(path).read_bytes()


def fit(code, folder, family, data, *extra, rounds=30, before=""):
    """`before`: lines that run in front of the program. train_single_trial.py of `code` with fixed seeds. (model bytes, report without times, RNG state, seconds)"""
    folder = Path(folder)
    folder.mkdir(parents=True)
    params = {"epochs": rounds, "n_estimators": rounds, "hidden_layers": [32, 16], "batch_size": 64,
              "early_stopping_patience": rounds}
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
               OPENBLAS_NUM_THREADS="2")
    done = subprocess.run(
        [sys.executable, "-B", "-c", before + ONE_THREAD.get(family, "") + SEEDED, str(code), str(Path(code) / "train_single_trial.py"),
         "--model-type", family, "--data-path", str(data), "--params", json.dumps(params), "--save-model",
         "--model-output-dir", "out", "--enable-diagnostics", "--diagnostics-level", "full",
         "--diagnostics-run-id", "r1", "--diagnostics-run-started-at", "t", *extra],
        cwd=folder, env=env, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]
    lines = done.stdout.strip().splitlines()
    result = json.loads(next(x for x in lines if x.startswith("{")))
    report = json.loads((folder / f"diagnostics_outputs/{family}_diagnostics.json").read_text())
    report.pop("generated_at")
    return (model_bytes(folder / result["checkpoint_path"], family), report,
            next(x for x in lines if x.startswith("RNG")), result["duration"])


NN = ("--normalize-features", "--use-leaky-relu", "--batch-mode")


OUTPUT_ALONE = ("import sys\nsys.path.insert(0, sys.argv[1])\nimport training_diagnostics\n"
                "training_diagnostics.TrainingCurves.parameter_gradients = lambda self: None\n")


@pytest.mark.parametrize("batch", ["full", "mini"])
def test_fit_is_the_same_off_output_alone_and_both(tmp_path, batch):
    """The three-way comparison on the real program of Step 5's neural net."""
    data, on = made_up(tmp_path), "--training-curves"
    off, output, both = (fit(REPO, tmp_path / name, "neural_net", data, *NN, batch, *more, before=before) for name, more, before in (
        ("off", (), ""), ("output", (on,), OUTPUT_ALONE), ("both", (on,), "")))
    blocks = [run[1].pop("training_curves") for run in (output, both)]
    for run in (output, both):
        assert run[1]["diagnostics_settings"].pop("training_curves") is True
        assert run[:3] == off[:3]                                    # model file, the whole old report, random state
    assert blocks[0]["val_loss"] == blocks[1]["val_loss"] and blocks[0]["states"] == blocks[1]["states"]
    three_ways(blocks)


@pytest.mark.parametrize("family, extra", [("neural_net", (*NN, "full")), ("neural_net", (*NN, "mini")),
                                           ("xgboost", ()), ("lightgbm", ()), ("catboost", ())])
def test_fit_is_the_same_on_and_off(tmp_path, family, extra):
    data = made_up(tmp_path)
    model, off, rng, _ = fit(REPO, tmp_path / "off", family, data, *extra)
    model_on, on, rng_on, _ = fit(REPO, tmp_path / "on", family, data, *extra, "--training-curves")
    assert model_on == model and rng_on == rng
    block = on.pop("training_curves")
    assert on["diagnostics_settings"].pop("training_curves") is True
    assert on == off                                                 # every old field, the ten-round sample too
    assert block["every_round"] and not block["faults"]
    assert block["val_loss"][-10:] == [r["val_loss"] for r in off["round_data_sample"]]
    if family == "neural_net":
        assert not block["gaps"] and block["layer_stride"] == block["weight_histograms"]["stride"] == 1
        assert all(len(v) == block["rounds_run"] for layer in block["layers"].values() for v in layer.values())
        assert block["loss"] == {"function": "MSELoss", "reduction": "mean"}
        sizes = [[240, 1]] if extra[-1] == "full" else [[64, 3], [48, 1]]
        assert block["batches"] == [{"from_round": 0, "count": sum(n for _, n in sizes), "sizes": sizes}]
        import io
        import torch
        kept = torch.load(io.BytesIO(model), weights_only=False, map_location="cpu")
        best = block["states"]["restored_best"]
        assert best == {"round": off["training_summary"]["best_val_round"], "epoch_number": kept["best_epoch"]}
        assert block["states"]["terminal"]["round"] == block["rounds_run"] - 1
        for name, layer in block["layers"].items():                       # the saved model is the best epoch
            weight = kept["state_dict"][f"{name}.weight"].double().numpy()
            assert layer["weight_l2"][best["round"]] == pytest.approx(np.linalg.norm(weight), rel=1e-5)
            assert block["weight_histograms"]["counts"][name]["weight"][best["round"]] == " ".join(
                str(c) for c in np.histogram(weight, bins=32)[0])
            assert len(set(layer["weight_l2"])) > 1 and all(v > 0 for v in layer["weight_grad_l2"])
