"""Step 6 input identity regressions, with synthetic files and no model training."""

from contextlib import nullcontext
from concurrent.futures import ThreadPoolExecutor
import builtins
import errno
import hashlib
import inspect
import io
import json
import logging
import os
from pathlib import Path
import signal
import subprocess
import sys

import pytest

import models.model_factory as factory
import prediction_generator as pg


def digest(data):
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(pg, "GPU_AVAILABLE", False)
    monkeypatch.setattr(pg, "setup_logging", lambda config: logging.getLogger(__name__))
    monkeypatch.setattr(pg, "_git_state", lambda: ("0" * 40, False))
    monkeypatch.setattr(pg.SurvivorScorer, "_generate_sequence",
                        lambda self, seed, size, skip: [seed] * size)

    def write(name, data):
        Path(name).write_text(json.dumps(data))

    rows = [{"seed": i, "features": {"f": i}} for i in range(1, 5)]
    history = [{"date": "2026-01-01", "session": "midday", "draw": 11}]
    write("history.json", history)
    write("scored.json", rows)
    write("config.json", {"prediction": {"pool_size": 2, "k": 2}})
    Path("models").mkdir()
    checkpoint = Path("models/model.txt")
    checkpoint.write_bytes(b"checkpoint A")
    sidecar = Path("models/best_model.meta.json")
    meta = {
        "model_type": "lightgbm",
        "checkpoint_path": str(checkpoint),
        "feature_schema": {"per_seed_feature_names": ["f"]},
        "agent_metadata": {"run_id": "synthetic"},
        "signal_quality": {"prediction_allowed": True},
        "step5_identity": {"checkpoint_sha256": digest(checkpoint.read_bytes())},
        "data_context": {
            "training_window": {"end_draw": 1},
            "training_input": {
                "schema": "tfm.step5.training_input.v1",
                "file": "scored.json",
                "file_sha256": digest(Path("scored.json").read_bytes()),
                "rows": len(rows),
            },
        },
    }
    write(sidecar, meta)
    canonical = Path("predictions/next_draw_prediction.json")
    canonical.parent.mkdir()
    canonical.write_text("previous output")
    ledger = Path("ledger.jsonl")
    common = ["step6", "--config", "config.json", "--models-dir", "models",
              "--lottery-history", "history.json"]
    scored = ["--survivor-source", "scored", "--survivors-scored", "scored.json",
              "--seal-pool-ledger", str(ledger), "--target-date", "2026-01-01",
              "--target-session", "evening", "--seal-k", "2"]

    def run(*, source="scored", mode="on", extra=()):
        flags = scored if source == "scored" else ["--survivors-forward", "scored.json"]
        switch = [] if mode is None else ["--strict-inputs", mode]
        monkeypatch.setattr(sys, "argv", common + flags + switch + list(extra))
        return pg.main()

    return run, write, checkpoint, sidecar, meta, canonical, ledger


def assert_refusal(inputs, capsys, message, *, rc=1):
    run, _, _, _, _, canonical, ledger = inputs
    assert run() == rc
    stderr = capsys.readouterr().err
    assert "STEP 6 REFUSED:" in stderr
    assert message in stderr
    assert ".step6-checkpoint-" not in stderr
    assert not canonical.exists()
    assert [p.read_text() for p in canonical.parent.glob("history/retired_after_refusal_*")] == [
        "previous output"
    ]
    assert not ledger.exists()
    assert not list(Path.cwd().glob(".step6-checkpoint-*"))


def test_constructor_signature():
    assert list(inspect.signature(pg.PredictionGenerator.__init__).parameters) == [
        "self", "config", "logger"
    ]


def test_F02_hash_is_from_the_copy(inputs, monkeypatch):
    _, _, checkpoint, _, _, _, _ = inputs
    original = checkpoint.read_bytes()
    boundary = pg._boundary_checkpoint_sha256

    def replace_after_copy(path, **kwargs):
        result = boundary(path, **kwargs)
        if kwargs.get("copy_to") is not None:
            checkpoint.write_bytes(b"checkpoint B")
        return result

    monkeypatch.setattr(pg, "_boundary_checkpoint_sha256", replace_after_copy)
    with pg._verified_checkpoint_copy(checkpoint, digest(original)) as (private, sha):
        assert Path(private).read_bytes() == original
        assert sha == digest(original)
    assert not Path(private).exists()


@pytest.mark.parametrize("failure", [FileNotFoundError, RuntimeError], ids=["F12", "F21"])
def test_loader_failure_refuses(inputs, monkeypatch, capsys, failure):
    def fail(model_type, path, device):
        if failure is FileNotFoundError:
            Path(path).unlink()
            Path(path).read_bytes()
        raise failure(f"synthetic loader failure: {path}")

    monkeypatch.setattr(factory, "load_model", fail)
    assert_refusal(inputs, capsys, "model checkpoint (models/model.txt) could not be loaded")


@pytest.mark.parametrize(("file", "field", "message"), [
    ("sidecar", "agent_metadata", "agent_metadata must be an object"),
    ("sidecar", "signal_quality", "signal_quality must be an object"),
    ("history", None, "history: expected a list of draws"),
    ("history", "draws", "history: expected a list of draws"),
])
def test_shapes_refused(inputs, capsys, file, field, message):
    _, write, _, sidecar, meta, _, _ = inputs
    if file == "sidecar":
        meta[field] = []
        write(sidecar, meta)
    else:
        write("history.json", {"draws": 7} if field else 7)
    assert_refusal(inputs, capsys, message)


@pytest.mark.parametrize("path", ["history.json", "models/best_model.meta.json"])
def test_nonregular_input_refused(inputs, capsys, path):
    Path(path).unlink()
    Path(path).mkdir()
    # An ordinary open of a directory raises EISDIR. Require the checked-open refusal.
    assert_refusal(inputs, capsys, "is a directory; Step 6 refuses to open it")


@pytest.mark.parametrize("argument", ["metadata", "checkpoint_path"])
def test_F18_factory_inputs_are_a_pair(inputs, argument):
    _, _, checkpoint, _, meta, _, _ = inputs
    value = meta if argument == "metadata" else str(checkpoint)
    with pytest.raises(ValueError, match="must be supplied together"):
        factory.load_model_from_sidecar("models", **{argument: value})


def test_F19_factory_unavailable(inputs, monkeypatch, capsys):
    monkeypatch.setattr(pg, "MULTI_MODEL_AVAILABLE", False)
    assert_refusal(inputs, capsys, "model factory is unavailable")


def test_strict_checkpoint_mismatch_refused(inputs, capsys):
    _, _, checkpoint, _, _, _, _ = inputs
    checkpoint.write_bytes(b"checkpoint B")
    assert_refusal(inputs, capsys, "are from different generations")


@pytest.mark.parametrize("bad_sum", [None, 1, "not a sha256"])
def test_strict_invalid_checkpoint_sum_refused(inputs, capsys, bad_sum):
    _, write, _, sidecar, meta, _, _ = inputs
    meta["step5_identity"]["checkpoint_sha256"] = bad_sum
    write(sidecar, meta)
    assert_refusal(inputs, capsys, "requires step5_identity.checkpoint_sha256")


@pytest.mark.parametrize(("missing_checkpoint", "missing_training", "model_type"), [
    ("block", True, "lightgbm"),
    ("field", False, "lightgbm"),
    (None, True, "lightgbm"),
    ("block", False, "random_forest"),
    ("block", True, "random_forest"),
], ids=["both", "checkpoint-only", "count-only", "forest", "forest-count-only"])
def test_strict_optional_identity(inputs, monkeypatch, missing_checkpoint, missing_training, model_type):
    run, write, checkpoint, sidecar, meta, canonical, ledger = inputs
    if missing_checkpoint == "block":
        meta.pop("step5_identity")
    elif missing_checkpoint == "field":
        meta["step5_identity"].pop("checkpoint_sha256")
    if missing_training:
        dc = meta["data_context"]
        dc.pop("training_input")
        dc["survivor_source"] = {"survivor_count": 4, "file_path": "scored.json"}

    native_load = factory.load_model
    if model_type == "random_forest":
        from models.wrappers.random_forest_wrapper import RandomForestWrapper
        forest = RandomForestWrapper({"n_estimators": 1, "random_state": 0, "n_jobs": 1})
        forest.fit([[1], [2], [3], [4]], [1, 2, 3, 4])
        checkpoint = Path(forest.save("models/model.joblib"))
        meta.update(model_type=model_type, checkpoint_path=str(checkpoint))
    original = checkpoint.read_bytes()
    write(sidecar, meta)
    loaded = []

    class Model:
        def predict(self, features):
            return features[:, 0]

    def load(kind, path, device):
        assert kind == model_type
        assert device == "cpu"
        assert Path(path) != checkpoint
        assert Path(path).read_bytes() == original
        loaded.append(path)
        return native_load(kind, path, device) if kind == "random_forest" else Model()

    monkeypatch.setattr(factory, "load_model", load)
    assert run() == 0
    assert len(loaded) == 1
    assert not Path(loaded[0]).exists()
    seal = json.loads(ledger.read_text().splitlines()[0])
    assert len(seal["pool"]) == 2
    identity = seal["w2_input"]
    assert identity["checkpoint_sha256"] == digest(original)
    binding = identity["training_input_binding"]
    assert binding["binding"] == ("survivor_count_only" if missing_training else "training_input")
    assert binding["scored_file_sha256"] == digest(Path("scored.json").read_bytes())
    metadata = json.loads(canonical.read_text())["agent_metadata"]
    assert ("sidecar has no Step 5 checkpoint SHA-256" in metadata["reasoning"]) == bool(missing_checkpoint)
    assert next(entry["hash"] for entry in metadata["inputs"] if entry.get("role") == "model_checkpoint") \
        == "sha256:" + digest(original)


@pytest.mark.parametrize("mode", [None, "off"])
def test_off_preserves_count_only_binding(inputs, monkeypatch, mode):
    run, write, checkpoint, sidecar, meta, _, ledger = inputs
    dc = meta["data_context"]
    dc.pop("training_input")
    dc["survivor_source"] = {"survivor_count": 4, "file_path": "scored.json"}
    write(sidecar, meta)

    class Model:
        def predict(self, features):
            return features[:, 0]

    def load(model_type, path, device):
        assert Path(path) == checkpoint
        return Model()

    monkeypatch.setattr(factory, "load_model", load)
    assert run(mode=mode) == 0
    seal = json.loads(ledger.read_text().splitlines()[0])
    assert seal["w2_input"]["training_input_binding"]["binding"] == "survivor_count_only"


@pytest.mark.parametrize("phase", ["after_scored_read", "before_binding", "after_load", "before_seal"])
def test_vote_and_seal_share_consumed_bytes(inputs, monkeypatch, phase):
    run, write, checkpoint, sidecar, meta, canonical, ledger = inputs
    files = {
        "checkpoint": checkpoint,
        "scored": Path("scored.json"),
        "history": Path("history.json"),
        "sidecar": sidecar,
    }
    original = {role: digest(path.read_bytes()) for role, path in files.items()}
    swapped = set()

    def swap_json(role, data):
        if role in swapped:
            return
        write(files[role].with_suffix(".replacement"), data)
        files[role].with_suffix(".replacement").replace(files[role])
        swapped.add(role)

    def swap_scored_and_sidecar():
        swap_json("scored", [{"seed": 55, "features": {"f": -1}}] * 4)
        swap_json("sidecar", {**meta, "feature_schema": {"per_seed_feature_names": ["foreign"]}})

    class Model:
        def predict(self, features):
            assert features[:, 0].tolist() == [1, 2, 3, 4]
            return features[:, 0]

    def load(model_type, path, device):
        assert model_type == "lightgbm"
        assert Path(path) != checkpoint
        assert digest(Path(path).read_bytes()) == original["checkpoint"]
        if phase == "after_load":
            swap_scored_and_sidecar()
            checkpoint.write_bytes(b"checkpoint B")
        return Model()

    def wrap(name, before):
        real = getattr(pg, name)

        def wrapped(*args, **kwargs):
            before()
            return real(*args, **kwargs)

        monkeypatch.setattr(pg, name, wrapped)

    monkeypatch.setattr(factory, "load_model", load)
    if phase == "after_scored_read":
        read = pg._read_json_hashed

        def read_then_swap(path, role=None):
            parsed = read(path, role)
            if role == "scored survivors":
                swap_json("scored", [{"seed": 55, "features": {"f": -1}}] * 4)
            return parsed

        monkeypatch.setattr(pg, "_read_json_hashed", read_then_swap)
    if phase == "before_binding":
        wrap("_w2_input_identity", swap_scored_and_sidecar)

    def swap_before_seal():
        if phase in ("after_scored_read", "before_seal"):
            swap_scored_and_sidecar()
        swap_json("history", [{"date": "2026-01-01", "session": "midday", "draw": 44}])

    wrap("_seal_records", swap_before_seal)
    assert run() == 0
    assert swapped == {"scored", "sidecar", "history"}
    seal = json.loads(ledger.read_text().splitlines()[0])
    assert seal["pool"] == [4, 3]
    assert seal["dataset_sha256"] == original["history"]
    assert seal["settings"]["survivors_sha256"] == original["scored"]
    assert seal["settings"]["sidecar_sha256"] == original["sidecar"]
    assert seal["w2_input"]["checkpoint_sha256"] == original["checkpoint"]
    assert seal["w2_input"]["sidecar_sha256"] == original["sidecar"]
    assert seal["w2_input"]["training_input_binding"]["scored_file_sha256"] == original["scored"]
    entries = json.loads(canonical.read_text())["agent_metadata"]["inputs"]
    recorded = {entry.get("role"): entry.get("hash") for entry in entries}
    assert recorded["model_checkpoint"] == "sha256:" + original["checkpoint"]
    assert recorded["lottery_history"] == "sha256:" + original["history"]
    assert recorded["scored_survivors"] == "sha256:" + original["scored"]
    assert recorded["model_sidecar"] == "sha256:" + original["sidecar"]
    assert not list(Path.cwd().glob(".step6-checkpoint-*"))


def test_sidecar_read_once(inputs, monkeypatch):
    run, _, _, sidecar, _, _, _ = inputs
    reads = []

    def count_reads(opener):
        def counted(path, *args, **kwargs):
            if isinstance(path, (str, os.PathLike)) and Path(path).resolve() == sidecar.resolve():
                reads.append(path)
            return opener(path, *args, **kwargs)
        return counted

    class Model:
        def predict(self, features):
            return features[:, 0]

    monkeypatch.setattr(os, "open", count_reads(os.open))
    monkeypatch.setattr(builtins, "open", count_reads(builtins.open))
    monkeypatch.setattr(io, "open", count_reads(io.open))
    monkeypatch.setattr(factory, "load_model", lambda *args, **kwargs: Model())
    assert run() == 0
    assert len(reads) == 1


@pytest.mark.parametrize("first_load_fails", [False, True])
def test_reused_config_reads_current_model(inputs, monkeypatch, first_load_fails):
    _, write, checkpoint, sidecar, meta, _, _ = inputs
    cfg = pg.PredictionConfig(models_dir="models")
    cfg._step6_sidecar_input = (meta, digest(sidecar.read_bytes()))
    other = Path("other")
    other.mkdir()
    other_checkpoint = other / checkpoint.name
    other_checkpoint.write_bytes(b"checkpoint B")
    write(other / sidecar.name, {
        **meta,
        "checkpoint_path": str(other_checkpoint),
        "step5_identity": {"checkpoint_sha256": digest(other_checkpoint.read_bytes())},
    })
    model_a, model_b = object(), object()

    def load(model_type, path, device):
        if Path(path).read_bytes() == b"checkpoint A":
            if first_load_fails:
                raise RuntimeError("first model failed")
            return model_a
        return model_b

    monkeypatch.setattr(factory, "load_model", load)
    logger = logging.getLogger(__name__)
    if first_load_fails:
        with pytest.raises(pg._CheckpointIdentityRefusal, match="first model failed"):
            pg.PredictionGenerator(cfg, logger)
        first_load_fails = False
    else:
        assert pg.PredictionGenerator(cfg, logger).model is model_a
    cfg.models_dir = str(other)
    assert pg.PredictionGenerator(cfg, logger).model is model_b


def test_off_missing_checkpoint_keeps_warning(inputs, caplog):
    _, _, checkpoint, _, _, _, _ = inputs
    checkpoint.unlink()
    cfg = pg.PredictionConfig(models_dir="models")
    assert pg.PredictionGenerator(cfg, logging.getLogger(__name__)).model is None
    assert "Model not found" in caplog.text


def test_scaler_refusal_identifies_source(inputs, monkeypatch, capsys):
    _, write, checkpoint, sidecar, meta, _, _ = inputs
    meta["model_type"] = "neural_net"
    write(sidecar, meta)
    monkeypatch.setattr(factory, "load_model", lambda *a, **k: object())
    scaler_paths = []

    def fail(self, private):
        scaler_paths.append(Path(private))
        raise RuntimeError(f"synthetic scaler failure: {private}")

    monkeypatch.setattr(pg.PredictionGenerator, "_load_nn_scaler", fail)
    assert_refusal(inputs, capsys, "checkpoint file read: models/model.txt", rc=4)
    assert len(scaler_paths) == 1
    assert scaler_paths[0].parent.name.startswith(".step6-checkpoint-")


@pytest.mark.parametrize("mode", [None, "off", "on"])
def test_uncovered_source_notice(inputs, capsys, mode):
    assert inputs[0](source="intersection", mode=mode, extra=["--dry-run"]) == 0
    found = [line for line in capsys.readouterr().err.splitlines() if "--strict-inputs" in line]
    if mode == "on":
        assert len(found) == 1
        assert "intersection" in found[0]
        assert "continuing" in found[0]
    else:
        assert found == []


def test_copy_creation_failure_identifies_source(inputs, monkeypatch, capsys):
    def no_space(**kwargs):
        raise OSError(errno.ENOSPC, "synthetic full disk")

    monkeypatch.setattr(pg, "TemporaryDirectory", no_space)
    assert_refusal(inputs, capsys, "could not create the private copy of models/model.txt")


def test_copy_write_failure_identifies_source(inputs, monkeypatch, capsys):
    real_open = Path.open

    class FullDisk:
        def write(self, chunk):
            raise OSError(errno.ENOSPC, "synthetic full disk")

    def open_path(path, mode="r", *args, **kwargs):
        if mode == "xb" and path.parent.name.startswith(".step6-checkpoint-"):
            return nullcontext(FullDisk())
        return real_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", open_path)
    assert_refusal(inputs, capsys, "could not write the private copy of models/model.txt")


def test_multichunk_checkpoint_copy(inputs):
    _, _, checkpoint, _, _, _, _ = inputs
    original = b"A" * (1 << 20) + b"B" * 17
    checkpoint.write_bytes(original)
    with pg._verified_checkpoint_copy(checkpoint, digest(original)) as (path, sha):
        assert Path(path).read_bytes() == original
        assert sha == digest(original)


def test_second_sigint_between_handler_restorations(inputs, monkeypatch):
    _, _, checkpoint, _, _, _, _ = inputs
    exit_stack = pg.contextlib.ExitStack.__exit__
    lines, start = inspect.getsourcelines(exit_stack)
    between_callbacks = next(start + i for i, line in enumerate(lines)
                             if "self._exit_callbacks.pop()" in line)
    delivered = []

    class InterruptRemoval(pg.TemporaryDirectory):
        def cleanup(self):
            signal.raise_signal(signal.SIGINT)
            super().cleanup()

    def trace(frame, event, _arg):
        if frame.f_code is not exit_stack.__code__:
            return None
        if event == "line" and frame.f_lineno == between_callbacks:
            # After directory cleanup and the first handler restoration.
            if len(frame.f_locals["self"]._exit_callbacks) == 1 and not delivered:
                delivered.append(True)
                signal.raise_signal(signal.SIGINT)
        return trace

    monkeypatch.setattr(pg, "TemporaryDirectory", InterruptRemoval)
    original_int = signal.signal(signal.SIGINT, signal.default_int_handler)
    original_term = signal.signal(signal.SIGTERM, signal.SIG_DFL)
    original_trace = sys.gettrace()
    try:
        sys.settrace(trace)
        with pytest.raises(KeyboardInterrupt):
            with pg._verified_checkpoint_copy(checkpoint, digest(checkpoint.read_bytes())):
                pass
        assert delivered == [True]
        assert signal.getsignal(signal.SIGINT) == signal.default_int_handler
        assert signal.getsignal(signal.SIGTERM) == signal.SIG_DFL
        assert not list(Path.cwd().glob(".step6-checkpoint-*"))
    finally:
        sys.settrace(original_trace)
        signal.signal(signal.SIGINT, original_int)
        signal.signal(signal.SIGTERM, original_term)


@pytest.mark.parametrize("when", [
    "creating", "loading", "entering_cleanup", "removing", "loading_and_removing",
])
@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT], ids=["term", "int"])
def test_signal_removes_private_copy(inputs, when, sig):
    _, _, checkpoint, _, _, _, ledger = inputs
    repo = Path(pg.__file__).parent
    child = """
import os
from pathlib import Path
import signal
import prediction_generator as pg
sig = signal.Signals(int(os.environ["TEST_SIGNAL"]))
when = os.environ["TEST_SIGNAL_AT"]
before = signal.getsignal(sig)
if when == "creating":
    mkdir = os.mkdir
    def interrupt_while_creating(path, *args, **kwargs):
        mkdir(path, *args, **kwargs)
        if Path(path).name.startswith(".step6-checkpoint-"):
            signal.raise_signal(sig)
    os.mkdir = interrupt_while_creating
if when == "entering_cleanup":
    class InterruptExit(pg.contextlib.ExitStack):
        def __exit__(self, *exc):
            signal.raise_signal(sig)
            return super().__exit__(*exc)
    pg.contextlib.ExitStack = InterruptExit
if "removing" in when:
    class InterruptRemoval(pg.TemporaryDirectory):
        def cleanup(self):
            signal.raise_signal(sig)
            super().cleanup()
            Path("removal_finished").touch()
    pg.TemporaryDirectory = InterruptRemoval
try:
    with pg._verified_checkpoint_copy("models/model.txt", os.environ["TEST_CHECKPOINT_SHA"]) as (path, _):
        assert Path(path).is_file()
        assert when != "creating", "signal during creation was forgotten"
        if "loading" in when:
            signal.raise_signal(sig)
            raise AssertionError("continued after signal during load")
    raise AssertionError("continued after signal during cleanup")
except (SystemExit, KeyboardInterrupt) as exc:
    if sig == signal.SIGTERM:
        assert isinstance(exc, SystemExit) and exc.code == 128 + sig
    else:
        assert isinstance(exc, KeyboardInterrupt)
    assert not list(Path.cwd().glob(".step6-checkpoint-*"))
    if "removing" in when:
        assert Path("removal_finished").exists()
finally:
    assert signal.getsignal(sig) == before, "caller handler was not restored"
"""
    env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(repo), os.environ.get("PYTHONPATH", ""))),
               TEST_CHECKPOINT_SHA=digest(checkpoint.read_bytes()), TEST_SIGNAL=str(int(sig)),
               TEST_SIGNAL_AT=when)
    finished = subprocess.run([sys.executable, "-c", child], env=env,
                              capture_output=True, text=True, timeout=20)
    assert finished.returncode == 0, finished.stderr
    assert not list(Path.cwd().glob(".step6-checkpoint-*"))
    assert not ledger.exists()


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT], ids=["term", "int"])
def test_copy_keeps_caller_signal_handler(inputs, sig):
    _, _, checkpoint, _, _, _, _ = inputs
    calls = []

    def caller_handler(signum, frame):
        calls.append(signum)

    previous = signal.signal(sig, caller_handler)
    try:
        with pg._verified_checkpoint_copy(checkpoint, digest(checkpoint.read_bytes())):
            assert signal.getsignal(sig) is caller_handler
            signal.raise_signal(sig)
        assert calls == [sig]
        assert signal.getsignal(sig) is caller_handler
    finally:
        signal.signal(sig, previous)


def test_copy_in_worker_thread(inputs):
    _, _, checkpoint, _, _, _, _ = inputs
    original = checkpoint.read_bytes()

    def read_copy():
        with pg._verified_checkpoint_copy(checkpoint, digest(original)) as (path, _):
            return Path(path).read_bytes()

    with ThreadPoolExecutor(max_workers=1) as executor:
        assert executor.submit(read_copy).result() == original


@pytest.mark.parametrize("through_loop", [False, True], ids=["watcher", "loop"])
def test_shipped_step6_command_is_strict(monkeypatch, tmp_path, through_loop):
    """The committed manifest reaches Step 6 through WATCHER and through the loop with the check on."""
    from types import SimpleNamespace

    from agents import watcher_agent as wa
    from agents import watcher_loop as wl

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(wa, "_P05_DATASET_PARAM_KEYS", ())
    agent = wa.WatcherAgent.__new__(wa.WatcherAgent)
    agent.config = wa.WatcherConfig(
        manifests_dir=str(Path(__file__).resolve().parents[1] / "agent_manifests"),
        use_llm=False, force_steps={6})
    agent._ensure_execution_set = lambda params=None: None
    agent._run_preflight_check = lambda step: (True, "")
    agent._run_post_step_cleanup = lambda step: None
    agent._find_results = lambda step: None
    commands = []

    def stream(command, step, timeout):
        commands.append(list(command))
        return subprocess.CompletedProcess(command, 0, "", "")

    agent._run_step_streaming = stream
    params, hook = {}, None
    if through_loop:
        params = wl.LoopRunner._params(SimpleNamespace(ws=SimpleNamespace(marker=None)), {
            "training_checkpoint": {"scored": {"path": str(tmp_path / "scored.json")},
                                    "sidecar": {"path": str(tmp_path / "best_model.meta.json")}},
            "dataset": {"path": str(tmp_path / "history.json")},
            "stream": {"sealed_ledger": str(tmp_path / "sealed.jsonl")},
            "target_draw": {"date": "2001-01-01", "session": "evening"},
            "seal_k": [20], "histories": {"mode": "step1"}})
        hook = wl.StepHook(wl.ChildJournal(str(tmp_path / "children.jsonl")))
    agent.run_step(6, params, _loop=hook)
    command, = commands
    assert command[command.index("--strict-inputs") + 1] == "on"
    assert command[command.index("--survivor-source") + 1] == "scored"
