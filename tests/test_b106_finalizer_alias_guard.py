"""B106 (2026-12-07): the --config-file conversion path fails closed BEFORE writing when the target
is a finalizer-owned name (symlink or not).

TODO row B106 (Gemini X-B39-S149 R1 Q1): `window_optimizer.run_with_config` runs
convert_survivors_to_binary.py, which writes `bidirectional_survivors_binary.npz` directly. In a root
with the D3.5 finalizer symlinks it writes THROUGH the link into `.s172_accumulator/current/`; in a
clean root it leaves a regular file and the next `finalize_run` raises PublicationError
(utils.run_finalizer._bootstrap_root_aliases). The fix: `run_with_config` refuses before any sieve
work, and the converter itself refuses before any write, on a finalizer-owned target — a NAME check
(symlink or not) plus a RESOLVED-path check so a differently-named symlink cannot smuggle a write
into the accumulator. The finalizer, D3.5 and WATCHER are unchanged; WATCHER never passes
--config-file (grep 2026-12-06, agents/ + agent_manifests/).

Test shape:
  * the REAL converter module is driven end-to-end (JSON in, NPZ out) inside a temp run root;
  * the alias case plants the two D3.5 symlinks with a marker file at the link target, so a
    through-the-link write is observable as marker corruption;
  * the clean-root case has no symlink: the refusal must still fire (the NAME alone is owned);
  * a differently-named symlink into current/ must also be refused (resolved-path check);
  * a non-finalizer name must still convert (the guard must not over-block);
  * the REAL window_optimizer.run_with_config is called with output_survivors at the owned name
    and must raise the refusal BEFORE any write or coordinator work (no survivor JSONs appear);
  * mutant arms: the fixed converter source with the guard call removed MUST corrupt the marker /
    leave the regular file — proving the assertions credit the guard.

Not covered here (stated, not claimed): a full GPU/fleet run of run_with_config.
"""
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from utils import run_finalizer as RF       # noqa: E402

_CONVERTER_PATH = REPO / "convert_survivors_to_binary.py"
_WO_PATH = REPO / "window_optimizer.py"

_MARKER = b"certified-generation-marker"


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _alias_target(root: Path, name: str) -> Path:
    return root / RF.ACCUMULATOR_DIRNAME / RF.CURRENT_POINTER_NAME / name


def _make_root_with_aliases(root: Path):
    _alias_target(root, RF.ALL_NPZ_NAME).parent.mkdir(parents=True)
    for name in (RF.ALL_NPZ_NAME, RF.BINARY_NPZ_NAME):
        _alias_target(root, name).write_bytes(_MARKER)
        os.symlink(f"{RF.ACCUMULATOR_DIRNAME}/{RF.CURRENT_POINTER_NAME}/{name}",
                   root / name)


def _records(n):
    """Minimal-but-valid survivor JSON for the converter (any field count)."""
    return [{"seed": 1000 + i, "score": 0.5, "forward_match_rate": 0.5,
             "reverse_match_rate": 0.5, "window_size": 12, "offset": 1434,
             "skip_min": 0, "skip_max": 16, "skip_mode": "constant",
             "prng_type": "java_lcg", "trial_number": 0} for i in range(n)]


def _write_input(root: Path, name: str = "bidirectional_survivors.json") -> Path:
    p = root / name
    p.write_text(json.dumps(_records(3)))
    return p


# ── the converter ─────────────────────────────────────────────────────────────

@pytest.mark.parametrize("name", [RF.ALL_NPZ_NAME, RF.BINARY_NPZ_NAME])
def test_converter_refuses_alias_name_with_symlinks(tmp_path, monkeypatch, name):
    _make_root_with_aliases(tmp_path)
    inp = _write_input(tmp_path)
    out = tmp_path / name
    meta = tmp_path / f"{out.stem}.meta.json"
    with pytest.raises(RuntimeError, match="finalizer-owned"):
        _load(_CONVERTER_PATH, f"csb_b106_{name}").convert_json_to_npz(
            str(inp), str(out), str(meta))
    assert _alias_target(tmp_path, name).read_bytes() == _MARKER, (
        f"the refusal came too late: {name} wrote through the symlink into "
        f"the certified generation")
    assert os.path.islink(out), f"{name} is no longer a symlink"
    assert not meta.exists(), "a meta file was written despite the refusal"


@pytest.mark.parametrize("name", [RF.ALL_NPZ_NAME, RF.BINARY_NPZ_NAME])
def test_converter_refuses_alias_name_in_clean_root(tmp_path, name):
    inp = _write_input(tmp_path)
    out = tmp_path / name
    with pytest.raises(RuntimeError, match="finalizer-owned"):
        _load(_CONVERTER_PATH, f"csb_b106_clean_{name}").convert_json_to_npz(
            str(inp), str(out), str(tmp_path / f"{out.stem}.meta.json"))
    assert not out.exists(), (
        f"a regular {name} appeared in a clean root — the next finalize_run "
        f"would raise PublicationError")


def test_converter_refuses_resolved_path_sneak(tmp_path):
    _make_root_with_aliases(tmp_path)
    inp = _write_input(tmp_path)
    out = tmp_path / "sneak.npz"
    os.symlink(f"{RF.ACCUMULATOR_DIRNAME}/{RF.CURRENT_POINTER_NAME}/"
               f"{RF.BINARY_NPZ_NAME}", out)
    with pytest.raises(RuntimeError, match="finalizer-owned"):
        _load(_CONVERTER_PATH, "csb_b106_sneak").convert_json_to_npz(
            str(inp), str(out), str(tmp_path / "sneak.meta.json"))
    assert _alias_target(tmp_path, RF.BINARY_NPZ_NAME).read_bytes() == _MARKER, (
        "a differently-named symlink smuggled a write into the accumulator")


# ── BREAK 1 (attack s126c): the two holes in the guard ─────────────────────────
# 1. an output name WITHOUT the .npz suffix: numpy appends it on the write side, so
#    the un-normalized name passed the B106 checks and wrote through the alias.
# 2. a path whose resolved target is under .s172_accumulator/ without using an alias
#    name at all (a symlink in another folder, or a fresh name inside current/).

@pytest.mark.parametrize("name", [RF.ALL_NPZ_NAME, RF.BINARY_NPZ_NAME])
def test_converter_refuses_alias_name_without_npz_suffix(tmp_path, name):
    """An alias name given WITHOUT '.npz' is refused: numpy would append the suffix
    and write through the symlink, so the guard normalizes before checking."""
    _make_root_with_aliases(tmp_path)
    inp = _write_input(tmp_path)
    out = tmp_path / name[:-4]                       # no .npz suffix
    with pytest.raises(RuntimeError, match="finalizer-owned"):
        _load(_CONVERTER_PATH, f"csb_b106_nosuffix_{name}").convert_json_to_npz(
            str(inp), str(out), str(tmp_path / "no_suffix.meta.json"))
    assert _alias_target(tmp_path, name).read_bytes() == _MARKER, (
        f"the unsuffixed {name[:-4]!r} wrote through the alias after numpy added .npz")
    assert not (tmp_path / "no_suffix.meta.json").exists()


def test_converter_refuses_symlink_in_another_folder(tmp_path):
    """A symlink in a DIFFERENT folder pointing at the certified member is refused:
    the alias-at-own-parent check cannot see it, only the accumulator-tree check can."""
    _make_root_with_aliases(tmp_path)
    inp = _write_input(tmp_path)
    (tmp_path / "sub").mkdir()
    out = tmp_path / "sub" / "foo.npz"
    os.symlink(f"../{RF.ACCUMULATOR_DIRNAME}/{RF.CURRENT_POINTER_NAME}/"
               f"{RF.BINARY_NPZ_NAME}", out)
    with pytest.raises(RuntimeError, match="finalizer-owned"):
        _load(_CONVERTER_PATH, "csb_b106_other_folder").convert_json_to_npz(
            str(inp), str(out), str(tmp_path / "sub" / "foo.meta.json"))
    assert _alias_target(tmp_path, RF.BINARY_NPZ_NAME).read_bytes() == _MARKER, (
        "a symlink in another folder smuggled a write into the certified generation")


def test_converter_refuses_fresh_name_inside_accumulator(tmp_path):
    """A NEW name inside .s172_accumulator/current/ is refused: it writes into the
    certified generation without using any alias name at all."""
    _make_root_with_aliases(tmp_path)
    inp = _write_input(tmp_path)
    out = _alias_target(tmp_path, "extra.npz")
    with pytest.raises(RuntimeError, match="finalizer-owned"):
        _load(_CONVERTER_PATH, "csb_b106_inside_acc").convert_json_to_npz(
            str(inp), str(out), str(tmp_path / "extra.meta.json"))
    assert not out.exists(), "a fresh name inside the accumulator was written"
    for name in (RF.ALL_NPZ_NAME, RF.BINARY_NPZ_NAME):
        assert _alias_target(tmp_path, name).read_bytes() == _MARKER


def test_guard_passes_non_alias_names(tmp_path):
    """Negative control: the guard itself must not over-block — neither a plain
    non-alias name nor the same name without the .npz suffix is finalizer-owned."""
    _make_root_with_aliases(tmp_path)
    mod = _load(_CONVERTER_PATH, "csb_b106_guard_ok")
    mod.assert_not_finalizer_alias(str(tmp_path / "other_survivors_binary.npz"))
    mod.assert_not_finalizer_alias(str(tmp_path / "other_survivors_binary"))
    mod.assert_not_finalizer_alias(str(tmp_path / "sub" / "elsewhere.npz"))


def test_converter_still_converts_non_alias_names(tmp_path):
    inp = _write_input(tmp_path, name="other_survivors.json")
    out = tmp_path / "other_survivors_binary.npz"
    meta = tmp_path / "other_survivors_binary.meta.json"
    _load(_CONVERTER_PATH, "csb_b106_ok").convert_json_to_npz(
        str(inp), str(out), str(meta))
    with np.load(out) as z:
        assert len(z.files) == 22, "the guard over-blocked a legitimate write"
    assert meta.is_file()


def test_converter_main_refuses_alias_name(tmp_path, monkeypatch):
    _make_root_with_aliases(tmp_path)
    inp = _write_input(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv",
                        ["convert_survivors_to_binary.py", inp.name])
    with pytest.raises(RuntimeError, match="finalizer-owned"):
        _load(_CONVERTER_PATH, "csb_b106_main").main()
    assert _alias_target(tmp_path, RF.BINARY_NPZ_NAME).read_bytes() == _MARKER


# ── the --config-file route (run_with_config) ─────────────────────────────────

def _drive_run_with_config(mod, root: Path, monkeypatch,
                           output_survivors="bidirectional_survivors.json") -> str:
    monkeypatch.chdir(root)
    (root / "optimal_window_config.json").write_text(json.dumps(
        {"window_size": 12, "offset": 0, "skip_min": 0, "skip_max": 16,
         "sessions": ["midday"], "test_both_modes": False}))
    try:
        mod.run_with_config(
            config_file="optimal_window_config.json",
            lottery_file="lottery.json",
            max_seeds=8, iterations=1,
            output_survivors=output_survivors)
    except RuntimeError as exc:
        if "finalizer-owned" in str(exc):
            return "refusal"
        return f"{type(exc).__name__}: {str(exc)[:100]}"
    except Exception as exc:                                # noqa: BLE001
        return f"{type(exc).__name__}: {str(exc)[:100]}"
    return "completed"


def test_run_with_config_refuses_before_any_work(tmp_path, monkeypatch):
    _make_root_with_aliases(tmp_path)
    mod = _load(_WO_PATH, "wo_b106_fixed")
    assert _drive_run_with_config(mod, tmp_path, monkeypatch) == "refusal"
    # nothing was written: no survivor JSONs, no train/holdout, no NPZ
    written = sorted(p.name for p in tmp_path.iterdir())
    assert written == [RF.ACCUMULATOR_DIRNAME, RF.ALL_NPZ_NAME,
                       RF.BINARY_NPZ_NAME, "optimal_window_config.json"], (
        f"the refusal came after writes: {written}")
    assert _alias_target(tmp_path, RF.BINARY_NPZ_NAME).read_bytes() == _MARKER


def test_run_with_config_still_passes_non_alias_name(tmp_path, monkeypatch):
    """Negative control: a non-owned output name is not refused by the guard.

    The drive proceeds past the guard and fails later (no fleet / no dataset),
    which is the pre-B106 behaviour for every run — the guard must not be what
    stops a legitimate output name.
    """
    _make_root_with_aliases(tmp_path)
    mod = _load(_WO_PATH, "wo_b106_non_alias")
    outcome = _drive_run_with_config(mod, tmp_path, monkeypatch,
                                     output_survivors="other_survivors.json")
    assert outcome != "refusal", (
        f"the guard refused a non-finalizer output name: {outcome}")


# ── strict mutants: the credited assertions must red on the injected defect ──

def _converter_mutant_source() -> str:
    src = _CONVERTER_PATH.read_text(encoding="utf-8")
    anchor = "    assert_not_finalizer_alias(output_file)"
    assert anchor in src, "converter guard anchor not found in the fixed source"
    return src.replace(anchor, "    pass  # MUTANT: guard call removed")


def test_mutant_converter_corrupts_the_generation(tmp_path):
    """Without the guard call the OLD corruption is observable again."""
    src = _converter_mutant_source()
    mpath = tmp_path / "mut" / "convert_survivors_to_binary.py"
    mpath.parent.mkdir()
    mpath.write_text(src)
    root = tmp_path / "root"
    root.mkdir()
    _make_root_with_aliases(root)
    inp = _write_input(root)
    mod = _load(mpath, "csb_b106_mutant")
    mod.convert_json_to_npz(
        str(inp), str(root / RF.BINARY_NPZ_NAME),
        str(root / f"{RF.BINARY_NPZ_NAME[:-4]}.meta.json"))
    assert _alias_target(root, RF.BINARY_NPZ_NAME).read_bytes() != _MARKER, (
        "the mutant did not corrupt the certified generation — the "
        "through-the-link assertion would be vacuous")


def test_mutant_converter_leaves_regular_file_in_clean_root(tmp_path):
    src = _converter_mutant_source()
    mpath = tmp_path / "mut" / "convert_survivors_to_binary.py"
    mpath.parent.mkdir()
    mpath.write_text(src)
    root = tmp_path / "root"
    root.mkdir()
    inp = _write_input(root)
    mod = _load(mpath, "csb_b106_mutant_clean")
    mod.convert_json_to_npz(
        str(inp), str(root / RF.BINARY_NPZ_NAME),
        str(root / f"{RF.BINARY_NPZ_NAME[:-4]}.meta.json"))
    assert (root / RF.BINARY_NPZ_NAME).is_file() and not os.path.islink(
        root / RF.BINARY_NPZ_NAME), (
        "the mutant did not leave the regular file that blocks finalize_run — "
        "the clean-root assertion would be vacuous")


def test_mutant_run_with_config_does_not_refuse(tmp_path, monkeypatch):
    """Without the guard call the --config-file route no longer refuses."""
    src = _WO_PATH.read_text(encoding="utf-8")
    anchor = "        _assert_not_finalizer_alias(_converter_output_npz)"
    assert anchor in src, "run_with_config guard anchor not found in the fixed source"
    mpath = tmp_path / "mut" / "window_optimizer.py"
    mpath.parent.mkdir()
    mpath.write_text(src.replace(anchor, "        pass  # MUTANT: guard removed"))
    root = tmp_path / "root"
    root.mkdir()
    _make_root_with_aliases(root)
    mod = _load(mpath, "wo_b106_mutant")
    assert _drive_run_with_config(mod, root, monkeypatch) != "refusal", (
        "the mutant still refused — the refusal does not come from the guard")


# ── BREAK 1 strict mutants: the credited assertions must red on the injected defect ──

_BREAK1_MUTANTS = {
    "suffix-not-normalized": (
        '    if not str(_path).endswith(".npz"):\n'
        '        _path = Path(str(_path) + ".npz")',
        '    if False:  # MUTANT: suffix normalization removed\n'
        '        _path = Path(str(_path) + ".npz")'),
    "accumulator-tree-not-checked": (
        '        if _p.name == _ACCUMULATOR_DIRNAME:',
        '        if False:  # MUTANT: accumulator-tree check removed'),
}


def _break1_mutant_source(kind) -> str:
    src = _CONVERTER_PATH.read_text(encoding="utf-8")
    old, new = _BREAK1_MUTANTS[kind]
    assert old in src, f"BREAK-1 mutant anchor not found in the fixed source: {kind}"
    return src.replace(old, new)


def _load_break1_mutant(tmp_path, kind):
    src = _break1_mutant_source(kind)
    mpath = tmp_path / "mut" / "convert_survivors_to_binary.py"
    mpath.parent.mkdir()
    mpath.write_text(src)
    return _load(mpath, f"csb_b106_break1_{kind}")


def test_mutant_suffix_writes_through_the_alias(tmp_path):
    """Without the suffix normalization the no-suffix alias name passes the guard and
    numpy appends .npz on the write side — the old corruption is observable again."""
    mod = _load_break1_mutant(tmp_path, "suffix-not-normalized")
    root = tmp_path / "root"
    root.mkdir()
    _make_root_with_aliases(root)
    inp = _write_input(root)
    try:
        mod.convert_json_to_npz(
            str(inp), str(root / RF.BINARY_NPZ_NAME[:-4]),
            str(root / "no_suffix.meta.json"))
    except FileNotFoundError:
        pass    # the unsuffixed stat path crashes AFTER the write; the write is the evidence
    assert _alias_target(root, RF.BINARY_NPZ_NAME).read_bytes() != _MARKER, (
        "the mutant did not write through the alias — the no-suffix assertion "
        "would be vacuous")


def test_mutant_accumulator_walk_corrupts_via_other_folder_symlink(tmp_path):
    """Without the accumulator-tree check the other-folder symlink writes through."""
    mod = _load_break1_mutant(tmp_path, "accumulator-tree-not-checked")
    root = tmp_path / "root"
    root.mkdir()
    _make_root_with_aliases(root)
    inp = _write_input(root)
    (root / "sub").mkdir()
    out = root / "sub" / "foo.npz"
    os.symlink(f"../{RF.ACCUMULATOR_DIRNAME}/{RF.CURRENT_POINTER_NAME}/"
               f"{RF.BINARY_NPZ_NAME}", out)
    mod.convert_json_to_npz(str(inp), str(out), str(root / "sub" / "foo.meta.json"))
    assert _alias_target(root, RF.BINARY_NPZ_NAME).read_bytes() != _MARKER, (
        "the mutant did not corrupt the generation through the other-folder symlink — "
        "the assertion would be vacuous")


def test_mutant_accumulator_walk_writes_fresh_name_inside(tmp_path):
    """Without the accumulator-tree check a fresh name inside current/ is written."""
    mod = _load_break1_mutant(tmp_path, "accumulator-tree-not-checked")
    root = tmp_path / "root"
    root.mkdir()
    _make_root_with_aliases(root)
    inp = _write_input(root)
    out = _alias_target(root, "extra.npz")
    mod.convert_json_to_npz(str(inp), str(out), str(root / "extra.meta.json"))
    assert out.exists(), (
        "the mutant did not write the fresh name into the accumulator — the "
        "inside-accumulator assertion would be vacuous")
