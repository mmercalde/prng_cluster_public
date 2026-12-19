"""Behavioral tests for the B153 CLI, using isolated fixture trees."""

import json
import os
from pathlib import Path
import runpy
import subprocess
import sys

import pytest


SELECTOR = Path(__file__).resolve().parents[1] / "scripts" / "proof_select.py"
CORE = "docs/PROOF_CORE_LIST.md"
CORE_TABLE = """# Fresh-copy proof

The first cell of each row names the suite.

| Suite | Guards | Time |
|---|---|---|
| `tests/test_zeta.py` | `fixture` | 2 s |
| `scripts/todo_landing_check.py` | fixture | 1 s |
| `tests/test_zeta.py` | duplicate | 1 s |
"""


def write(root, path, text=""):
    destination = root / path
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(text, encoding="utf-8")


@pytest.fixture
def tree(tmp_path):
    write(tmp_path, CORE, CORE_TABLE)
    write(tmp_path, "tests/test_zeta.py")
    write(tmp_path, "scripts/todo_landing_check.py")
    return tmp_path


def invoke(tree, *args):
    return subprocess.run(
        [sys.executable, "-I", "-B", str(SELECTOR), *args],
        cwd=tree, capture_output=True, text=True, check=False,
    )


def answer(tree, *args):
    result = invoke(tree, "--json", *args)
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert not result.stderr
    return json.loads(result.stdout)


@pytest.mark.parametrize(("path", "reason"), [
    ("utils/dataset_histories.py", "hub utils/dataset_histories.py"),
    ("window_optimizer_variant.py", "hub window_optimizer*.py"),
    ("miner/range_miner_coordinator.py", "hub miner/range_miner_coordinator.py"),
    ("agents/watcher_loop.py", "hub agents/watcher_loop.py"),
    ("agents/watcher_agent.py", "hub agents/watcher_agent.py"),
    ("scripts_coordinator.py", "hub scripts_coordinator.py"),
    ("run_step3_full_scoring.sh", "hub run_step3_full_scoring.sh"),
    ("pool_contract.py", "shared path pool_contract.py"),
    ("agents/walk_forward_gate_fixture.py", "shared path agents/walk_forward_gate*.py"),
    ("miner/nested/fixture.json", "shared path miner/"),
    ("agent_manifests/nested/fixture.json", "shared path agent_manifests/"),
])
def test_hub_and_shared_forms(tree, path, reason):
    # Policy is applied even for a removal, where the file is already absent.
    (tree / CORE).unlink()
    write(tree, "delete.diff", f"--- a/{path}\n+++ /dev/null\n")
    result = answer(tree, "--from-diff", "delete.diff")
    assert result["mode"] == "FULL"
    assert f"{path}: {reason}" in result["reasons"]


def test_every_touched_hub_match_is_reported(tree):
    write(tree, "agent_manifests/a.json")
    write(tree, "utils/dataset_histories.py")
    result = answer(tree, "agent_manifests/a.json", "utils/dataset_histories.py")
    assert result["reasons"] == [
        "agent_manifests/a.json: shared path agent_manifests/",
        "utils/dataset_histories.py: hub utils/dataset_histories.py",
    ]


def test_hub_patterns_are_anchored(tree):
    for path in ("miner_extra/node.py", "other/pool_contract.py"):
        write(tree, path)
        assert answer(tree, path)["mode"] == "NARROW"


def test_broad_rule_and_reverse_transitive_selection(tree):
    write(tree, "fixture_blue.py", """if True:
    import fixture_flag
class Fixture:
    def load(self):
        try:
            from fixture_pkg import middle
        except ImportError:
            pass
""")
    write(tree, "fixture_flag.py")
    write(tree, "fixture_pkg/__init__.py")
    write(tree, "fixture_pkg/middle.py", "from . import leaf")
    write(tree, "fixture_pkg/leaf.py")
    write(tree, "fixture_step.py", "import fixture_pkg.leaf")
    write(tree, "fixture_adapter.py", "import fixture_step")
    write(tree, "tests/sub/test_reverse.py", "import fixture_adapter")
    write(tree, "tests/test_direct.py", "import fixture_blue")
    write(tree, "tests/test_irrelevant.py", "import math")
    result = answer(tree, "fixture_blue.py")
    assert result["mode"] == "NARROW"
    assert result["closure"] == [
        "fixture_blue.py", "fixture_flag.py", "fixture_pkg/__init__.py",
        "fixture_pkg/leaf.py", "fixture_pkg/middle.py",
    ]
    assert result["tests"] == ["tests/sub/test_reverse.py", "tests/test_direct.py"]


def test_relative_parent_and_namespace_imports(tree):
    write(tree, "fixture_ns/nested/change.py", "from .. import sibling")
    write(tree, "fixture_ns/sibling.py", "from .nested import change")
    write(tree, "tests/fixture_helper.py", "from fixture_ns import sibling")
    write(tree, "tests/relative_test.py", "from .fixture_helper import name")
    result = answer(tree, "fixture_ns/nested/change.py")
    assert result["closure"] == ["fixture_ns/nested/change.py", "fixture_ns/sibling.py"]
    assert result["tests"] == ["tests/relative_test.py"]


def test_dotted_and_from_imports_resolve_module_members(tree):
    write(tree, "fixture_pkg/__init__.py")
    write(tree, "fixture_pkg/branch/__init__.py")
    write(tree, "fixture_pkg/branch/leaf.py")
    write(tree, "tests/test_dotted.py", "import fixture_pkg.branch.leaf")
    write(tree, "tests/test_member.py", "from fixture_pkg.branch import leaf")
    result = answer(tree, "fixture_pkg/branch/leaf.py")
    assert result["closure"] == ["fixture_pkg/branch/leaf.py"]
    assert result["tests"] == ["tests/test_dotted.py", "tests/test_member.py"]


def test_type_checking_guard_keeps_static_import(tree):
    write(tree, "lib/target.py")
    write(tree, "tests/test_probe.py", "from typing import TYPE_CHECKING\n"
          "if TYPE_CHECKING:\n    from lib import target\n")
    result = answer(tree, "lib/target.py")
    assert result["mode"] == "NARROW"
    assert result["tests"] == ["tests/test_probe.py"]


@pytest.mark.parametrize("library", [
    pytest.param("import numpy as np\nfrom pathlib import Path", id="external"),
    pytest.param("from __future__ import annotations\nimport json.decoder\n"
                 "from math import sqrt\nx = sqrt(4)", id="allow-listed"),
])
def test_known_external_modules_and_local_package_attributes(tree, library):
    write(tree, "fixture_entry.py", f"{library}\nfrom fixture_api import function\nfunction()\n")
    write(tree, "fixture_api/__init__.py", "def function(): pass")
    result = answer(tree, "fixture_entry.py")
    if "numpy" in library:
        assert result["mode"] == "FULL"
        assert "fixture_entry.py:1: unmapped import numpy" in result["reasons"]
    else:
        assert result["mode"] == "NARROW"
        assert result["closure"] == ["fixture_api/__init__.py", "fixture_entry.py"]


@pytest.mark.parametrize(("preamble", "call", "construct"), [
    ("import importlib", "importlib.import_module('fixture_change')", "importlib.import_module"),
    ("import importlib as il", "il.import_module('fixture_change')", "importlib.import_module"),
    ("from importlib import import_module as load", "load('fixture_change')", "importlib.import_module"),
    ("import importlib\nload = importlib.import_module", "load('fixture_change')", "importlib.import_module"),
    ("import importlib", "getattr(importlib, 'import_module')('fixture_change')", "importlib.import_module"),
    ("import importlib", "getattr(importlib, operation)('fixture_change')", "unresolved getattr"),
    ("", "__import__('fixture_change')", "builtins.__import__"),
    ("", "__builtins__['__import__']('fixture_change')", "builtins.__import__"),
    ("import builtins as bi", "bi.__import__('fixture_change')", "builtins.__import__"),
    ("", "exec(text)", "builtins.exec"),
    ("from builtins import eval as use", "use(text)", "builtins.eval"),
    ("import runpy", "runpy.run_module('fixture_change')", "runpy.run_module"),
    ("from runpy import run_path as launch", "launch('fixture_change.py')", "runpy.run_path"),
    ("import subprocess as sp", "sp.run(['python3', 'fixture_change.py'])", "subprocess.run"),
    ("from subprocess import check_call", "check_call(['python', '-m', 'fixture_change'])",
     "subprocess.check_call"),
    ("import subprocess, sys", "subprocess.Popen([sys.executable, '-m', 'fixture_change'])",
     "subprocess.Popen"),
    ("from subprocess import run", "run(args=argv)", "unresolved command"),
    ("import os", "os.system('python ./fixture_change.py')", "os.system"),
    ("from os import system as run", "run('python3 -m fixture_change')", "os.system"),
    ("from pathlib import Path", "Path('fixtures/launch.sh').read_text()", "shell script reference"),
    ("import subprocess", "subprocess.run(['fixtures/launch.sh'])", "subprocess.run"),
])
def test_dynamic_or_shell_construct_in_unselected_test(tree, preamble, call, construct):
    write(tree, "fixture_change.py")
    source = f"{preamble}\n\ndef nested():\n    {call}\n"
    write(tree, "tests/test_planted.py", source)
    result = answer(tree, "fixture_change.py")
    assert result["mode"] == "FULL"
    assert f"tests/test_planted.py:{len(preamble.splitlines()) + 3 if preamble else 4}:" in result["reasons"][0]
    assert construct in result["reasons"][0]


def test_dynamic_in_test_dependency(tree):
    write(tree, "fixture_change.py")
    write(tree, "fixture_helper.py", "import importlib\nimportlib.import_module(target)")
    write(tree, "tests/test_probe.py", "import fixture_helper")
    result = answer(tree, "fixture_change.py")
    assert result["reasons"] == ["fixture_helper.py:2: dynamic call importlib.import_module"]


def test_reexported_dynamic_loader_is_unresolved(tree):
    write(tree, "fixture_change.py")
    write(tree, "fixture_helper.py", "from importlib import import_module as load")
    write(tree, "tests/test_probe.py", "from fixture_helper import load\nload(module_name)")
    assert answer(tree, "fixture_change.py")["reasons"] == [
        "fixture_helper.py:1: unresolved use of dynamic loader importlib.import_module"
    ]


def test_dynamic_in_touched_dependency(tree):
    write(tree, "fixture_change.py", "import fixture_helper")
    write(tree, "fixture_helper.py", "\nexec(text)")
    result = answer(tree, "fixture_change.py")
    assert result["reasons"] == ["fixture_helper.py:2: dynamic call builtins.exec"]


def test_unshared_touched_shell(tree):
    write(tree, "fixture_launch.sh")
    result = answer(tree, "fixture_launch.sh")
    assert result["mode"] == "FULL"
    assert result["reasons"] == ["fixture_launch.sh:1: touched shell script"]


@pytest.mark.parametrize("statement", [
    "import fixture_unmapped",
    "from fixture_unmapped import module",
    "import fixture_ns",
    "import fixture_ns.missing",
    "from fixture_ns import missing",
    "from ... import escaped",
])
def test_unmapped_import(tree, statement):
    write(tree, "fixture_ns/placeholder.py")
    write(tree, "fixture_ns/change.py", f"\n{statement}\n")
    result = answer(tree, "fixture_ns/change.py")
    assert result["mode"] == "FULL"
    assert result["reasons"][0].startswith("fixture_ns/change.py:2:")
    assert "import" in result["reasons"][0]


def test_non_python_uses_owner_rule_and_core(tree):
    write(tree, "fixtures/spec.json")
    write(tree, "docs/nested/spec.md")
    write(tree, "tests/test_beta.py", 'load("fixtures/spec.json")\nload("docs/nested/spec.md")')
    write(tree, "tests/test_other.py", "import fixture_unmapped")
    result = answer(tree, "fixtures/spec.json")
    assert result["mode"] == "FULL"
    assert result["reasons"] == ["fixtures/spec.json: touched non-Python file"]
    result = answer(tree, "docs/nested/spec.md")
    assert result["mode"] == "NARROW"
    assert result["closure"] == result["tests"] == []
    assert result["core"] == result["run"] == ["scripts/todo_landing_check.py", "tests/test_zeta.py"]
    plain = invoke(tree, "docs/nested/spec.md")
    assert plain.returncode == 0
    assert plain.stdout.startswith("NARROW\n")
    assert "tests/test_beta.py" not in plain.stdout


def test_stable_order_and_touched_suite(tree):
    write(tree, "tests/test_beta.py", "import fixture_z")
    write(tree, "fixture_z.py")
    result = invoke(tree, "--json", "tests/test_beta.py", "fixture_z.py", "fixture_z.py")
    reverse = invoke(tree, "--json", "fixture_z.py", "tests/test_beta.py")
    assert result.returncode == reverse.returncode == 0
    assert result.stdout == reverse.stdout
    data = json.loads(result.stdout)
    assert data["mode"] == "NARROW"
    assert data["touched"] == data["closure"] == ["fixture_z.py", "tests/test_beta.py"]
    assert data["tests"] == ["tests/test_beta.py"]


def test_from_diff_reads_add_delete_rename_and_mode_only_paths(tree):
    for path in ("docs/té st.md", "docs/after.md", "docs/mode b/file.md"):
        write(tree, path)
    write(tree, "tree.diff", r'''diff --git "a/docs/t\303\251 st.md" "b/docs/t\303\251 st.md"
new file mode 100644
--- /dev/null
+++ "b/docs/t\303\251 st.md"
@@ -0,0 +1 @@
+added
diff --git a/docs/old.md b/docs/old.md
deleted file mode 100644
--- a/docs/old.md
+++ /dev/null
@@ -1 +0,0 @@
-old
diff --git a/docs/before.md b/docs/after.md
similarity index 100%
rename from docs/before.md
rename to docs/after.md
diff --git a/docs/mode b/file.md b/docs/mode b/file.md
old mode 100644
new mode 100755
''')
    result = answer(tree, "--from-diff", "tree.diff")
    assert result["mode"] == "NARROW"
    assert result["touched"] == [
        "docs/after.md", "docs/before.md", "docs/mode b/file.md", "docs/old.md", "docs/té st.md",
    ]


def test_from_plain_diff_ignores_header_like_hunk_content(tree):
    write(tree, "docs/fixture.md")
    write(tree, "docs/next.md")
    write(tree, "tree.diff", """--- docs/fixture.md
+++ docs/fixture.md
@@ -1 +1 @@
--- a/miner/fake.py
+++ b/miner/fake.py
--- docs/next.md
+++ docs/next.md
@@ -1 +1 @@
-a
+b
""")
    result = answer(tree, "--from-diff", "tree.diff")
    assert result["mode"] == "NARROW"
    assert result["touched"] == ["docs/fixture.md", "docs/next.md"]


def git(tree, *args):
    return subprocess.run(
        ["git", *args], cwd=tree, capture_output=True, check=True,
        env={**os.environ, "GIT_CONFIG_NOSYSTEM": "1",
             "GIT_CONFIG_GLOBAL": str(tree / "git-global-config")},
    ).stdout


def git_baseline(tree):
    git(tree, "init", "--quiet", "--template=")
    git(tree, "add", "--", ".")
    return git(tree, "write-tree").decode().strip()


def test_from_git_uses_working_tree_and_nul_delimited_paths(tree):
    baseline = git_baseline(tree)
    path = "docs/fixture name\nnext.md"
    write(tree, path, "staged")
    git(tree, "add", "--", path)
    write(tree, path, "working tree")
    assert answer(tree, "--from-git", baseline)["touched"] == [path]
    index_tree = git(tree, "write-tree").decode().strip()
    assert answer(tree, "--from-git", index_tree)["touched"] == [path]


@pytest.mark.parametrize("args", [
    (), ("../outside.py",), ("/outside.py",), ("--from-diff",),
    ("--from-git", "HEAD", "fixture.py"),
    ("--from-git", "HEAD", "--from-diff", "fixture.diff"),
])
def test_usage_error(tree, args):
    result = invoke(tree, *args)
    assert result.returncode == 2
    assert "usage:" in result.stderr
    assert not result.stdout


@pytest.mark.parametrize("diff", [
    pytest.param("no diff here\n", id="non-diff"),
    pytest.param("--- docs/fixture.md\n+++ docs/fixture.md\n@@ -1 +1 @@\n-before\n",
                 id="truncated-hunk"),
    pytest.param("--- a/../outside.md\n+++ b/../outside.md\n", id="escaping-path"),
])
def test_invalid_diff_is_input_error(tree, diff):
    write(tree, "docs/fixture.md")
    write(tree, "invalid.diff", diff)
    result = invoke(tree, "--from-diff", "invalid.diff")
    assert result.returncode == 3
    assert "invalid.diff:" in result.stderr
    assert "usage:" not in result.stderr
    assert not result.stdout


def test_help_prints_usage_without_reporting_success(tree):
    result = invoke(tree, "--help")
    assert result.returncode == 2
    assert result.stdout.startswith("usage:")


@pytest.mark.parametrize("args", [("docs/fixture.md",), ("--from-diff", "missing.diff"),
                                  ("--from-git", "HEAD")])
def test_cannot_read_tree(tree, args):
    (tree / CORE).unlink()
    write(tree, "docs/fixture.md")
    result = invoke(tree, *args)
    assert result.returncode == 3
    assert result.stderr
    assert not result.stdout


def test_missing_and_unparseable_python_require_full(tree):
    write(tree, "delete.diff", "--- a/fixture_removed.py\n+++ /dev/null\n")
    assert answer(tree, "--from-diff", "delete.diff")["reasons"] == [
        "fixture_removed.py:1: Python source is missing from the working tree"
    ]
    write(tree, "fixture_broken.py", "\ndef invalid(")
    assert answer(tree, "fixture_broken.py")["reasons"] == [
        "fixture_broken.py:2: cannot parse Python"
    ]


def test_never_executes_fixture_sources(tree):
    poison = 'raise RuntimeError("analyzed source was executed")'
    write(tree, "fixture_change.py", poison)
    write(tree, "tests/test_check.py", f"import fixture_change\n{poison}")
    assert answer(tree, "fixture_change.py")["tests"] == ["tests/test_check.py"]


DYNAMIC_PROBES = [
    pytest.param("import pkgutil\npkgutil.resolve_name('lib.target:fn')", id="D07"),
    pytest.param("import importlib.util as u\nu.module_from_spec(u.find_spec('lib.target'))", id="D08"),
    pytest.param("from importlib.machinery import PathFinder\nPathFinder.find_spec('lib.target')",
                 id="D09"),
    pytest.param("import importlib\nimportlib.__import__('lib.target')", id="D10"),
    pytest.param("import os, sys\nos.execv(sys.executable, [sys.executable, 'lib/target.py'])",
                 id="D13"),
    pytest.param("from os import spawnv\nspawnv(0, '/bin/tool', ['tool', 'lib/target.py'])", id="D14"),
    pytest.param("import os as proc\nproc.posix_spawn('/bin/tool', ['tool', 'lib/target.py'], {})",
                 id="D15"),
    pytest.param("from asyncio import create_subprocess_exec as start\nstart('tool', 'lib/target.py')",
                 id="D16"),
    pytest.param("import importlib\nloader, _ = importlib, 0\nloader.import_module(name)", id="D22"),
    pytest.param("import importlib\ndef load(name, loader=importlib):\n    loader.import_module(name)",
                 id="D23"),
    pytest.param("import sys\nsys.modules['importlib'].import_module(name)", id="D24"),
    pytest.param("import builtins\nvars(builtins)['__import__'](name)", id="D25"),
    pytest.param("import builtins\nbuiltins.__dict__.get('__import__')(name)", id="D26"),
    pytest.param("import pytest\npytest.importorskip('lib.target')", id="D29"),
    pytest.param("from unittest import mock\nmock.patch('lib.target.fn')", id="D30"),
    pytest.param("def test_use(monkeypatch):\n    monkeypatch.setattr('lib.target.fn', fn)", id="D31"),
    pytest.param("import functools, subprocess\nfunctools.partial(subprocess.run, ['tool'])", id="D32"),
    pytest.param("from subprocess import run\nuse(run)", id="D33"),
    pytest.param("import code\ncode.InteractiveInterpreter().runsource('import lib.target')", id="D34"),
    pytest.param("from importlib.resources import files\nfiles('lib')", id="D40"),
    pytest.param("import zipimport\nzipimport.zipimporter(target).load_module(name)", id="D41"),
]


def check_dynamic_probe(tree, source, placement):
    write(tree, "lib/__init__.py")
    write(tree, "lib/target.py")
    if placement == "dependency":
        write(tree, "tests/test_probe.py", "from lib import middle")
        path = "lib/middle.py"
    else:
        path = "tests/test_probe.py"
    write(tree, path, source)
    touched = "lib/__init__.py" if "importlib.resources" in source else "lib/target.py"
    result = answer(tree, touched)
    assert result["mode"] == "FULL"
    witness, line, _ = result["reasons"][0].split(":", 2)
    assert witness == path
    assert 1 <= int(line) <= len(source.splitlines())


@pytest.mark.parametrize("source", DYNAMIC_PROBES)
def test_attack_dynamic_reference(tree, source):
    check_dynamic_probe(tree, source, "test")


@pytest.mark.parametrize("source", [
    pytest.param(case.values[0], id=f"{case.id}m") for case in DYNAMIC_PROBES
    if case.id in {"D07", "D08", "D10", "D13", "D16", "D29", "D30", "D32"}
])
def test_attack_dynamic_reference_in_dependency(tree, source):
    check_dynamic_probe(tree, source, "dependency")


@pytest.mark.parametrize("indirect", [pytest.param(False, id="D39"), pytest.param(True, id="D39m")])
def test_attack_reexported_module_object(tree, indirect):
    write(tree, "lib/target.py")
    write(tree, "helpers.py", "import importlib")
    consumer = "import helpers\nhelpers.importlib.import_module(name)"
    if indirect:
        write(tree, "lib/middle.py", consumer)
        consumer = "from lib import middle"
    write(tree, "tests/test_probe.py", consumer)
    assert answer(tree, "lib/target.py")["reasons"] == [
        "helpers.py:1: unresolved use of dynamic loader importlib",
    ]


@pytest.mark.parametrize("source", [
    "from unittest.mock import patch as change\nchange.object('lib.target', 'fn')",
    "import pytest as pt\npt.importorskip(module=target)",
    "def test_use(mocker):\n    mocker.patch.object('lib.target', 'fn')",
    "def test_use(monkeypatch):\n    alias = monkeypatch\n    alias.delattr(target)",
    "def test_use(monkeypatch):\n    patch = monkeypatch.setattr\n    patch('lib.target.fn', fn)",
])
def test_unresolved_string_api_targets(tree, source):
    check_dynamic_probe(tree, source, "test")


def test_monkeypatch_string_target_explains_full(tree):
    write(tree, "lib/target.py")
    write(tree, "tests/test_probe.py", "def test_use(monkeypatch):\n"
          "    monkeypatch.setattr('lib.target.fn', replacement)\n")
    assert answer(tree, "lib/target.py")["reasons"] == [
        "tests/test_probe.py:2: unresolved import through setattr target",
    ]


@pytest.mark.parametrize("argv", [
    pytest.param("['./extensionless']", id="D19"),
    pytest.param("['make', 'check']", id="D20"),
    pytest.param("['pytest', '-k', 'check']", id="D21"),
])
def test_unknown_process_program(tree, argv):
    write(tree, "lib/target.py")
    write(tree, "tests/test_probe.py", f"import subprocess\nsubprocess.run({argv})")
    reasons = answer(tree, "lib/target.py")["reasons"]
    assert reasons[0].startswith("tests/test_probe.py:2: subprocess.run with unresolved program")


@pytest.mark.parametrize("path, source", [
    pytest.param("lib/conf.json", "from lib import reader", id="N01"),
    pytest.param("data/conf.json", "path = 'data/' + 'conf.json'", id="N02"),
    pytest.param("pytest.ini", "", id="N03"),
    pytest.param("README.md", "", id="root-markdown"),
    pytest.param("docs/spec.rst", "", id="docs-non-markdown"),
])
def test_attack_non_python_files_require_full(tree, path, source):
    write(tree, path)
    write(tree, "lib/reader.py", "from pathlib import Path\nPath(__file__).parent / 'conf.json'")
    write(tree, "tests/test_read.py", source)
    result = answer(tree, path)
    assert result["mode"] == "FULL"
    assert result["reasons"] == [f"{path}: touched non-Python file"]


def test_master_list_uses_core_only(tree):
    path = "docs/TODO_CONSOLIDATED.md"
    write(tree, path)
    write(tree, "tests/test_probe.py", f"import unmapped\nread({path!r})")
    result = answer(tree, path)
    assert result["mode"] == "NARROW"
    assert result["tests"] == result["closure"] == []
    assert result["run"] == result["core"]


@pytest.mark.parametrize("location", [
    pytest.param("tests/conftest.py", id="I14"),
    pytest.param("tests/nested/conftest.py", id="nested"),
    pytest.param("conftest.py", id="root"),
])
def test_attack_conftest_is_in_test_closure(tree, location):
    write(tree, "lib/target.py")
    write(tree, location, "from lib import target")
    write(tree, "tests/nested/deep/test_fixture.py")
    write(tree, "tests/sibling/test_fixture.py")
    result = answer(tree, "lib/target.py")
    assert result["mode"] == "NARROW"
    expected = ["tests/nested/deep/test_fixture.py"]
    if location != "tests/nested/conftest.py":
        expected.extend(("tests/sibling/test_fixture.py", "tests/test_zeta.py"))
    assert result["tests"] == expected


@pytest.mark.parametrize("path", [
    pytest.param("tests/conftest.py", id="I17"),
    pytest.param("tests/nested/conftest.py", id="nested"),
    pytest.param("conftest.py", id="root"),
])
def test_attack_touched_conftest_requires_full(tree, path):
    write(tree, path, "import pytest\n@pytest.fixture(autouse=True)\ndef fixture(): pass")
    result = answer(tree, path)
    assert result["mode"] == "FULL"
    assert result["reasons"] == [f"{path}:1: touched pytest conftest"]


@pytest.mark.parametrize("registration", [
    pytest.param("declaration", id="I15"),
    pytest.param("command-line", id="dash-p"),
    pytest.param("config", id="ini-addopts"),
    pytest.param("environment", id="env-addopts"),
    pytest.param("env-list", id="env-plugins"),
])
def test_attack_pytest_plugin_closure(tree, monkeypatch, registration):
    write(tree, "lib/target.py", "from lib import dependency")
    write(tree, "lib/dependency.py")
    write(tree, "tests/test_probe.py")
    args = []
    expected = ["tests/test_probe.py", "tests/test_zeta.py"]
    if registration == "declaration":
        write(tree, "tests/test_probe.py", "pytest_plugins = ['lib.target']")
    elif registration == "command-line":
        args = ["-p", "lib.target"]
    elif registration == "config":
        # The ini pythonpath permits a short name for a plugin outside the root.
        write(tree, "pytest.ini", "[pytest]\npythonpath = lib\naddopts = -ptarget\n")
    elif registration == "environment":
        monkeypatch.setenv("PYTEST_ADDOPTS", "-p lib.target")
    else:
        monkeypatch.setenv("PYTEST_PLUGINS", "lib.target")
    result = answer(tree, *args, "lib/target.py")
    assert result["mode"] == "FULL"
    assert result["reasons"] == ["lib/target.py:1: touched pytest plugin"]
    assert answer(tree, *args, "lib/dependency.py")["tests"] == expected


def test_unresolved_pytest_plugins_require_full(tree):
    write(tree, "lib/target.py")
    write(tree, "tests/nested/conftest.py", "pytest_plugins = compute_plugins()")
    write(tree, "tests/nested/test_probe.py")
    assert answer(tree, "lib/target.py")["reasons"] == [
        "tests/nested/conftest.py:1: unresolved pytest_plugins declaration",
    ]


def test_unreadable_pytest_toml_requires_full(tree, monkeypatch):
    write(tree, "lib/target.py")
    write(tree, "pyproject.toml", "[tool.pytest.ini_options]\naddopts = '-p lib.target'\n")
    monkeypatch.chdir(tree)
    # Model Python 3.10's missing stdlib TOML reader on any running interpreter.
    monkeypatch.setitem(sys.modules, "tomllib", None)
    selector = runpy.run_path(str(SELECTOR))
    repository = selector["Repository"](tree)
    result = selector["select"](repository, ["lib/target.py"], [])
    assert result["mode"] == "FULL"
    assert result["reasons"] == ["pyproject.toml:1: cannot read pytest TOML configuration"]


@pytest.mark.parametrize("option", ["-c alt.ini", "-o pythonpath=lib", "@pytest.args",
                                    "-calt.ini", "-opythonpath=lib", "--override-ini=x=y"])
def test_opaque_pytest_options_require_full(tree, monkeypatch, option):
    write(tree, "lib/target.py")
    monkeypatch.setenv("PYTEST_ADDOPTS", option)
    result = answer(tree, "lib/target.py")
    assert result["mode"] == "FULL"
    assert result["reasons"] == [f"PYTEST_ADDOPTS:1: unresolved pytest option {option.split()[0]!r}"]


@pytest.mark.parametrize("header, old, new, path, end", [
    pytest.param("diff --git a/watcher_policies.json b/watcher_policies.json",
                 "a/watcher_policies.json", "b/watcher_policies.json",
                 "watcher_policies.json", "\r\n", id="F01"),
    pytest.param("diff --git i/watcher_policies.json w/watcher_policies.json",
                 "i/watcher_policies.json", "w/watcher_policies.json",
                 "watcher_policies.json", "\n", id="F02"),
    pytest.param("diff -ru old/agent_manifests/a.json new/agent_manifests/a.json",
                 "old/agent_manifests/a.json", "new/agent_manifests/a.json",
                 "agent_manifests/a.json", "\n", id="F03"),
    pytest.param("diff --git c/watcher_policies.json o/watcher_policies.json",
                 "c/watcher_policies.json", "o/watcher_policies.json",
                 "watcher_policies.json", "\n", id="c-o"),
])
def test_attack_diff_path_normalization(tree, header, old, new, path, end):
    write(tree, path)
    diff = end.join([header, f"--- {old}", f"+++ {new}", "@@ -1 +1 @@", "-old", "+new", ""])
    (tree / "proof.diff").write_bytes(diff.encode())
    result = answer(tree, "--from-diff", "proof.diff")
    assert result["touched"] == [path]
    assert result["mode"] == "FULL"
    assert any("shared path" in reason for reason in result["reasons"])


def test_mnemonic_binary_and_combined_diff_paths(tree):
    write(tree, "watcher_policies.json")
    write(tree, "docs/combined.md")
    write(tree, "proof.diff", """diff --git i/watcher_policies.json w/watcher_policies.json
Binary files i/watcher_policies.json and w/watcher_policies.json differ
diff --cc docs/combined.md
--- a/docs/combined.md
+++ b/docs/combined.md
@@@ -1 -1 +1 @@@
- first
 -second
++third
""")
    result = answer(tree, "--from-diff", "proof.diff")
    assert result["mode"] == "FULL"
    assert result["touched"] == ["docs/combined.md", "watcher_policies.json"]


def test_recursive_diff_reports_directory_entries(tree):
    write(tree, "agents/walk_forward_gate_new.py")
    write(tree, "proof.diff", """Only in old/docs: removed.md
Only in new/agents: walk_forward_gate_new.py
""")
    result = answer(tree, "--from-diff", "proof.diff")
    assert result["mode"] == "FULL"
    assert result["touched"] == ["agents/walk_forward_gate_new.py", "docs/removed.md"]


def test_plain_diff_counts_old_path_on_delete(tree):
    write(tree, "proof.diff", "--- docs/removed.md\n+++ /dev/null\n@@ -1 +0,0 @@\n-old\n")
    result = answer(tree, "--from-diff", "proof.diff")
    assert result["mode"] == "NARROW"
    assert result["touched"] == ["docs/removed.md"]


@pytest.mark.parametrize("path", [
    pytest.param("w/watcher_policies.json", id="N07"),
    pytest.param("does/not/exist.json", id="missing-data"),
    pytest.param("docs/missing.md", id="missing-doc"),
    pytest.param("lib/missing.py", id="missing-python"),
])
def test_attack_missing_paths_are_refused(tree, path):
    direct = invoke(tree, path)
    write(tree, "proof.diff", f"--- a/{path}\n+++ b/{path}\n")
    from_diff = invoke(tree, "--from-diff", "proof.diff")
    for result in (direct, from_diff):
        assert result.returncode == 3
        assert path in result.stderr
        assert not result.stdout


def test_git_includes_untracked_and_excludes_ignored(tree):
    write(tree, ".gitignore", "/ignored.py\n")
    baseline = git_baseline(tree)
    write(tree, "lib/new_untracked.py")
    write(tree, "ignored.py")
    write(tree, "tests/test_probe.py", "from lib import new_untracked")
    result = answer(tree, "--from-git", baseline)
    assert result["mode"] == "NARROW"
    assert result["touched"] == ["lib/new_untracked.py", "tests/test_probe.py"]
    assert result["tests"] == ["tests/test_probe.py"]


def test_git_accepts_a_deleted_path(tree):
    write(tree, "docs/old.md")
    baseline = git_baseline(tree)
    (tree / "docs/old.md").unlink()
    result = answer(tree, "--from-git", baseline)
    assert result["mode"] == "NARROW"
    assert result["touched"] == ["docs/old.md"]


@pytest.mark.parametrize("flags", [
    ("assume-unchanged",), ("skip-worktree",), ("assume-unchanged", "skip-worktree"),
], ids=["assume-unchanged", "skip-worktree", "both"])
def test_git_hidden_index_flags_require_full(tree, flags):
    path = "lib/a.py"
    write(tree, path, "version = 1\n")
    write(tree, "tests/test_a.py", "from lib import a\n")
    baseline = git_baseline(tree)
    write(tree, path, "version = 2\n")
    assert answer(tree, "--from-git", baseline)["tests"] == ["tests/test_a.py"]
    for flag in flags:
        git(tree, "update-index", f"--{flag}", "--", path)
    result = answer(tree, "--from-git", baseline)
    assert result["mode"] == "FULL"
    assert result["reasons"] == [f"{path}: Git index flags: {', '.join(flags)}"]


def test_git_flags_alone_require_full_and_preserve_filename(tree):
    path = "docs/fixture name\nnext.md"
    write(tree, path)
    baseline = git_baseline(tree)
    git(tree, "update-index", "--skip-worktree", "--", path)
    result = answer(tree, "--from-git", baseline)
    assert result["touched"] == []
    assert result["reasons"] == [f"{path}: Git index flags: skip-worktree"]


@pytest.mark.parametrize("cell", [
    "`python3 scripts/x.py --self-test`", "`tests/test_missing.py`", "`tests/utility.py`",
    "`tests/test_directory.py`", "`../tests/test_outside.py`", "tests/test_zeta.py",
])
def test_core_list_rejects_invalid_row(tree, cell):
    write(tree, "tests/utility.py")
    (tree / "tests/test_directory.py").mkdir()
    write(tree, "docs/fixture.md")
    write(tree, CORE, f"{CORE_TABLE}| {cell} | fixture | 1 s |\n")
    result = invoke(tree, "docs/fixture.md")
    assert result.returncode == 3
    assert f"{CORE}:{len(CORE_TABLE.splitlines()) + 1}" in result.stderr
    assert cell in result.stderr
    assert not result.stdout


def test_invalid_core_row_is_refused_for_full_proof(tree):
    write(tree, CORE, f"{CORE_TABLE}| `tests/test_missing.py` | missing | 1 s |\n")
    write(tree, "fixture.json")
    result = invoke(tree, "fixture.json")
    assert result.returncode == 3
    assert "tests/test_missing.py" in result.stderr
    assert not result.stdout


@pytest.mark.parametrize("path, reason", [
    ("modules/window_optimizer.py", "hub basename window_optimizer*.py"),
    ("docs/window_optimizer_integration_final.py", "hub basename window_optimizer*.py"),
    ("other/window_optimizer_variant.py", "hub basename window_optimizer*.py"),
    ("agents/deep/walk_forward_gate_a.py", "shared path basename walk_forward_gate*.py"),
    ("deep/nested/walk_forward_gate_stats.py", "shared path basename walk_forward_gate*.py"),
    ("PATCH_incremental_output_window_optimizer.py", "patch names hub window_optimizer*.py"),
    ("PATCH_watcher_agent_file_validation_v1_1.py", "patch names hub agents/watcher_agent.py"),
])
def test_deep_hub_basename_and_named_patch_are_full(tree, path, reason):
    write(tree, path)
    result = answer(tree, path)
    assert result["mode"] == "FULL"
    assert f"{path}: {reason}" in result["reasons"]


ALLOW_LIST_PROBES = [
    pytest.param("import imp\nimp.load_source('t', 'lib/target.py')", id="E01"),
    pytest.param("import pydoc\npydoc.locate('lib.target.f')", id="E02"),
    pytest.param("import unittest\nunittest.defaultTestLoader.loadTestsFromName('lib.target')",
                 id="E03"),
    pytest.param("import doctest\ndoctest.DocTestSuite('lib.target')", id="E04"),
    pytest.param("import timeit\ntimeit.timeit('import lib.target')", id="E05"),
    pytest.param("import cProfile\ncProfile.run('import lib.target')", id="E06"),
    pytest.param("import trace\ntrace.Trace().run('import lib.target')", id="E07"),
    pytest.param("import types\ntypes.FunctionType(compile(src, '<fixture>', 'exec'), {})()",
                 id="E08"),
    pytest.param("globals()['__builtins__']['__imp'+'ort__']('lib.target')", id="E09"),
    pytest.param("import operator\noperator.itemgetter('__import__')(globals()['__builtins__'])"
                 "('lib.target')", id="E10"),
    pytest.param("import json\ntype(json.__loader__)('t', 'lib/target.py').load_module()",
                 id="E13"),
    pytest.param("import asyncio\nloop = asyncio.get_event_loop()\n"
                 "loop.run_until_complete(loop.subprocess_exec(factory, 'python', 'lib/target.py'))",
                 id="E14"),
    pytest.param("from distutils.spawn import spawn\nspawn(['python', 'lib/target.py'])", id="E15"),
    pytest.param("import ctypes\nctypes.CDLL(None).system(b'python lib/target.py')", id="E16"),
    pytest.param("import ctypes\nctypes.pythonapi.PyRun_SimpleString(b'import lib.target')",
                 id="E17"),
    pytest.param("import logging.config\nlogging.config.dictConfig({'version': 1, "
                 "'filters': {'probe': {'()': 'lib.target.f'}}})", id="E18"),
    pytest.param("import os, sys\nos.execv(sys.executable, [sys.executable, 'lib/target.py'])",
                 id="E22"),
    pytest.param("from concurrent.futures import ProcessPoolExecutor\nimport pydoc\n"
                 "ProcessPoolExecutor().submit(pydoc.locate, 'lib.target.f')", id="E24"),
    pytest.param("import os\nos.environ['PYTHONBREAKPOINT'] = 'lib.target.f'\nbreakpoint()",
                 id="E26"),
    pytest.param("def test_x(): pass\ntest_x.__globals__['__builtins__']"
                 ".get('__imp'+'ort__')('lib.target')", id="E27"),
    pytest.param("import sys\nclass Loader:\n"
                 "    def find_spec(self, fullname, path=None, target=None): pass\n"
                 "    def exec_module(self, module): exec(source, module.__dict__)\n"
                 "sys.meta_path.insert(0, Loader())\nimport t", id="E31"),
    pytest.param("import pdb\npdb.run('import lib.target')", id="E34"),
    pytest.param("import marshal, types\ntypes.FunctionType(marshal.loads(data), {})()",
                 id="E35"),
]


@pytest.mark.parametrize("source", ALLOW_LIST_PROBES)
def test_reattack_code_loading_forms(tree, source):
    check_dynamic_probe(tree, source, "test")


@pytest.mark.parametrize("source", [
    pytest.param(case.values[0], id=f"{case.id}m") for case in ALLOW_LIST_PROBES
    if case.id in {"E02", "E09", "E13", "E14", "E26"}
])
def test_reattack_code_loading_in_dependency(tree, source):
    check_dynamic_probe(tree, source, "dependency")


@pytest.mark.parametrize("module", [
    "imp", "pydoc", "unittest", "doctest", "timeit", "cProfile", "profile", "trace",
    "pdb", "code", "codeop", "runpy", "pkgutil", "zipimport", "importlib.resources",
    "types", "asyncio", "multiprocessing", "concurrent.futures", "subprocess", "os", "pty",
    "distutils", "logging.config", "ctypes", "marshal", "pickle", "shelve",
    "operator", "functools", "pathlib", "numpy", "json.unlisted",
])
def test_external_import_outside_allow_list_requires_full(tree, module):
    check_dynamic_probe(tree, f"import {module}", "test")


@pytest.mark.parametrize("source", [
    "import pty, os\npty.fork()\nos.execv(program, argv)",
    "from multiprocessing import Process\nimport os\nProcess(target=os.system, args=(cmd,))",
    "from concurrent.futures import ProcessPoolExecutor\nimport os\n"
    "ProcessPoolExecutor().submit(os.system, cmd)",
    "import operator, importlib\noperator.attrgetter('import_module')(importlib)('lib.target')",
    "import operator, sys\noperator.methodcaller('get', 'importlib')(sys.modules)",
    "import sys\ngetattr(sys, 'mo' + 'dules')['importlib'].import_module('lib.target')",
    "__builtins__.get('__import__')('lib.target')",
    "import types\nexec(source, types.ModuleType('t').__dict__)",
    "exec(code_object)",
    "import subprocess\nsubprocess.run(['fixtures/' + 'runner' + '.sh'])",
    "import functools\nfunctools.partial(exec, script)()",
    "import importlib\nloader = importlib.import_module",
    "callback = compile",
    "run = breakpoint",
    "runner.load_module()",
    "runner.load_module",
    "run_unknown()",
    "getattr(runner, key)()",
    "calls[key]()",
    "from json import scanner",
    "from typing import get_type_hints",
    "import json\njson.decoder.re",
    "import json\njson.JSONDecoder.__init__.__globals__",
    "import json\nloader = json.__spec__.loader",
    "import ast\nast.parse(open('lib/target.py').read())",
    "import pickle\npickle.load(stream)",
])
def test_unresolved_calls_and_access_require_full(tree, source):
    check_dynamic_probe(tree, source, "test")


@pytest.mark.parametrize("module", ["os", "posix", "asyncio", "sys"])
def test_bare_opaque_module_reference_requires_full(tree, module):
    write(tree, "lib/target.py")
    write(tree, "tests/test_probe.py", f"import {module}\ngo({module})\n")
    assert answer(tree, "lib/target.py")["reasons"] == [
        f"tests/test_probe.py:2: unresolved use of module {module}",
    ]


@pytest.mark.parametrize("lookup", ["x.get('__import__')", "x['__import__']"])
def test_import_lookup_requires_full(tree, lookup):
    write(tree, "lib/target.py")
    write(tree, "tests/test_probe.py", f"{lookup}\n")
    assert answer(tree, "lib/target.py")["reasons"] == [
        "tests/test_probe.py:1: unresolved __import__ lookup",
    ]


def test_wildcard_os_import_requires_full(tree):
    write(tree, "lib/target.py")
    write(tree, "tests/test_probe.py", "from os import *\n")
    assert answer(tree, "lib/target.py")["reasons"] == [
        "tests/test_probe.py:1: unresolved wildcard import from os",
    ]


def test_unsafe_stdlib_import_cannot_be_proven_by_same_named_repo_file(tree):
    write(tree, "os.py")
    check_dynamic_probe(tree, "import os", "test")


@pytest.mark.parametrize("module", ["calendar", "target"])
def test_sys_path_edits_require_full_despite_static_collision(tree, module):
    write(tree, f"lib/{module}.py")
    write(tree, f"{module}.py")
    write(tree, "tests/test_probe.py", f"import sys\nsys.path.insert(0, 'lib')\nimport {module}\n")
    check = answer(tree, f"lib/{module}.py")
    assert check["mode"] == "FULL"
    assert check["reasons"][0].startswith("tests/test_probe.py:")


@pytest.mark.parametrize("path, name", [
    pytest.param("tools/scripts_coordinator.py", "scripts_coordinator.py", id="H01"),
    pytest.param("backups/old/watcher_agent.py", "watcher_agent.py", id="H02"),
    pytest.param("watcher_agent.py", "watcher_agent.py", id="H03"),
    pytest.param("x/utils/dataset_histories.py", "dataset_histories.py", id="H04"),
    pytest.param("archive/miner/range_miner_coordinator.py", "range_miner_coordinator.py", id="H05"),
    pytest.param("watcher_loop.py", "watcher_loop.py", id="H09"),
    pytest.param("dataset_histories.py", "dataset_histories.py", id="H10"),
    pytest.param("range_miner_coordinator.py", "range_miner_coordinator.py", id="H11"),
    pytest.param("a/b/run_step3_full_scoring.sh", "run_step3_full_scoring.sh", id="deep-shell"),
    pytest.param("a/b/window_optimizer_probe.py", "window_optimizer*.py", id="deep-glob"),
    pytest.param("a/b/watcher_loop.py", "watcher_loop.py", id="deep-loop"),
    pytest.param("Scripts_Coordinator.py", "scripts_coordinator.py", id="case-exact"),
    pytest.param("a/b/WINDOW_OPTIMIZER_PROBE.py", "window_optimizer*.py", id="case-glob"),
])
def test_hub_basenames_at_any_depth(tree, path, name):
    write(tree, path)
    result = answer(tree, path)
    assert result["mode"] == "FULL"
    assert f"{path}: hub basename {name}" in result["reasons"]


@pytest.mark.parametrize("path, rule", [
    ("PATCH_Watcher_Agent.py", "hub agents/watcher_agent.py"),
    ("PATCH_WINDOW_OPTIMIZER.py", "hub window_optimizer*.py"),
    ("patch_watcher_agent.py", "hub agents/watcher_agent.py"),
    ("PATCH-watcher_agent.py", "hub agents/watcher_agent.py"),
    ("PATCH_watcheragent.py", "hub agents/watcher_agent.py"),
    ("PATCH_scriptscoordinator.py", "hub scripts_coordinator.py"),
    ("PATCH_miner_coordinator.py", "hub miner/range_miner_coordinator.py"),
    ("PATCH_step3_full_scoring.py", "hub run_step3_full_scoring.sh"),
    ("patch_watcher_dispatch.py", "shared path agents/watcher_dispatch.py"),
    ("patch_watcher_dispatch_v1_1.py", "shared path agents/watcher_dispatch.py"),
    ("deep/Patch-Watcher-Agent.py", "hub agents/watcher_agent.py"),
])
def test_patch_prefix_and_hub_names_are_normalized(tree, path, rule):
    write(tree, path)
    result = answer(tree, path)
    assert result["mode"] == "FULL"
    assert f"{path}: patch names {rule}" in result["reasons"]
