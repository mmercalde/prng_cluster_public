#!/usr/bin/env python3
"""Select B153's proof from the current repository root without loading its code."""

import argparse
import ast
import codecs
import configparser
from fnmatch import fnmatchcase
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import subprocess
import sys
import tokenize

try:
    import tomllib
except ImportError:  # Python 3.10 can still analyze INI-based pytest configuration.
    tomllib = None


# B153, owner ruling 2026-12-14 10:11, and CLAUDE.md:337-359.
HUBS = (
    "run_step3_full_scoring.sh", "scripts_coordinator.py", "agents/watcher_loop.py",
    "utils/dataset_histories.py", "window_optimizer*.py", "agents/watcher_agent.py",
    "miner/range_miner_coordinator.py",
)
SHARED_PATHS = (
    "window_optimizer.py", "window_optimizer_bayesian.py",
    "window_optimizer_integration_final.py", "agents/contexts/window_optimizer_context.py",
    "run_scorer_meta_optimizer.sh", "run_scorer_meta_optimizer.py",
    "run_step3_full_scoring.sh", "generate_step3_scoring_jobs.py", "survivor_scorer.py",
    "adaptive_meta_optimizer.py", "meta_prediction_optimizer_anti_overfit.py",
    "training_health_check.py", "scripts/diagnostics/e2e_step5_shim.py",
    "prediction_generator.py", "pool_contract.py", "agents/watcher_agent.py",
    "agents/watcher_loop.py", "agents/watcher_dispatch.py", "watcher_policies.json",
    "chapter_13_triggers.py", "agent_manifests/", "scripts_coordinator.py",
    "agents/walk_forward_gate*.py", "configs/walk_forward_gate.json",
    "scripts/diagnostics/e2e_walk_forward.py", "scripts/diagnostics/e2e_grader.py",
    "scripts/diagnostics/e2e_step3_harness.py", "miner/", "miner/dataset_authority.py",
    "scripts/stage_release.py", "scripts/provision_dataset_fleet.py",
    "scripts/verify_dataset_publication.py", "execution_set.py",
)
CORE_LIST = "docs/PROOF_CORE_LIST.md"
CORE_DIAGNOSTIC = "scripts/todo_landing_check.py"
PYTEST_CONFIGS = ("pytest.ini", ".pytest.ini", "pyproject.toml", "tox.ini", "setup.cfg")

# Exact external modules. For pure-Python packages also constrain the public
# surface so an implementation import cannot be reached through the package.
SAFE_MODULES = {
    "__future__": frozenset({
        "absolute_import", "annotations", "division", "generator_stop", "generators",
        "nested_scopes", "print_function", "unicode_literals", "with_statement",
    }),
    "json": frozenset({"decoder", "dump", "dumps", "load", "loads", "JSONDecodeError",
                       "JSONDecoder", "JSONEncoder"}),
    "json.decoder": frozenset({"JSONDecodeError", "JSONDecoder"}),
    "math": None,  # Its public surface is compiled numeric functions and constants.
    "typing": frozenset({"TYPE_CHECKING"}),
}
SAFE_BUILTIN_CALLS = frozenset({
    "abs", "all", "any", "bin", "bool", "bytes", "chr", "complex", "dict",
    "divmod", "enumerate", "float", "frozenset", "hex", "int", "isinstance",
    "issubclass", "len", "list", "max", "min", "object", "oct", "ord", "pow",
    "print", "range", "repr", "reversed", "round", "set", "slice", "sorted",
    "str", "sum", "tuple", "zip", "AssertionError", "ImportError", "RuntimeError",
    "TypeError", "ValueError",
})
REFLECTIVE_NAMES = frozenset({
    "__bases__", "__builtins__", "__class__", "__code__", "__dict__", "__getattr__",
    "__getattribute__", "__globals__", "__import__", "__loader__", "__mro__",
    "__reduce__", "__reduce_ex__", "__spec__", "__subclasses__",
})
DYNAMIC_BUILTINS = frozenset({
    "breakpoint", "compile", "eval", "exec", "globals", "locals", "vars", "__import__",
})
SCRIPT_REFERENCE = re.compile(r"[\w./-]+\.(?:py|sh)\b")
SHELL_REFERENCE = re.compile(r"[\w./-]+\.sh\b")
INTERPRETER = re.compile(
    r"(?:^|[/\s;&|])(?:pythonw?(?:\d+(?:\.\d+)*)?(?:\.exe)?|"
    r"pypy\d*|bash|dash|sh|zsh)(?=$|[\s;&|])"
)
QUOTED_PATH = r'"(?:[^"\\]|\\.)*"'


class FullProof(Exception):
    """An analysis finding that prevents narrow proof."""


class TreeError(Exception):
    """The working tree or required proof inputs could not be read."""


def repo_path(value):
    path = PurePosixPath(value)
    if not path.parts or path.is_absolute() or ".." in path.parts or "\0" in value:
        raise ValueError(f"expected a repo-relative file path, got {value!r}")
    return path.as_posix()


def path_matches(path, rule):
    if rule.endswith("/"):
        return path == rule[:-1] or path.startswith(rule)
    # Globs apply to one filename in the directory specified by the rule.
    actual, pattern = PurePosixPath(path), PurePosixPath(rule)
    return actual.parent == pattern.parent and fnmatchcase(actual.name, pattern.name)


def path_reasons(touched):
    reasons = []
    for path in touched:
        before = len(reasons)
        basename = PurePosixPath(path).name.casefold()
        patch = basename[6:] if re.match(r"patch[-_]", basename) else None
        for kind, rules in (("hub", HUBS), ("shared path", SHARED_PATHS)):
            for rule in rules:
                exact = path_matches(path, rule)
                if exact:
                    reasons.append(f"{path}: {kind} {rule}")
                pattern = PurePosixPath(rule).name.casefold()
                if not exact and (kind == "hub" or "*" in pattern) and fnmatchcase(basename, pattern):
                    reasons.append(f"{path}: {kind} basename {pattern}")
                if patch is not None and not rule.endswith("/"):
                    stem = PurePosixPath(pattern).stem.rstrip("*")
                    stems = {stem}
                    if kind == "hub":
                        stems.add(stem.removeprefix("range_").removeprefix("run_"))
                    for name in sorted(stems):
                        patch_name = r"[-_]*".join(map(re.escape, name.split("_")))
                        if re.search(rf"(?:^|[_.-]){patch_name}(?:$|[_.-])", patch):
                            reasons.append(f"{path}: patch names {kind} {rule}")
                            break
        if path.endswith(".sh"):
            reasons.append(f"{path}:1: touched shell script")
        elif len(reasons) == before and not (
            path.endswith(".py") or (path.startswith("docs/") and path.endswith(".md"))
        ):
            reasons.append(f"{path}: touched non-Python file")
        if PurePosixPath(path).name == "conftest.py":
            reasons.append(f"{path}:1: touched pytest conftest")
    return reasons


def decode_diff_path(field):
    field = field.rstrip("\r")
    if field.startswith('"'):
        quoted = re.match(QUOTED_PATH, field)
        if not quoted:
            raise ValueError(f"invalid quoted diff path {field!r}")
        return os.fsdecode(codecs.escape_decode(os.fsencode(quoted[0][1:-1]))[0])
    return field.split("\t", 1)[0]


def diff_pair(old, new):
    for left, right in ((r"a/", r"b/"), (r"[iwco]/", r"[iwco]/"), (r"old/", r"new/")):
        if (old == "/dev/null" or re.match(left, old)) and (
            new == "/dev/null" or re.match(right, new)
        ):
            return re.sub(rf"^{left}", "", old), re.sub(rf"^{right}", "", new)
    return old, new


def git_header_paths(header):
    # An unquoted Git header can contain spaces. When there are no file or
    # rename headers, prefer the split with the same filename on both sides.
    candidates = [
        diff_pair(decode_diff_path(header[:split.start()]),
                  decode_diff_path(header[split.end():]))
        for split in re.finditer(r' (?=(?:"?[biwco]/))', header)
        if re.fullmatch(QUOTED_PATH + r"|[aiwco]/[^\t]+", header[:split.start()])
        and re.fullmatch(QUOTED_PATH + r"|[biwco]/[^\t]+", header[split.end():])
    ]
    for old, new in candidates:
        if old == new:
            return old, new
    if len(candidates) == 1:
        return candidates[0]
    raise ValueError(f"ambiguous or invalid Git diff header {header!r}")


def diff_paths(diff):
    paths, deleted, section = set(), set(), set()
    git_header = old = None
    deleted_mode = False
    remaining = []

    def finish_section():
        if git_header is not None and (not section or deleted_mode):
            before, after = git_header_paths(git_header)
            section.update((before, after))
            if deleted_mode:
                deleted.add(before)
        paths.update(section)

    for line in diff.split("\n"):
        line = line.rstrip("\r")
        if any(remaining):
            if line == r"\ No newline at end of file":
                continue
            marks = line[:len(remaining) - 1]
            if len(marks) != len(remaining) - 1 or any(mark not in " +-" for mark in marks):
                raise ValueError("invalid diff hunk content")
            removed = "-" in marks
            for index, mark in enumerate(marks):
                remaining[index] -= mark == ("-" if removed else " ")
            remaining[-1] -= not removed
            if min(remaining) < 0:
                raise ValueError("invalid diff hunk counts")
            continue
        if line.startswith("diff "):
            if old is not None:
                raise ValueError("incomplete diff file headers")
            finish_section()
            git_header = line.removeprefix("diff --git ") if line.startswith("diff --git ") else None
            section = set()
            deleted_mode = False
            if line.startswith(("diff --cc ", "diff --combined ")):
                section.add(decode_diff_path(line.split(" ", 2)[2]))
        elif line.startswith("--- "):
            if old is not None:
                raise ValueError("incomplete diff file headers")
            old = decode_diff_path(line[4:])
        elif line.startswith("+++ ") and old is not None:
            before, after = diff_pair(old, decode_diff_path(line[4:]))
            section.update(path for path in (before, after) if path != "/dev/null")
            if after == "/dev/null":
                deleted.add(before)
            old = None
        elif line.startswith(("rename from ", "rename to ", "copy from ", "copy to ")):
            path = decode_diff_path(line.split(" ", 2)[2])
            section.add(path)
            if line.startswith("rename from "):
                deleted.add(path)
        elif line.startswith("Only in "):
            directory, separator, filename = line[8:].partition(": ")
            if not separator or directory.split("/", 1)[0] not in {"old", "new"}:
                raise ValueError("unrecognized diff -r directory entry")
            side, _, relative = directory.partition("/")
            path = (PurePosixPath(relative) / filename).as_posix()
            section.add(path)
            if side == "old":
                deleted.add(path)
        elif line.startswith("Binary files ") and git_header is None:
            fields = line.removeprefix("Binary files ").removesuffix(" differ")
            before, separator, after = fields.partition(" and ")
            if not separator or " and " in after:
                raise ValueError("ambiguous binary diff paths")
            before, after = diff_pair(decode_diff_path(before), decode_diff_path(after))
            section.update(path for path in (before, after) if path != "/dev/null")
            if after == "/dev/null":
                deleted.add(before)
        elif line.startswith("deleted file mode "):
            deleted_mode = True
        elif line.startswith("@@"):
            hunk = re.match(r"(@{2,}) ((?:-\d+(?:,\d+)? )+\+\d+(?:,\d+)?) \1", line)
            if not hunk:
                raise ValueError("invalid unified diff hunk")
            remaining = [int(field.partition(",")[2] or "1") for field in hunk[2].split()]
            if len(remaining) != len(hunk[1]):
                raise ValueError("invalid unified diff hunk counts")
    finish_section()
    if any(remaining) or old is not None or (diff.strip() and not paths):
        raise ValueError("incomplete or unrecognized unified diff")
    return paths, deleted


def git_fields(*args):
    result = subprocess.run(["git", *args], capture_output=True, check=False)
    if result.returncode:
        raise TreeError(os.fsdecode(result.stderr).strip() or f"git {args[0]} failed")
    if result.stdout and not result.stdout.endswith(b"\0"):
        raise TreeError(f"incomplete git {args[0]} output")
    return os.fsdecode(result.stdout).split("\0")[:-1]


def git_paths(revision):
    # Terminate revision options so a value supplied as a revision cannot
    # change git's behavior. Use both names of a moved file for the hub check.
    fields = git_fields("diff", "--name-status", "-z", "--no-relative", "--no-renames",
                        "--end-of-options", revision, "--")
    if len(fields) % 2:
        raise TreeError("incomplete git diff paths")
    changes = dict(zip(fields[1::2], fields[::2]))
    untracked = git_fields("ls-files", "--others", "--exclude-standard", "-z")
    hidden = []
    for entry in git_fields("ls-files", "-v", "-z"):
        tag, separator, path = entry.partition(" ")
        if len(tag) != 1 or not separator or not path:
            raise TreeError("invalid git ls-files -v entry")
        flags = []
        if tag.islower():
            flags.append("assume-unchanged")
        if tag.upper() == "S":
            flags.append("skip-worktree")
        if flags:
            hidden.append(f"{path}: Git index flags: {', '.join(flags)}")
    return (set(changes).union(untracked),
            {path for path, status in changes.items() if status == "D"}, sorted(hidden))


def qualified_names(node, bindings):
    if isinstance(node, ast.Name):
        return bindings.get(node.id, set())
    if isinstance(node, ast.Attribute):
        return {f"{name}.{node.attr}" for name in qualified_names(node.value, bindings)}
    if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant):
        return {f"{name.removesuffix('.__dict__')}.{node.slice.value}"
                for name in qualified_names(node.value, bindings)}
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr":
        if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant):
            return {f"{name}.{node.args[1].value}" for name in qualified_names(node.args[0], bindings)}
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "vars":
        if node.args:
            return qualified_names(node.args[0], bindings)
    return set()


def safe_member(module, member):
    if module not in SAFE_MODULES:
        return False
    members = SAFE_MODULES[module]
    return (member.isidentifier() and not member.startswith("_")
            if members is None else member in members)


def safe_library_name(name):
    parent, _, member = name.rpartition(".")
    return name in SAFE_MODULES or safe_member(parent, member)


def call_bindings(nodes):
    # These bindings describe diagnostics. Every explicit import and the source
    # expression of every assignment are checked independently for safety.
    bindings = {name: {f"builtins.{name}"} for name in DYNAMIC_BUILTINS}
    bindings["__builtins__"] = {"builtins"}
    for node in nodes:
        if isinstance(node, ast.Import):
            for item in node.names:
                local = item.asname or item.name.split(".")[0]
                bindings.setdefault(local, set()).add(item.name if item.asname else local)
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            for item in node.names:
                if item.name != "*":
                    bindings.setdefault(item.asname or item.name, set()).add(
                        f"{node.module}.{item.name}"
                    )
    for node in nodes:
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.NamedExpr)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names = qualified_names(node.value, bindings)
            for target in targets:
                if isinstance(target, ast.Name):
                    bindings.setdefault(target.id, set()).update(names)
    return bindings


def command_tokens(node, bindings):
    if isinstance(node, ast.Constant) and isinstance(node.value, (str, bytes)):
        try:
            lexer = shlex.shlex(os.fsdecode(node.value), posix=True, punctuation_chars=True)
            lexer.whitespace_split = True
            lexer.commenters = ""
            return list(lexer)
        except ValueError:
            return None
    if qualified_names(node, bindings) == {"sys.executable"}:
        return ["python"]
    if isinstance(node, (ast.List, ast.Tuple)):
        tokens = []
        for item in node.elts:
            if isinstance(item, ast.Constant) and isinstance(item.value, (str, bytes)):
                tokens.append(os.fsdecode(item.value))
            elif qualified_names(item, bindings) == {"sys.executable"}:
                tokens.append("python")
            else:
                return None
        return tokens
    return None


def call_reason(node, bindings, unresolved_modules):
    """Describe a call through an unresolved import without allowing that import."""
    callees = qualified_names(node.func, bindings)
    for call in sorted(callees):
        module = call.split(".")[0]
        if module == "builtins":
            return f"dynamic call {call}"
        if module not in unresolved_modules and call not in unresolved_modules:
            continue
        # Preserve command details in the explanation. The import fails the
        # allow-list regardless of the executable or arguments.
        if module == "subprocess" and "." in call:
            command = node.args[0] if node.args else next(
                (kw.value for kw in node.keywords if kw.arg in {"args", "cmd", "command"}), None
            )
            tokens = command_tokens(command, bindings)
            if not tokens:
                return f"{call} with an unresolved command"
            if any(SCRIPT_REFERENCE.search(token) for token in tokens):
                return f"{call} names a Python or shell script"
            if any(INTERPRETER.search(token) for token in tokens):
                return f"{call} names a Python or shell interpreter"
            return f"{call} with unresolved program {tokens[0]!r}"
        if module == "importlib":
            return f"dynamic call {call}"
        return f"call through unapproved import {call}"
    if (isinstance(node.func, ast.Name) and node.func.id == "getattr" and len(node.args) >= 2
            and not isinstance(node.args[1], ast.Constant)):
        return "unresolved getattr"
    return None


def reference_reason(node, parent, bindings, unresolved_modules):
    if not isinstance(getattr(node, "ctx", ast.Load()), ast.Load):
        return None
    if isinstance(node, ast.Attribute):
        if node.attr in REFLECTIVE_NAMES:
            return f"unresolved reflective attribute {node.attr}"
        if node.attr in {"patch", "importorskip", "setattr", "delattr"}:
            if not (isinstance(parent, ast.Call) and parent.func is node):
                return f"unresolved reference to {node.attr}"
        for name in sorted(qualified_names(node, bindings)):
            module = name.split(".")[0]
            if module in SAFE_MODULES and not safe_library_name(name):
                return f"unresolved library attribute {name}"
            if name in SAFE_MODULES and not (isinstance(parent, ast.Attribute) and parent.value is node):
                return f"unresolved use of library module {name}"
    if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant):
        if node.slice.value in REFLECTIVE_NAMES:
            return f"unresolved {node.slice.value} lookup"
    if isinstance(node, ast.Name):
        if node.id in DYNAMIC_BUILTINS or node.id in REFLECTIVE_NAMES:
            return f"unresolved use of builtins.{node.id}"
        if not (isinstance(parent, ast.Attribute) and parent.value is node):
            names = qualified_names(node, bindings)
            for module in sorted(names & unresolved_modules):
                return f"unresolved use of module {module}"
            for module in sorted(names & SAFE_MODULES.keys()):
                return f"unresolved use of library module {module}"
    return None


def string_loader_reason(node):
    if isinstance(node.func, ast.Attribute):
        method = node.func.attr
        if method in {"patch", "importorskip"} or (
            method in {"object", "multiple", "dict"} and isinstance(node.func.value, ast.Attribute)
            and node.func.value.attr == "patch"
        ):
            return f"unresolved import through {method}"
        if method in {"setattr", "delattr"}:
            target = node.args[0] if node.args else None
            if not isinstance(target, ast.Constant) or isinstance(target.value, str):
                return f"unresolved import through {method} target"
        if method == "get" and node.args and isinstance(node.args[0], ast.Constant):
            if node.args[0].value in REFLECTIVE_NAMES:
                return f"unresolved {node.args[0].value} lookup"
    return None


def attribute_root(node):
    while isinstance(node, ast.Attribute):
        node = node.value
    return node


def is_test_name(name):
    return fnmatchcase(name, "test_*.py") or fnmatchcase(name, "*_test.py")


class Repository:
    def __init__(self, root):
        self.root = root
        self.edges = {}
        self.plugins = set()
        self.configured_plugins = {}

    def path(self, relative):
        path = self.root / relative
        if not path.resolve().is_relative_to(self.root):
            raise TreeError(f"path leaves the repository: {relative}")
        return path

    def core(self):
        lines = self.path(CORE_LIST).read_text(encoding="utf-8").splitlines()
        paths = set()
        table_started = separator_seen = False
        for number, line in enumerate(lines, 1):
            if not line.lstrip().startswith("|"):
                continue
            first = line.split("|", 2)[1].strip()
            if first == "Suite" and not table_started and not paths:
                table_started = True
                continue
            if table_started and not separator_seen and not paths and re.fullmatch(r":?-+:?", first):
                separator_seen = True
                continue
            row = f"invalid suite row {CORE_LIST}:{number}: {line}"
            try:
                if not re.fullmatch(r"`[^`]+`", first):
                    raise ValueError(row)
                path = repo_path(first[1:-1])
                if not (is_test_name(PurePosixPath(path).name) or path == CORE_DIAGNOSTIC):
                    raise ValueError(row)
                if not self.path(path).is_file():
                    raise ValueError(row)
            except (ValueError, OSError, TreeError) as exc:
                raise TreeError(row) from exc
            paths.add(path)
        if not paths:
            raise TreeError(f"no suite entries in {CORE_LIST}")
        return sorted(paths)

    def test_paths(self):
        test_root = self.path("tests")
        try:
            test_root.lstat()
        except FileNotFoundError:
            return []
        if not test_root.is_dir():
            raise TreeError("tests is not a readable directory")

        def onerror(exc):
            raise exc

        paths = []
        for directory, folders, files in os.walk(test_root, onerror=onerror):
            for folder in folders:
                if (Path(directory) / folder).is_symlink():
                    raise TreeError(f"cannot enumerate symlinked test directory: {directory}/{folder}")
            paths.extend((Path(directory) / name).relative_to(self.root).as_posix()
                         for name in files if is_test_name(name))
        return sorted(paths)

    def module(self, base, name):
        """Return an initializer/module chain and the kind of its final component."""
        files = set()
        parts = name.split(".") if name else []
        stem = base
        kind = "namespace"
        if base:
            base_path = PurePosixPath(base)
            for directory in (base_path, *base_path.parents):
                if directory == PurePosixPath("."):
                    continue
                init = f"{directory}/__init__.py"
                if self.path(init).is_file():
                    files.add(init)
                    if directory == base_path:
                        kind = "package"
        for index, part in enumerate(parts):
            stem = f"{stem}/{part}" if stem else part
            init = f"{stem}/__init__.py"
            if self.path(init).is_file():
                files.add(init)
                kind = "package"
            elif self.path(f"{stem}.py").is_file():
                if index != len(parts) - 1:
                    return set(), None
                files.add(f"{stem}.py")
                kind = "module"
            elif self.path(stem).is_dir():
                kind = "namespace"
            else:
                return set(), None
        return files, kind

    def imported_paths(self, path, node, module, members=(), level=0):
        parent = PurePosixPath(path).parts[:-1]
        if level > len(parent):
            raise FullProof(f"{path}:{node.lineno}: relative import escapes the package")
        bases = ["/".join(parent[:len(parent) - level + 1])] if level else [""]
        if not level and parent:
            # Direct scripts and pytest can also put the importing file's
            # own directory on sys.path.
            bases.append("/".join(parent))
        dependencies, found = set(), False
        for base in bases:
            files, kind = self.module(base, module)
            if kind is None:
                continue
            found = found or kind != "namespace"
            dependencies.update(files)
            for member in members:
                if member == "*" and kind != "module":
                    raise FullProof(f"{path}:{node.lineno}: wildcard import from a local package")
                if kind != "module" and member != "*":
                    submodule = f"{module}.{member}" if module else member
                    files, subkind = self.module(base, submodule)
                    found = found or subkind is not None
                    dependencies.update(files)
                    if kind == "namespace" and subkind is None:
                        raise FullProof(f"{path}:{node.lineno}: unmapped import {submodule}")
        safe_external = module in SAFE_MODULES and all(safe_member(module, member)
                                                       for member in members)
        # A same-named file does not establish that Python uses it ahead of a
        # built-in, frozen, or standard-library module.
        stdlib = not level and module.split(".")[0] in sys.stdlib_module_names
        if (found and not stdlib) or (not level and safe_external):
            return dependencies
        if not level and "*" in members:
            reason = f"unresolved wildcard import from {module}"
        elif stdlib:
            name = f"{module}.{members[0]}" if len(members) == 1 else module
            reason = f"unresolved use of dynamic loader {name}"
        else:
            reason = f"unmapped import {'.' * level}{module}"
        raise FullProof(f"{path}:{node.lineno}: {reason}")

    def plugin_paths(self, name, origin, bases):
        if not re.fullmatch(r"[^\W\d]\w*(?:\.[^\W\d]\w*)*", name):
            raise FullProof(f"{origin}: unresolved pytest plugin {name!r}")
        files = set()
        try:
            for base in bases:
                chain, kind = self.module(base, name)
                if kind in {"module", "package"}:
                    files.update(chain)
        except (OSError, TreeError, RuntimeError) as exc:
            raise FullProof(f"{origin}: cannot read pytest plugin {name!r}") from exc
        if not files:
            raise FullProof(f"{origin}: unresolved pytest plugin {name!r}")
        self.plugins.update(files)
        return files

    def declared_plugins(self, path, node):
        origin = f"{path}:{node.lineno}"
        parent = PurePosixPath(path).parent
        bases = [""] if parent == PurePosixPath(".") else ["", parent.as_posix()]
        try:
            names = ast.literal_eval(node.value)
        except (AttributeError, ValueError, SyntaxError, TypeError, RecursionError) as exc:
            raise FullProof(f"{origin}: unresolved pytest_plugins declaration") from exc
        if isinstance(names, str):
            names = [names]
        if not isinstance(names, (list, tuple)) or not all(isinstance(name, str) for name in names):
            raise FullProof(f"{origin}: unresolved pytest_plugins declaration")
        files = set()
        for name in names:
            files.update(self.plugin_paths(name, origin, bases))
        return files

    def option_plugins(self, options, origin, bases):
        files = set()
        options = iter(options)
        for token in options:
            if token == "-p":
                name = next(options, "")
            elif token.startswith("-p") and not token.startswith("--"):
                name = token[2:].removeprefix("=")
            elif token.startswith(("-c", "-o", "@", "--override-ini")):
                raise FullProof(f"{origin}: unresolved pytest option {token!r}")
            else:
                continue
            if not name.startswith("no:"):
                files.update(self.plugin_paths(name, origin, bases))
        return files

    def config_plugins(self, directory):
        if directory in self.configured_plugins:
            return self.configured_plugins[directory]
        files = set()
        for filename in PYTEST_CONFIGS:
            path = (directory / filename).as_posix()
            origin = f"{path}:1"
            try:
                config = self.path(path)
                try:
                    config.lstat()
                except FileNotFoundError:
                    continue
                if filename == "pyproject.toml":
                    if tomllib is None:
                        raise FullProof(f"{origin}: cannot read pytest TOML configuration")
                    data = tomllib.loads(config.read_text(encoding="utf-8"))
                    options = data.get("tool", {}).get("pytest", {}).get("ini_options", {})
                else:
                    data = configparser.ConfigParser(interpolation=None)
                    data.read_string(config.read_text(encoding="utf-8"))
                    section = "tool:pytest" if filename == "setup.cfg" else "pytest"
                    options = data[section] if section in data else {}
                bases = [""]
                if directory != PurePosixPath("."):
                    bases.append(directory.as_posix())
                pythonpath = options.get("pythonpath", "")
                for entry in shlex.split(pythonpath) if isinstance(pythonpath, str) else pythonpath:
                    bases.append(repo_path((directory / entry).as_posix()))
                addopts = options.get("addopts", "")
                files.update(self.option_plugins(
                    shlex.split(addopts) if isinstance(addopts, str) else addopts, origin, bases
                ))
            except (OSError, ValueError, TypeError, AttributeError, TreeError,
                    configparser.Error) as exc:
                raise FullProof(f"{origin}: cannot read pytest plugin options") from exc
        self.configured_plugins[directory] = files
        return files

    def test_roots(self, path):
        roots = {path}
        for directory in PurePosixPath(path).parents:
            conftest = (directory / "conftest.py").as_posix()
            try:
                (self.root / conftest).lstat()
            except FileNotFoundError:
                pass
            except OSError as exc:
                raise FullProof(f"{conftest}:1: cannot read pytest conftest") from exc
            else:
                roots.add(conftest)
            roots.update(self.config_plugins(directory))
        return roots

    def imports(self, path):
        if path in self.edges:
            return self.edges[path]
        try:
            with tokenize.open(self.path(path)) as source:
                tree = ast.parse(source.read(), filename=path)
        except FileNotFoundError as exc:
            raise FullProof(f"{path}:1: Python source is missing from the working tree") from exc
        except (SyntaxError, UnicodeError) as exc:
            raise FullProof(f"{path}:{getattr(exc, 'lineno', None) or 1}: cannot parse Python") from exc
        except (OSError, TreeError, RuntimeError) as exc:
            raise FullProof(f"{path}:1: cannot read Python source") from exc

        nodes = sorted((node for node in ast.walk(tree) if hasattr(node, "lineno")),
                       key=lambda node: (node.lineno, node.col_offset))
        parents = {child: node for node in nodes for child in ast.iter_child_nodes(node)}
        bindings = call_bindings(nodes)
        dependencies, imported_names, unresolved_modules = set(), set(), set()
        failures = []
        for node in nodes:
            if isinstance(node, ast.Import):
                imports = [(item.name, (), 0, {item.asname or item.name.split(".")[0]})
                           for item in node.names]
            elif isinstance(node, ast.ImportFrom):
                imports = [(node.module or "", tuple(item.name for item in node.names), node.level,
                            {item.asname or item.name for item in node.names})]
            else:
                continue
            for module, members, level, names in imports:
                try:
                    dependencies.update(self.imported_paths(path, node, module, members, level))
                except FullProof as exc:
                    failures.append(exc)
                    if not level:
                        unresolved_modules.add(module.split(".")[0])
                else:
                    imported_names.update(names)

        direct_calls = SAFE_BUILTIN_CALLS | {
            node.name for node in nodes
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        }
        first_reference = first_unknown = None
        for node in nodes:
            if isinstance(node, ast.Call):
                reason = call_reason(node, bindings, unresolved_modules) or string_loader_reason(node)
                parent = parents.get(node)
                if reason and not (isinstance(parent, ast.Attribute) and parent.value is node):
                    raise FullProof(f"{path}:{node.lineno}: {reason}")
                callee = attribute_root(node.func)
                known = isinstance(callee, ast.Name) and (
                    callee.id in imported_names
                    or (callee is node.func and callee.id in direct_calls)
                )
                if not known and first_unknown is None:
                    first_unknown = f"{path}:{node.lineno}: {reason or 'unresolved call target'}"
            elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load):
                root = attribute_root(node)
                if first_unknown is None and (
                    not isinstance(root, ast.Name) or root.id not in imported_names
                ):
                    first_unknown = f"{path}:{node.lineno}: unresolved attribute target"
            reason = reference_reason(node, parents.get(node), bindings, unresolved_modules)
            if reason and first_reference is None:
                first_reference = f"{path}:{node.lineno}: {reason}"
            if isinstance(node, ast.Constant) and isinstance(node.value, (str, bytes)):
                shell = SHELL_REFERENCE.search(os.fsdecode(node.value))
                if shell:
                    raise FullProof(f"{path}:{node.lineno}: shell script reference {shell[0]}")
            elif isinstance(node, ast.Name) and node.id == "pytest_plugins":
                declaration = parents.get(node)
                direct = (isinstance(declaration, ast.Assign) and node in declaration.targets
                          or isinstance(declaration, ast.AnnAssign) and node is declaration.target)
                if not direct:
                    raise FullProof(f"{path}:{node.lineno}: unresolved pytest_plugins use")
                dependencies.update(self.declared_plugins(path, declaration))
            elif (isinstance(node, ast.Attribute) and node.attr == "pytest_plugins"
                  and not isinstance(node.ctx, ast.Load)):
                raise FullProof(f"{path}:{node.lineno}: unresolved pytest_plugins assignment")
        if first_reference:
            raise FullProof(first_reference)
        if failures:
            raise failures[0]
        if first_unknown:
            raise FullProof(first_unknown)
        self.edges[path] = dependencies
        return dependencies

    def closure(self, roots):
        seen, pending = set(), list(reversed(sorted(roots)))
        while pending:
            path = pending.pop()
            if path not in seen:
                seen.add(path)
                try:
                    pending.extend(reversed(sorted(self.imports(path) - seen)))
                except (OSError, TreeError, RuntimeError) as exc:
                    raise FullProof(f"{path}:1: cannot read Python dependencies") from exc
        return seen


def select(repository, touched, plugins):
    try:
        core = repository.core()
    except FileNotFoundError:
        core = None
    result = {"mode": "FULL", "touched": touched, "reasons": path_reasons(touched)}
    if result["reasons"]:
        return result
    python = [path for path in touched if path.endswith(".py")]
    tests, closure = set(), set()
    try:
        closure = repository.closure(python)
        global_plugins = set()
        if python:
            origin = "PYTEST_ADDOPTS:1"
            try:
                options = shlex.split(os.environ.get("PYTEST_ADDOPTS", ""))
            except ValueError as exc:
                raise FullProof(f"{origin}: cannot read pytest plugin options") from exc
            global_plugins.update(repository.option_plugins(options, origin, [""]))
            for name in plugins + os.environ.get("PYTEST_PLUGINS", "").split(","):
                if name and not name.startswith("no:"):
                    global_plugins.update(repository.plugin_paths(name, "-p / PYTEST_PLUGINS:1", [""]))
            try:
                candidates = repository.test_paths()
            except (OSError, TreeError, RuntimeError) as exc:
                raise FullProof(f"tests:1: cannot enumerate tests ({exc})") from exc
            for path in candidates:
                roots = repository.test_roots(path) | global_plugins
                if closure & repository.closure(roots):
                    tests.add(path)
            # pytest registers plugins for the session. A plugin loaded by one
            # test can provide a fixture or hook used by another test.
            plugin_roots = global_plugins | repository.config_plugins(PurePosixPath("."))
            if closure & repository.closure(plugin_roots | repository.plugins):
                tests.update(candidates)
            for path in sorted(set(touched) & repository.plugins):
                result["reasons"].append(f"{path}:1: touched pytest plugin")
            if result["reasons"]:
                return result
    except FullProof as exc:
        result["reasons"].append(str(exc))
        return result

    if core is None:
        raise TreeError(f"missing {CORE_LIST}")
    return {
        "mode": "NARROW", "touched": touched, "closure": sorted(closure),
        "tests": sorted(tests), "core": core, "run": sorted(tests | set(core)),
    }


def print_answer(result, as_json):
    if as_json:
        # ASCII escaping preserves even Git paths with non-UTF-8 filename bytes.
        print(json.dumps(result, indent=2))
        return
    print(result["mode"])
    if result["mode"] == "FULL":
        for reason in result["reasons"]:
            print(f"  {reason}")
        return
    for key, label in (("closure", "Import closure"), ("tests", "Selected tests"),
                       ("core", "Core list"), ("run", "Suites to run")):
        print(label)
        for path in result[key]:
            print(f"  {path}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("-h", "--help", action="store_true", help="show usage and exit")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--from-diff", metavar="FILE", type=Path)
    source.add_argument("--from-git", metavar="REV")
    parser.add_argument("--json", action="store_true", help="output a JSON object")
    parser.add_argument("-p", action="append", default=[], metavar="PLUGIN",
                        help="include an explicit pytest plugin (repeatable)")
    parser.add_argument("paths", nargs="*", metavar="PATH")
    args = parser.parse_args(argv)
    if args.help:
        parser.print_help()
        return 2
    if bool(args.paths) == (args.from_diff is not None or args.from_git is not None):
        parser.error("supply touched paths, --from-diff FILE, or --from-git REV")

    try:
        hidden = []
        if args.from_diff is not None:
            paths, deleted = diff_paths(os.fsdecode(args.from_diff.read_bytes()))
        elif args.from_git is not None:
            paths, deleted, hidden = git_paths(args.from_git)
        else:
            paths, deleted = args.paths, set()
        touched = sorted({repo_path(path) for path in paths})
        deleted = {repo_path(path) for path in deleted}
        if hidden:
            print_answer({"mode": "FULL", "touched": touched, "reasons": hidden}, args.json)
            return 0
        for path in touched:
            try:
                Path(path).lstat()
            except (FileNotFoundError, NotADirectoryError) as exc:
                if path not in deleted:
                    raise TreeError(f"touched path is missing without a deletion: {path}") from exc
    except ValueError as exc:
        if args.from_diff is not None:
            print(f"{parser.prog}: {args.from_diff}: {exc}", file=sys.stderr)
            return 3
        parser.error(str(exc))
    except (OSError, TreeError) as exc:
        print(f"{parser.prog}: {exc}", file=sys.stderr)
        return 3
    try:
        result = select(Repository(Path.cwd()), touched, args.p)
    except (OSError, TreeError, UnicodeError, SyntaxError, RuntimeError) as exc:
        print(f"{parser.prog}: {exc}", file=sys.stderr)
        return 3
    print_answer(result, args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
