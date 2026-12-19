#!/usr/bin/env python3
"""Run a clean-copy d7b proof, defaulting to full execution with shadow selection."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
import time

from proof_record import (
    EvidenceError, HERE, Suite, VERSION, canonical, complete_artifacts, digest, file_hash,
    invoke, listed_signature, path_name, proof_files, proof_identity, publish, put, resolve_access,
)
from proof_select import CORE_LIST, path_reasons


@dataclass(frozen=True)
class Entry:
    mode: int
    sha256: str
    blob: str


def git(root, *args, input=None):
    command = ["git", "-C", str(root), *args]
    # Caller-supplied GIT_INDEX_FILE, GIT_DIR, etc. cannot redirect the proof.
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    env["GIT_OPTIONAL_LOCKS"] = "0"
    result = subprocess.run(command, input=input, capture_output=True, env=env)
    if result.returncode:
        raise EvidenceError(f"git {args[0]} ({result.returncode}): {os.fsdecode(result.stderr).strip()}")
    return result.stdout


def git_rows(data):
    if data and not data.endswith(b"\0"):
        raise EvidenceError("truncated Git path list")
    return data.split(b"\0")[:-1]


def snapshot(root, algorithm="sha1"):
    entries = {}
    for dirname, dirs, files in os.walk(root, followlinks=False, onerror=lambda exc: fail(exc)):
        directory = Path(dirname)
        if directory == root and ".git" in dirs:
            dirs.remove(".git")
        if ".git" in dirs or ".git" in files:
            raise EvidenceError("nested repository or linked worktree")
        paths = [directory / name for name in files]
        links = [name for name in dirs if (directory / name).is_symlink()]
        for name in links:
            dirs.remove(name)
            paths.append(directory / name)
        for path in paths:
            name = path_name(path.relative_to(root).as_posix())
            flags = path.lstat().st_mode
            if stat.S_ISLNK(flags):
                body = os.fsencode(os.readlink(path))
                mode = 0o120000
            elif stat.S_ISREG(flags):
                body = path.read_bytes()
                mode = 0o100755 if flags & stat.S_IXUSR else 0o100644
            else:
                raise EvidenceError(f"unsupported snapshot entry: {name}")
            blob = hashlib.new(algorithm, b"blob " + str(len(body)).encode() + b"\0")
            blob.update(body)
            entries[name] = Entry(mode, digest(body), blob.hexdigest())
    return entries


def fail(error):
    raise error


def check_index(root, revision):
    for row in git_rows(git(root, "ls-files", "-v", "-z")):
        if not row.startswith(b"H "):
            raise EvidenceError(f"hidden or nonstandard index state: {os.fsdecode(row)}")
    index = git_rows(git(root, "ls-files", "--stage", "-z"))
    committed = git_rows(git(root, "ls-tree", "-r", "-z", revision))
    if any(b" blob " not in row.split(b"\t", 1)[0] for row in committed):
        raise EvidenceError("submodules or unsupported Git tree entries")
    entries = {}
    for row in committed:
        spec, path = row.split(b"\t", 1)
        mode, _, blob = spec.split()
        entries[path_name(os.fsdecode(path))] = (int(mode, 8), blob.decode())
    expected = [f"{mode:o} {blob} 0\t".encode() + os.fsencode(path)
                for path, (mode, blob) in entries.items()]
    if sorted(index) != sorted(expected):
        raise EvidenceError("staged changes or index entries diverge from BASE")
    return entries


def verify_base(root, revision, preserved):
    if not (root / ".git").is_dir() or (root / ".git").is_symlink():
        raise EvidenceError("BASE must be a standalone repository")
    if (root / ".git/objects/info/alternates").exists():
        raise EvidenceError("BASE Git object store uses external alternates")
    if git(root, "rev-parse", "--verify", "HEAD").decode().strip() != revision:
        raise EvidenceError("BASE is at the wrong commit")
    if git(root, "replace", "-l").strip():
        raise EvidenceError("BASE contains Git object replacements")
    committed = check_index(root, revision)
    algorithm = git(root, "rev-parse", "--show-object-format").decode().strip()
    entries = snapshot(root, algorithm)
    extras = {path: entry.sha256 for path, entry in entries.items() if path not in committed}
    if extras != preserved or any(entries[path].mode != 0o100644 for path in extras):
        raise EvidenceError("clean exceptions differ from the preserved input hashes")
    actual = {path: (entry.mode, entry.blob) for path, entry in entries.items() if path in committed}
    if actual != committed:
        raise EvidenceError("BASE files do not match the committed tree")
    return entries, algorithm


def changes_between(old, new):
    changes = {}
    for name in sorted(old.keys() | new.keys()):
        before, after = old.get(name), new.get(name)
        if before != after:
            changes[name] = ("A" if before is None else "D" if after is None else
                             "T" if (before.mode ^ after.mode) & 0o170000 else "M")
    return changes


def materialize(base, new, specification, old, algorithm):
    patch = Path(specification["patch"]).read_bytes()
    if digest(patch) != specification["sha256"]:
        raise EvidenceError("package digest mismatch")
    shutil.copytree(base, new, symlinks=True)
    git(new, "apply", "--binary", "--whitespace=nowarn", "-", input=patch)
    current = snapshot(new, algorithm)
    changes = changes_between(old, current)
    if not changes or specification["paths"] != changes:
        raise EvidenceError("materialized package differs from its changed-path inventory")
    # A rename is carried as separate exact old/new entries so lookup never
    # loses either side. The package may also supply these explicit pairings.
    paired = set()
    for source, destination in specification.get("renames", []):
        if changes.get(source) != "D" or changes.get(destination) != "A" or {source, destination} & paired:
            raise EvidenceError("invalid package rename pairing")
        paired.update((source, destination))
    return current, changes


def inventory_from_lists(paths, expected):
    inventory = {}
    for path in paths:
        for line in Path(path).read_text().splitlines():
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            weight, mode, name, *args = shlex.split(line)
            if int(weight) <= 0:
                raise EvidenceError(f"invalid lane weight {weight}")
            key = Suite(mode, name, tuple(args)).key
            if key in inventory:
                raise EvidenceError(f"duplicate invocation {key}")
            rule = expected.get(key, {})
            if not isinstance(rule, dict) or rule.keys() - {"count", "skipped", "empty", "result"}:
                raise EvidenceError(f"invalid expected outcome for {key}")
            for field in {"count", "skipped"} & rule.keys():
                if type(rule[field]) is not int or rule[field] < 0:
                    raise EvidenceError(f"invalid {field} for {key}")
            if "empty" in rule and type(rule["empty"]) is not bool:
                raise EvidenceError(f"invalid empty marker for {key}")
            if "result" in rule:
                contract = rule["result"]
                if mode != "sc" or not isinstance(contract, dict) or contract.keys() != {"summary", "failure"}:
                    raise EvidenceError(f"invalid script result contract for {key}")
                for field, groups in (("summary", {"count", "failed"}), ("failure", {"check", "message"})):
                    try:
                        pattern = re.compile(contract[field])
                    except (TypeError, re.error) as exc:
                        raise EvidenceError(f"invalid script result expression for {key}") from exc
                    if not groups <= pattern.groupindex.keys():
                        raise EvidenceError(f"missing script result fields for {key}")
            inventory[key] = rule
    if not inventory or expected.keys() - inventory.keys():
        raise EvidenceError("empty or inconsistent proof inventory")
    return inventory


def core_suites(root, inventory):
    text = (root / CORE_LIST).read_text()
    paths = []
    for line in text.splitlines():
        if not line.startswith("|"):
            continue
        field = line.split("|")[1].strip()
        if field in {"Suite", "---"}:
            continue
        if not re.fullmatch(r"`[^`]+`", field):
            raise EvidenceError(f"invalid core-list row: {line}")
        path = path_name(field[1:-1])
        if path in paths or not (root / path).is_file():
            raise EvidenceError(f"duplicate or missing core entry: {path}")
        paths.append(path)
    suites = {key for key in inventory if Suite.from_key(key).path in paths}
    if not paths or {Suite.from_key(key).path for key in suites} != set(paths):
        raise EvidenceError("core suites missing from verified inventory")
    return suites


def approved_reds(path):
    source = json.loads(path.read_bytes())
    if source["version"] != VERSION:
        raise EvidenceError("unknown main-red format")
    reds = {}
    for entry in source["reds"]:
        key = Suite(entry["mode"], entry["path"], tuple(entry["args"])).key
        failures = tuple(sorted(tuple(item) for item in entry["failures"]))
        match = entry.get("match", "exact")
        if (match not in {"exact", "tail"}
                or not failures or any(len(item) != 2 or not all(isinstance(s, str) and s for s in item)
                                for item in failures)
                or not entry["provenance"] or any(not re.fullmatch(r".+:\d+", citation)
                                                  for citation in entry["provenance"])):
            raise EvidenceError(f"malformed main-red record: {key}")
        if match == "tail":
            failures = tuple((*item, match) for item in failures)
        reds.setdefault(key, []).append(failures)
    return reds


def load_map(root, folder, trust, identity, inventory, revision):
    if trust["head"] != revision:
        raise EvidenceError("main-proof record is for a different proof HEAD")
    if type(trust["code_landings"]) is not int or not 0 <= trust["code_landings"] < 3:
        raise EvidenceError("periodic full proof due on main")
    if trust["latest_full"] != trust["proof"]:
        raise EvidenceError("map predates latest full proof on main")
    manifest_path = folder / "manifest.json"
    raw_manifest = manifest_path.read_bytes()
    if digest(raw_manifest) != trust["manifest_sha256"]:
        raise EvidenceError("trusted manifest hash mismatch")
    manifest = json.loads(raw_manifest)
    if (manifest["version"] != VERSION or canonical(manifest) != raw_manifest
            or proof_files(folder) != manifest["files"]):
        raise EvidenceError("proof artifacts fail manifest verification")
    raw_map = (folder / "map.json").read_bytes()
    model = json.loads(raw_map)
    metadata = model["metadata"]
    if (canonical(model) != raw_map or model["version"] != VERSION or model["eligible"] is not True
            or metadata["proof"] != trust["proof"] or metadata["commit"] != trust["commit"]
            or metadata["copy"] != "BASE" or metadata["kind"] != "main-full"
            or metadata["package"] is not None or model["inventory"] != inventory
            or metadata["identity"] != identity):
        raise EvidenceError("stale or ineligible main BASE map")
    if not re.fullmatch(r"[a-f0-9]{40}|[a-f0-9]{64}", metadata["commit"]):
        raise EvidenceError("invalid map commit")
    git(root, "merge-base", "--is-ancestor", metadata["commit"], revision)
    if model["suites"].keys() != inventory.keys():
        raise EvidenceError("map has partial inventory")
    for key, row in model["suites"].items():
        deps = row["recorder"]["dependencies"]
        if (not complete_artifacts(folder, key) or row["recorder"]["status"] != "complete"
                or row["outcome"]["status"] not in {"pass", "red", "empty"}
                or deps != sorted(set(map(path_name, deps)))
                or type(row["outcome"]["count"]) is not int or row["outcome"]["count"] < 0):
            raise EvidenceError("invalid coverage or count in recorded map")
    return model


def new_test(name):
    path = PurePosixPath(name)
    return (len(path.parts) >= 2 and path.parts[0] == "tests" and path.suffix == ".py"
            and path.name not in {"conftest.py", "__init__.py"}
            and ((len(path.parts) == 2 and path.name.startswith("test_"))
                 or (len(path.parts) >= 3 and path.parts[1].startswith("attack_")
                     and (path.name.startswith("test_") or path.name.endswith("_test.py")))))


def select(base, new, old, current, changes, core, get_map):
    selected, missing, python = set(core), set(), {}
    reasons = {}
    full = []
    old_modules = set()
    for name in old:
        path = PurePosixPath(name)
        if path.suffix == ".py":
            old_modules.add(path.stem)
        old_modules.update(path.parts[:-1])
    if not changes or changes_between(old, current) != changes:
        full.append("invalid or empty package change set")
    for name, status in sorted(changes.items()):
        try:
            candidates = {name}
            for root, entries in ((base, old), (new, current)):
                if name in entries:
                    target, aliases = resolve_access(root, root / name, entries)
                    if target is None or target not in entries:
                        raise EvidenceError(f"{name}: no resolved proof input")
                    candidates.update([target, *aliases])
            policy = path_reasons(sorted(candidates))
            if policy:
                full.extend(policy)
            elif name.startswith("docs/") and name.endswith(".md"):
                reasons[name] = "core"
            elif any(path.startswith("tests/") and path.endswith("/__init__.py")
                     for path in candidates):
                full.append(f"{name}: pytest package initializer")
            elif status == "A" and new_test(name) and candidates == {name}:
                key = Suite("py", name).key
                selected.add(key)
                missing.add(key)
                reasons[name] = [key]
                if PurePosixPath(name).stem in old_modules:
                    # A positive-read map cannot tell which imports probed
                    # this NEW path before reaching a different BASE module.
                    full.append(f"{name}: added test can shadow a BASE import")
            elif status == "A":
                full.append(f"{name}: new Python module")
            else:
                python[name] = candidates
        except (ValueError, OSError, RuntimeError) as exc:
            full.append(str(exc))
    model = None
    if python and not full:
        try:
            model = get_map()
            lookup = {}
            for key, suite in model["suites"].items():
                for name in suite["recorder"]["dependencies"]:
                    lookup.setdefault(name, set()).add(key)
            for name, paths in python.items():
                matches = set().union(*(lookup.get(path, set()) for path in paths))
                if not matches:
                    full.append(f"{name}: absent from measured map")
                selected.update(matches)
                reasons[name] = sorted(matches)
        except (KeyError, ValueError, OSError, TypeError, RuntimeError) as exc:
            full.append(f"map ineligible: {exc}")
    # Core-only selection remains available without a map. Use its expected
    # counts if a current map can be verified, otherwise use inventory counts.
    if model is None and not full and not python:
        try:
            model = get_map()
        except (KeyError, ValueError, OSError, TypeError, RuntimeError):
            pass
    return {"mode": "FULL" if full else "NARROW", "suites": sorted(selected),
            "expected_missing": sorted(missing), "paths": reasons, "full_reasons": full}, model


def compare(suites, base, new, expected, missing, reds):
    reasons, notices, main_reds, improvements = [], [], [], []
    for key in sorted(suites):
        a, b = base[key], new[key]
        if key in missing and a.status == "missing":
            if b.status != "pass" or not b.count:
                reasons.append(f"{key}: added suite did not complete green in NEW ({b.status})")
            continue
        if key in missing:
            reasons.append(f"{key}: expected a missing BASE invocation")
            continue
        if a.status not in {"red", "pass", "empty"} or b.status not in {"red", "pass", "empty"}:
            reasons.append(f"{key}: unexpected BASE/NEW status ({a.status}, {b.status})")
            continue
        if a.count != b.count or a.skipped != b.skipped:
            reasons.append(f"{key}: BASE/NEW count differs")
        count, skipped = expected[key]
        if ((count is not None and (a.count != count or b.count != count))
                or a.skipped != skipped or b.skipped != skipped):
            reasons.append(f"{key}: count differs from recorded invocation")
        approved = reds.get(key, ())
        baseline = listed_signature(a, approved)
        if baseline and b.checks is not None:
            removed = sorted({rule[0] for rule in baseline}.difference(b.checks))
            if removed:
                reasons.extend(f"{key}: gate removed: {name}" for name in removed)
                continue
        continuations_changed = a.continuations != b.continuations
        if continuations_changed:
            reasons.append(f"{key}: BASE/NEW gate continuation lines differ")
        if baseline and b.status == "pass":
            if b.checks is None:
                reasons.append(f"{key}: cannot verify listed gate passed (check names unavailable)")
            elif any(rule[0] in b.skipped_checks for rule in baseline):
                reasons.append(f"{key}: listed gate skipped in NEW")
            else:
                improvements.append({"suite": key, "failures": a.failures})
        elif baseline and baseline == listed_signature(b, approved):
            if not continuations_changed:
                main_reds.append({"suite": key, "failures": b.failures})
        elif a.status != b.status or a.failures != b.failures:
            reasons.append(f"{key}: BASE/NEW failures differ")
        elif b.status == "red":
            notice = f"{key}: identical unlisted BASE/NEW red; notify owner"
            reasons.append(notice)
            notices.append({"message": notice, "failures": b.failures})
    return {"full_reasons": reasons, "main_reds": main_reds, "owner_notices": notices,
            "improvements": improvements}


def run_pair(templates, work, selected, entries, absent, timeout, proof, *, recording, inventory=None):
    inventory = inventory or {}
    def lane(copy):
        results = {}
        for key in sorted(selected):
            suite = Suite.from_key(key)
            lane_root = work / copy
            log = lane_root / digest(key.encode())
            template = templates[copy]
            with tempfile.TemporaryDirectory(prefix="copy-", dir=lane_root) as tmp:
                scratch = Path(tmp) / "repo"
                shutil.copytree(template, scratch, symlinks=True)
                results[key] = invoke(scratch, suite, log, timeout, set(entries[copy]),
                                      (proof, copy, key), recording=recording,
                                      missing=copy == "BASE" and key in absent,
                                      result_contract=inventory.get(key, {}).get("result"))
        return results

    for copy in templates:
        (work / copy).mkdir(parents=True)
    with ThreadPoolExecutor(max_workers=len(templates)) as pool:
        futures = {copy: pool.submit(lane, copy) for copy in templates}
        return {copy: future.result() for copy, future in futures.items()}


def calibrate(templates, work, selected, entries, timeout, proof, traced, inventory):
    modes = {"ordinary": False, "audit": "audit", "kernel-repeat": True}
    elapsed, runs, differences, kernel_only = {}, {}, [], {}
    for label, mode in modes.items():
        started = time.monotonic()
        runs[label] = run_pair(templates, work / label, selected, entries, set(), timeout,
                               proof, recording=mode, inventory=inventory)
        elapsed[label] = time.monotonic() - started
    for copy, suites in traced.items():
        for key, (outcome, evidence) in suites.items():
            ordinary, audit, repeat = (runs[label][copy][key] for label in modes)
            if any(outcome != pair[0] for pair in (ordinary, audit, repeat)):
                differences.append([copy, key, "outcome changed"])
            if (evidence.get("status") != "complete" or repeat[1].get("status") != "complete"
                    or evidence.get("dependencies") != repeat[1].get("dependencies")):
                differences.append([copy, key, "kernel coverage missing or dependency sets changed"])
            if not audit[1].get("stream_count") or audit[1].get("errors"):
                differences.append([copy, key, "audit-only observations incomplete"])
            gap = sorted(set(evidence.get("dependencies", ())) - set(audit[1].get("dependencies", ())))
            if gap:
                kernel_only.setdefault(copy, {})[key] = gap
    return {"elapsed_seconds": elapsed, "differences": differences, "kernel_only_paths": kernel_only}


def runner(config, output, enable_narrow):
    base = Path(config["base"]).resolve(strict=True)
    head = config["commit"]
    preserved = config.get("preserved", {})
    if not re.fullmatch(r"[a-f0-9]{40}|[a-f0-9]{64}", head):
        raise EvidenceError("proof commit must be an exact object ID")
    if output == base or base in output.parents:
        raise EvidenceError("proof logs must be outside BASE")
    output.mkdir(parents=True)
    inventory = inventory_from_lists(config["inventory"], config.get("expected", {}))
    core = core_suites(base, inventory)
    old, algorithm = verify_base(base, head, preserved)
    identity = proof_identity(base, inventory, preserved)
    input_hashes = {str(path): file_hash(Path(path)) for path in config["inventory"]}
    if config.get("inventory_sha256") != input_hashes:
        raise EvidenceError("proof inventory files are not pinned or have changed")
    identity["inventory_sources"] = list(input_hashes.values())
    reds = approved_reds(HERE / "proof_main_reds.json")
    timeout = float(config["timeout"])
    if not 0 < timeout < float("inf"):
        raise EvidenceError("timeout must be positive and finite")
    proof = config["proof"]
    if not isinstance(proof, str) or not proof:
        raise EvidenceError("missing proof identity")

    package = config.get("package")
    templates = {"BASE": base}
    entries = {"BASE": old}
    selection = {"mode": "FULL", "suites": sorted(inventory), "expected_missing": [],
                 "paths": {}, "full_reasons": ["main full proof"]}
    model = None
    if package is None:
        if config["kind"] != "main-full" or git(base, "symbolic-ref", "--short", "HEAD").strip() != b"main":
            raise EvidenceError("map publication requires an unchanged main BASE")
    else:
        if config["kind"] != "package":
            raise EvidenceError("invalid package proof kind")
        new = output / "package-template"
        current, changes = materialize(base, new, package, old, algorithm)
        templates["NEW"], entries["NEW"] = new, current
        trust_path = config.get("trusted_record")
        map_path = config.get("measured_map")

        def get_map():
            if not trust_path or not map_path:
                raise EvidenceError("missing trusted main-proof record or map")
            trust = json.loads(Path(trust_path).read_bytes())
            if enable_narrow and trust.get("calibrated_identity") != digest(canonical(identity)):
                raise EvidenceError("calibration for the proof environment is unpinned")
            return load_map(base, Path(map_path), trust, identity, inventory, head)

        selection, model = select(base, new, old, current, changes, core, get_map)
        selection["changes"] = {
            path: {"operation": operation,
                   "BASE": asdict(old[path]) if path in old else None,
                   "NEW": asdict(current[path]) if path in current else None}
            for path, operation in changes.items()
        }
        selection["renames"] = package.get("renames", [])
        selection["map_proof"] = model["metadata"]["proof"] if model else None

    novel = set(selection["expected_missing"])
    full_suite_keys = set(inventory) | novel
    planned = set(selection["suites"])
    compare_expected = {key: (rule.get("count"), rule.get("skipped", 0))
                        for key, rule in inventory.items()}
    if model:
        compare_expected.update({key: (row["outcome"]["count"], row["outcome"]["skipped"])
                                 for key, row in model["suites"].items()})
    narrow = enable_narrow and selection["mode"] == "NARROW"
    actual = planned if narrow else full_suite_keys
    phase = "selected" if narrow else "full"
    record = {"proof": proof, "head": head, "identity": identity, "selection": selection,
              "phase": phase, "shadow": package is not None and not enable_narrow,
              "executed": sorted(actual), "omitted_by_selection": sorted(full_suite_keys - planned),
              "config_sha256": digest(canonical(config)), "status": "running"}
    put(output / "proof.json", record)
    started = time.monotonic()
    results = run_pair(templates, output / phase, actual, entries, novel, timeout, proof,
                       recording=not narrow, inventory=inventory)

    def evaluate(keys, run):
        outcomes = [{key: pair[0] for key, pair in run[copy].items()} for copy in ("BASE", "NEW")]
        return compare(keys, *outcomes, compare_expected, novel, reds)

    if package is not None:
        verdict = evaluate(actual, results)
        if narrow and verdict["full_reasons"]:
            record["selected_verdict"] = verdict
            record["status"] = "escalating"
            put(output / "proof.json", record)
            results = run_pair(templates, output / "full", full_suite_keys, entries, novel,
                               timeout, proof, recording=True, inventory=inventory)
            phase = "full"
            actual = full_suite_keys
            verdict = evaluate(actual, results)
        elif not narrow and selection["mode"] == "NARROW":
            record["selected_verdict"] = evaluate(planned, results)
        record["verdict"] = verdict

    if phase == "full":
        recorded_elapsed = time.monotonic() - started
        if package is None and config.get("calibrate") is True:
            calibration = calibrate(templates, output / "calibration", actual, entries,
                                    timeout, proof, results, inventory)
            calibration["elapsed_seconds"]["recorded"] = recorded_elapsed
            record["calibration"] = calibration
        for copy, results_for_copy in results.items():
            folder = output / "full" / copy
            metadata = {"proof": proof, "copy": copy, "kind": config["kind"], "commit": head,
                        "package": package["sha256"] if copy == "NEW" else None,
                        "identity": identity}
            record.setdefault("map_candidates", {})[copy] = publish(
                folder, metadata, inventory, results_for_copy, reds
            )
    record["phase"] = phase
    record["executed"] = sorted(actual)
    record["elapsed_seconds"] = time.monotonic() - started
    record["status"] = "complete"
    put(output / "proof.json", record)
    for check in ("selected_verdict", "verdict"):
        for notice in record.get(check, {}).get("owner_notices", []):
            print(notice["message"], file=sys.stderr)
    if package is None:
        return 0 if record["map_candidates"]["BASE"] else 1
    return 1 if record["verdict"]["full_reasons"] else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="JSON proof configuration")
    parser.add_argument("logs", type=Path, help="new directory for per-invocation evidence and proof.json")
    parser.add_argument("--enable-narrow", action="store_true", help="enable measured selection after calibration")
    args = parser.parse_args(argv)
    output = args.logs.resolve()
    existed = output.exists()
    try:
        return runner(json.loads(args.config.read_bytes()), output, args.enable_narrow)
    except (ValueError, OSError, KeyError, TypeError, RuntimeError, subprocess.SubprocessError) as exc:
        if not existed and output.is_dir():
            put(output / "proof.json",
                {"selection": {"mode": "FULL", "full_reasons": [str(exc)]}, "status": "blocked"})
        print(f"FULL: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
