#!/usr/bin/env python3
"""
utils/step2_input_check.py -- fail-closed binding of Step 2's survivor input to its
published generation (Step 2 repair C1; Ch3 audit F1, F2; BACKLOG.md §12 D3.0-B:
"Do not invoke the legacy converter").

Step 2 never converts and never writes the survivor file. It accepts its input only if:

  1. <root>/bidirectional_survivors_binary.npz exists and is a SYMLINK whose link text is
     exactly the finalizer's compatibility alias
     ".s172_accumulator/current/bidirectional_survivors_binary.npz"
     (utils/run_finalizer.py _bootstrap_root_aliases);
  2. the accumulator's current pointer passes the finalizer's own tip validation
     (run_finalizer._validate_current_pointer: a relative direct child of generations/,
     named <generation_id>--<sidecar_sha256>, whose stored provenance.json hashes to that
     sha256 and claims that generation_id);
  3. the alias resolves to the generation's canonical NPZ, a regular file;
  4. sha256(that NPZ) == the sidecar's artifact_sha256;
  5. every --also-copy PATH (for example the localhost ramdisk copy the trials read) is a
     regular file whose sha256 equals the same artifact_sha256.

The validators and names are the finalizer's, imported, not restated. Read-only: nothing
is written, converted, copied or repaired.

CLI (from the tree root):  python3 -m utils.step2_input_check --root . [--also-copy PATH]...
  exit 0: one JSON line on stdout (generation_id, artifact_sha256, sidecar_sha256,
          row_count, run_id, npz_realpath, copies_checked)
  exit 3: the input is refused; the reason is on stderr
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Iterable

from utils.run_finalizer import (
    ACCUMULATOR_DIRNAME,
    BINARY_NPZ_NAME,
    CANONICAL_NPZ_NAME,
    CURRENT_POINTER_NAME,
    RunFinalizerError,
    _read_sidecar,
    _sha256_file,
    _validate_current_pointer,
)

EXIT_REFUSED = 3


class Step2InputError(RuntimeError):
    """Step 2's survivor input is not bound to a published generation."""


def verify_step2_input(root: Path, also_copies: Iterable[Path] = ()) -> dict:
    root = Path(root)
    alias = root / BINARY_NPZ_NAME
    expected_link = f"{ACCUMULATOR_DIRNAME}/{CURRENT_POINTER_NAME}/{BINARY_NPZ_NAME}"

    if not os.path.lexists(alias):
        raise Step2InputError(f"{alias} does not exist. Step 2 does not convert; publish the "
                              f"generation with the finalizer (Step 1).")
    if not os.path.islink(alias):
        raise Step2InputError(f"{alias} is a regular file, not the finalizer's symlink. Step 2 "
                              f"does not convert or accept an unbound NPZ (Ch3 audit F1/F2).")
    link = os.readlink(alias)
    if link != expected_link:
        raise Step2InputError(f"{alias} links to {link!r}, expected {expected_link!r}.")

    try:
        gen_dir = _validate_current_pointer(root / ACCUMULATOR_DIRNAME)
        sidecar, _raw, sidecar_sha = _read_sidecar(gen_dir)
    except RunFinalizerError as exc:
        raise Step2InputError(f"generation validation failed: {exc}") from exc

    artifact = gen_dir / CANONICAL_NPZ_NAME
    if os.path.islink(artifact) or not artifact.is_file():
        raise Step2InputError(f"{artifact} is not a regular file.")
    if os.path.realpath(alias) != os.path.realpath(artifact):
        raise Step2InputError(f"{alias} resolves to {os.path.realpath(alias)}, not to the "
                              f"current generation's {artifact}.")

    want = sidecar["artifact_sha256"]
    got = _sha256_file(artifact)
    if got != want:
        raise Step2InputError(f"{artifact} hashes to {got}, but the sidecar's artifact_sha256 "
                              f"is {want}. The published NPZ was modified; refusing.")

    checked = []
    for copy in also_copies:
        copy = Path(copy)
        if os.path.islink(copy) or not copy.is_file():
            raise Step2InputError(f"copy {copy} is missing or not a regular file.")
        c = _sha256_file(copy)
        if c != want:
            raise Step2InputError(f"copy {copy} hashes to {c}, not the generation's {want}. "
                                  f"A stale or foreign copy would be scored; refusing.")
        checked.append(str(copy))

    return {
        "generation_id": sidecar["generation_id"],
        "artifact_sha256": want,
        "sidecar_sha256": sidecar_sha,
        "row_count": sidecar["row_count"],
        "run_id": sidecar["run_id"],
        "npz_realpath": os.path.realpath(artifact),
        "copies_checked": checked,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Fail-closed Step 2 input binding check.")
    ap.add_argument("--root", required=True, help="the run tree root")
    ap.add_argument("--also-copy", action="append", default=[], metavar="PATH",
                    help="a copy that must hash to the generation's artifact_sha256")
    args = ap.parse_args(argv)
    try:
        ident = verify_step2_input(Path(args.root), [Path(p) for p in args.also_copy])
    except Step2InputError as exc:
        print(f"STEP2 INPUT REFUSED: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    print(json.dumps(ident, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
