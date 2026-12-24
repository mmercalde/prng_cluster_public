#!/usr/bin/env python3
"""Print Python version and urllib.robotparser source lines via inspect."""
from __future__ import annotations

import inspect
import sys
import urllib.robotparser


def _print_obj(label: str, obj: object) -> None:
    lines, start = inspect.getsourcelines(obj)
    print(f"=== {label} (start={start}) ===")
    for offset, line in enumerate(lines):
        print(f"{start + offset:4d}: {line}", end="")
    if lines and not lines[-1].endswith("\n"):
        print()


def main() -> int:
    print(f"sys.version: {sys.version}")
    print(f"robotparser_file: {inspect.getsourcefile(urllib.robotparser)}")
    _print_obj("RobotFileParser.can_fetch", urllib.robotparser.RobotFileParser.can_fetch)
    _print_obj("RuleLine.__init__", urllib.robotparser.RuleLine.__init__)
    _print_obj("RuleLine.applies_to", urllib.robotparser.RuleLine.applies_to)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
