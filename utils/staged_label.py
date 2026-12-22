"""Replace unreleased staged version names with a timestamp-only label (REV9 section 5.8.1).
Per the owner's 2026-12-11 09:17 ruling, staged file names hold unreleased draw values and stay out of logs.
Emit staged-<8digits>T<12digits>Z unless release is literally True; print the name only after release."""

from __future__ import annotations

import re

__all__ = [
    "StagedLabelError",
    "label_matches",
    "name_for_output",
    "staged_label",
]

# Copied from utils/dataset_publication.py:58 so this module stays stdlib-only.
_VERSION_NAME_RE = re.compile(
    r"daily3-([0-9]{8}T[0-9]{12}Z)-([0-9a-f]{12})(?:\.json)?",
    re.ASCII,
)
_ERROR_NOT_A_VERSION_NAME = "NOT_A_VERSION_NAME"


class StagedLabelError(ValueError):
    """Raised when an input is not a valid staged version id or file name."""


def staged_label(name: str) -> str:
    """Return staged-<8digits>T<12digits>Z derived solely from the name's timestamp."""
    if not isinstance(name, str):
        raise StagedLabelError(_ERROR_NOT_A_VERSION_NAME)
    match = _VERSION_NAME_RE.fullmatch(name)
    if match is None:
        raise StagedLabelError(_ERROR_NOT_A_VERSION_NAME)
    timestamp = match.group(1)
    return f"staged-{timestamp}"


def name_for_output(name: str, released: object) -> str:
    """Return name unchanged only when released is literally True; otherwise return its label."""
    label = staged_label(name)
    if released is True:
        return name
    return label


def label_matches(label: object, name: str) -> bool:
    """Return True when label is exactly the staged label of name."""
    expected = staged_label(name)
    return isinstance(label, str) and label == expected
