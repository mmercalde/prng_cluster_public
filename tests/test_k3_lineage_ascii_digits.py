"""K3's practice lineage suffix uses three ASCII decimal digits."""

import pytest

from scripts.stage_release import _lineage_ok


@pytest.mark.parametrize(
    "digit",
    [
        pytest.param(chr(start + offset), id=f"{name}-U+{start + offset:04X}")
        for name, start in (
            ("arabic-indic", 0x0660),
            ("extended-arabic-indic", 0x06F0),
            ("devanagari", 0x0966),
            ("fullwidth", 0xFF10),
        )
        for offset in range(10)
    ],
)
@pytest.mark.parametrize("position", (0, 1, 2), ids=("first", "second", "third"))
def test_rejects_non_ascii_lineage_digit(digit, position):
    suffix = "123"
    suffix = suffix[:position] + digit + suffix[position + 1:]
    assert not _lineage_ok(f"practice-k3t-L{suffix}", "k3t")


@pytest.mark.parametrize("suffix", ("000", "001", "123", "999"))
def test_accepts_ascii_lineage(suffix):
    assert _lineage_ok(f"practice-k3t-L{suffix}", "k3t")
