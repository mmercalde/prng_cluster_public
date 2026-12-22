import pytest

from scripts.stage_release import Refused, guard_root


@pytest.mark.parametrize(
    "stream_id",
    ["a", "a" * 64, "a_0-b"],
    ids=["one-character", "64-characters", "interior-underscore-and-hyphen"],
)
def test_guard_root_accepts_stream_id(tmp_path, stream_id):
    assert guard_root(tmp_path, stream_id)["root"] == tmp_path.resolve()


@pytest.mark.parametrize(
    "stream_id",
    ["a\n", "a\r", "a\r\n", "a\n\n", "\na", "a\nb", "", "a" * 65, "A", "\u0660"],
    ids=[
        "trailing-lf",
        "trailing-cr",
        "trailing-crlf",
        "trailing-double-lf",
        "leading-lf",
        "interior-lf",
        "empty",
        "65-characters",
        "uppercase",
        "non-ascii-digit",
    ],
)
def test_guard_root_refuses_stream_id(tmp_path, stream_id):
    with pytest.raises(Refused) as refused:
        guard_root(tmp_path, stream_id)
    assert str(refused.value) == (
        f"--stream-id {stream_id!r} does not match ^[a-z0-9][a-z0-9_-]{{0,63}}$"
    )
