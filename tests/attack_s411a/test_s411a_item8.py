"""s411a item 8: behaviour of a run that never meets a second process. Portable: runs on the base
59256bd (no d4 module) and on the package, so the same test measures both trees. Plain tests:
the assertions are the measured facts on the PACKAGE; on the base they record the old behaviour
(see ATTACK_s411a.md for both outcomes). CPU only. Nothing here measures hit rate."""
import os
import stat
import sys
from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TESTS))
sys.path.insert(0, str(TESTS.parent))
import test_step1_b123_published_trial_config as base      # noqa: E402
from test_step1_b123_published_trial_config import root, A   # noqa: E402,F401

HAS_D4 = (TESTS.parent / "utils" / "checkpoint_folder_lock.py").exists()


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores the mode bits")
def test_item8_unwritable_checkpoint_root_measured(root):
    """MEASUREMENT. PRNG_CHECKPOINT_ROOT exists but cannot be written (a read-only folder: a
    stand-in for a read-only remount or a full disk at run start, storage failures in scope).
    Base 59256bd (measured): trial 1 runs, its flushes fail non-fatally (D6.2 D2 tier), then the
    run raises a raw PermissionError. Package (measured): the run raises a raw PermissionError at
    its fresh lock point, BEFORE any trial; no named B148 cause in either text. HELD: the change
    only moves the same failure earlier. [s550a, Beta R5 Q7] With d4 the failure creating the
    checkpoint folder is now the storage refusal with its named B148 cause
    (CheckpointLockStorageError, checkpoint_lock_storage_error), still before any trial."""
    ro = root.tmp / "ro_ckpt"
    ro.mkdir()
    os.chmod(ro, stat.S_IRUSR | stat.S_IXUSR)
    root.legacy_checkpoint = False
    try:
        with root.mp.context() as m:
            m.setenv("PRNG_CHECKPOINT_ROOT", str(ro))
            try:
                c = root.run([(A, 4)])
                outcome = ("ran", c.get("status"), bool(c.get("published_generation_id")))
            except Exception as e:
                outcome = ("raised", type(e).__name__, "B148_CAUSE" in str(e), root.ordinals)
    finally:
        os.chmod(ro, stat.S_IRWXU)
    if HAS_D4:
        assert outcome == ("raised", "CheckpointLockStorageError", True, []), outcome
    else:
        assert outcome == ("raised", "PermissionError", False, [1]), outcome   # measured
