"""Identity shared by Step 1 trial history and generation provenance."""

import re
import json
from uuid import NAMESPACE_URL, uuid4, uuid5


_RUN_ID = re.compile(r"step1_[0-9a-f]{32}")


def new_step1_run_id():
    return f"step1_{uuid4().hex}"


def is_step1_run_id(run_id):
    return isinstance(run_id, str) and _RUN_ID.fullmatch(run_id) is not None


def checkpoint_step1_run_id(checkpoint_run_id):
    """Read an identity carried by a validated checkpoint run ID."""
    run_id = checkpoint_run_id.rsplit("--", 1)[-1]
    return run_id if is_step1_run_id(run_id) else None


def legacy_checkpoint_step1_run_id(checkpoint_uri, study_name):
    """Name the old checkpoint and selected study without claiming legacy rows."""
    identity = json.dumps([checkpoint_uri, study_name])
    return f"step1_{uuid5(NAMESPACE_URL, identity).hex}"
