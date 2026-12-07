"""Shared helpers for the blind-test child doubles (task s38, unit T, item 7 Lane 1).

TEST DOUBLES ONLY. Nothing under agents/, utils/ or scripts/ imports this. No real draw value is
used anywhere: every pool and every row is synthetic.
"""
import hashlib
import json


def canon(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("ascii")


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def pool_for(arm_id: str, t: int, k: int = 100) -> list:
    """Deterministic synthetic pool of k distinct 3-digit values (no draw data)."""
    base = (int(sha(f"{arm_id}:{t}".encode())[:8], 16)) % 1000
    return sorted({(base + 7 * j) % 1000 for j in range(k)})


def argv_value(argv, *flags):
    for i, a in enumerate(argv):
        for fl in flags:
            if a == fl and i + 1 < len(argv):
                return argv[i + 1]
            if a.startswith(fl + "="):
                return a.split("=", 1)[1]
    return None
