"""B35 B8/P1: WATCHER runs Step 2 with its pin (owner 2026-12-22 3:12 PM, point 2).

Two checks, both for Step 2 only, both used by WatcherAgent.run_step:

- argv_carries_pin(cmd, script): before dispatch. The built Step 2 command must carry
  `--step2-config-mode pin` exactly once, and the launcher it runs must declare that flag in its
  parser. Anything else is refused with NOT_ROUTED_MSG (owner answer 4). Modelled on the Step 1
  check STEP1_SEARCH_ID_NOT_ROUTED (agents/watcher_agent.py, run_step).
- pair_error(before): after the launcher exits 0. The new optimal_scorer_config.json and its pin
  must match, read by the existing reader utils.step2_config.load_pinned (no second hash routine),
  and the pin must not be the one that was there before dispatch (owner answer 6, this one file
  only). Returns None when the pair checks out, else a reason text.

Nothing here decides reuse of an old Step 2 output (owner answer 2: left to H2) or turns on
step2_apply (owner answer 1: through the walk-forward gate's first case).
"""
from pathlib import Path
from typing import List, Optional

PIN_FLAG = "--step2-config-mode"
PIN_VALUE = "pin"
CONFIG_FILE = "optimal_scorer_config.json"
# The launcher's own case label for the flag (run_scorer_meta_optimizer.sh parser).
SCRIPT_CASE_LABEL = PIN_FLAG + ")"

NOT_ROUTED_KEY = "step2_pin_not_routed"
NOT_ROUTED_MSG = ("STEP2_PIN_NOT_ROUTED: the built Step 2 command does not carry "
                  "--step2-config-mode pin, or its launcher does not declare that flag. "
                  "A Step 2 run through WATCHER writes its pin; refused before dispatch.")
PAIR_KEY = "step2_pin_pair_unchecked"
PAIR_MSG_PREFIX = "STEP2_PIN_PAIR_UNCHECKED: "


def argv_carries_pin(cmd: List[str], script: Optional[str]) -> bool:
    """True only if cmd holds PIN_FLAG exactly once, followed by PIN_VALUE, no `--step2-config-mode=`
    token, and the script file declares the flag. A launcher without the flag would drop it."""
    toks = [str(t) for t in (cmd or [])]
    if toks.count(PIN_FLAG) != 1 or any(t.startswith(PIN_FLAG + "=") for t in toks):
        return False
    i = toks.index(PIN_FLAG)
    if i + 1 >= len(toks) or toks[i + 1] != PIN_VALUE:
        return False
    try:
        text = Path(script).read_text(errors="replace")
    except (OSError, TypeError, ValueError):
        return False
    return SCRIPT_CASE_LABEL in text


def _file_sha256(path: Path) -> Optional[str]:
    from utils.step2_config import sha256_file
    try:
        return sha256_file(path) if path.is_file() else None
    except OSError:
        return None


def snapshot(config: str = CONFIG_FILE) -> Optional[str]:
    """sha256 of the pin file now (None if absent or unreadable); taken before dispatch."""
    from utils.step2_config import pin_path_for
    return _file_sha256(pin_path_for(config))


def pair_error(before: Optional[str], config: str = CONFIG_FILE) -> Optional[str]:
    """None if the new config and its pin match (load_pinned) and the pin was rewritten by this
    run; otherwise the reason, prefixed PAIR_MSG_PREFIX."""
    try:
        from utils.step2_config import load_pinned, pin_path_for
        pin = pin_path_for(config)
        if not pin.is_file():
            return PAIR_MSG_PREFIX + f"no pin {pin} after a pin-mode Step 2 run"
        load_pinned(config, compare_current_space=False)
        after = _file_sha256(pin)
    except Exception as e:  # noqa: BLE001 -- any failure to read or match fails the step
        return PAIR_MSG_PREFIX + f"{type(e).__name__}: {e}"
    if after is None or (before is not None and after == before):
        return PAIR_MSG_PREFIX + f"the pin {pin} was not rewritten by this run"
    return None
