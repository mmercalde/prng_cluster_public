"""[ITEM 6 LANE C] Step 0 switch b: `--rule-a-cap on|off`.

Rule A (TRSE, S121) narrows Step 1's window_size ceiling to 32 when the Step 0 context says
`short_persistence` with confidence >= 0.70 and a stable regime. It lives in two places:
the single-process Optuna path (window_optimizer_bayesian.py, `run_optimization`) and the
n_parallel partition worker (window_optimizer_integration_final.py, `_partition_worker`).

`on` (default, today): Rule A runs exactly as before; nothing here runs, nothing is recorded.
`off`: Rule A still runs and prints its own lines (its text is pinned byte-for-byte by
tests/test_step0_trse_repair.py G9-diff), then the ceiling it set is put back to the value
it had just before Rule A, in BOTH paths, and the run records that the cap was off.
So `off` is exactly "the bounds Step 1 would use with no Rule A", nothing else changes.

A search opened with the cap off carries `search_space.rule_a_cap = "off"`, so it has its
own search id and digest; a run with the other setting refuses it (same rule as the
skip-delivery and anchor-domain switches). With the cap on the key is absent, so every
existing search digest is unchanged.

Using `off` on a counted run changes the S122 Rule A policy and is the owner's call
(docs/TODO_CONSOLIDATED.md section 3(b), "Step 0 (TRSE) two switches").
"""

from typing import Any, Mapping, Optional

RULE_A_CAP_ON = "on"
RULE_A_CAP_OFF = "off"
RULE_A_CAP_CHOICES = (RULE_A_CAP_ON, RULE_A_CAP_OFF)
RULE_A_CAP_DEFAULT = RULE_A_CAP_ON
RULE_A_CAP_PARAM = "rule_a_cap"            # manifest default_params key (WATCHER)
RULE_A_CAP_SEARCH_KEY = "rule_a_cap"       # utils/step1_search_ledger.py search_space key
RULE_A_CAP_RESULT_KEY = "rule_a_cap"       # results file / optimal_window_config.json key


class RuleACapError(ValueError):
    """A value that is not exactly 'on' or 'off' (None/absent counts as the default 'on')."""


def validate_rule_a_cap(value: Any, where: str = "rule_a_cap") -> str:
    """The one validator. None (absent, manifest null) is the default 'on'. Only the exact
    strings 'on' and 'off' are accepted; anything else (True, '', 'OFF', 0) is refused,
    never read as a default."""
    if value is None:
        return RULE_A_CAP_DEFAULT
    if isinstance(value, str) and value in RULE_A_CAP_CHOICES:
        return value
    raise RuleACapError(f"{where}: rule_a_cap must be 'on' or 'off', got {value!r}")


def lift_rule_a_cap(bounds, pre_rule_a_max: int, log_prefix: str = "[TRSE]") -> dict:
    """Called only when the switch is off, right after the Rule A block. Puts the
    window_size ceiling back to the value it had before Rule A, prints one line, and
    returns the record. `bounds` is a SearchBounds (a mutable dataclass)."""
    after_rule_a = int(bounds.max_window_size)
    lifted = after_rule_a != int(pre_rule_a_max)
    if lifted:
        bounds.max_window_size = int(pre_rule_a_max)
        print(f"{log_prefix} Rule A cap OFF (--rule-a-cap off): window_size ceiling "
              f"{after_rule_a} -> {int(pre_rule_a_max)} (Rule A's narrowing not applied)")
    else:
        print(f"{log_prefix} Rule A cap OFF (--rule-a-cap off): Rule A did not narrow; "
              f"window_size ceiling {int(pre_rule_a_max)} unchanged")
    return {"setting": RULE_A_CAP_OFF,
            "rule_a_narrowed": lifted,
            "ceiling_by_rule_a": after_rule_a,
            "ceiling_applied": int(bounds.max_window_size)}


def run_record(path: str, effect: Optional[Mapping[str, Any]] = None) -> dict:
    """The record put on the results dict and optimal_window_config.json when off."""
    rec = {"setting": RULE_A_CAP_OFF, "switch": "--rule-a-cap off", "path": path}
    if effect is not None:
        rec["effect"] = dict(effect)
    else:
        rec["effect"] = None
        rec["effect_note"] = ("partition path: each partition prints its own "
                              "'[TRSE][Pn] Rule A cap OFF' line")
    return rec


def search_space_tag(value: Any, where: str = "presented_configuration") -> Optional[str]:
    """What a search opened with this setting records under search_space.rule_a_cap:
    'off' when off, None (key absent) when on."""
    return RULE_A_CAP_OFF if validate_rule_a_cap(value, where) == RULE_A_CAP_OFF else None


def search_mismatch(search_space: Any, value: Any, search_id: str = "?") -> Optional[str]:
    """None when the run's setting matches the search; otherwise the refusal text."""
    cap = validate_rule_a_cap(value, where="Step 1 child")
    recorded = search_space.get(RULE_A_CAP_SEARCH_KEY) if isinstance(search_space, dict) else None
    if cap == RULE_A_CAP_OFF and recorded != RULE_A_CAP_OFF:
        return (f"--rule-a-cap off: search {search_id} was opened with the cap on "
                f"(search_space.{RULE_A_CAP_SEARCH_KEY}={recorded!r}); open a separate "
                f"search with rule_a_cap: off")
    if cap == RULE_A_CAP_ON and recorded is not None:
        return (f"search {search_id} was opened with the Rule A cap off "
                f"(search_space.{RULE_A_CAP_SEARCH_KEY}={recorded!r}); a cap-on run may not "
                f"add trials to it")
    return None
