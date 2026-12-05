"""utils/discovery_boundary.py - the discovery-boundary refusal for the Step 1 cheap screen.

Owner 2026-12-04 04:02 "#4 i agree": discovery play reads [0, 4402) only
(logs/e2e_session/OWNER_RULING_s90_landing_20261204.txt; docs/TODO_CONSOLIDATED.md row
"Discovery boundary"). Team Alpha (Claude). Task s95a.

The number lives in configs/discovery_boundary.json, never here. The file also names the draw
history the boundary was decided on (sha256 and record count): a row index means nothing
without the history it indexes.

WHEN IT RUNS
  Only when Step 1 runs with a screen objective (screen_hits / screen_rank). It is called once
  from MultiGPUCoordinator.optimize_window, after the screen plan and the hooked anchor domain
  are resolved and before the search (no study, no trial, no sieve). A run without a screen
  objective never calls it. There is no switch that turns it off for a screen run.

WHAT IT REFUSES (each refusal names the index and the limit)
  * the settings file missing, unreadable, malformed, or naming another draw history;
  * [s95c] a loaded history with more rows than end_exclusive. Discovery is given the prefix
    file [0, end_exclusive) cut by scripts/make_discovery_prefix.py, never the full history,
    so no reader in the process (the full parse, the last-row load, the post-search
    train/holdout copies) can see a row past the boundary. The settings file (schema v2) names
    the prefix as draw_history; the full history it was cut from is source_history, kept as
    provenance only: a screen run on it is refused here, with the tool named;
  * selection_end_max > end_exclusive (bounds every selection block and every draw value the
    screen grades: ScreenPlan.check_block and ScreenPlan.draw_value);
  * any sieve window or selection block reachable by an allowed (window size, session option,
    anchor) that has an index >= end_exclusive (traced over the hooked anchor domain, the same
    domain check_window_choice enforces per trial before the sieve);
  * a Step 0 (TRSE) context file present on the path the search will read whose recorded
    history runs past end_exclusive (Rule A reads it to set the window-size ceiling).

THE ONLY SOURCE [s95e]
  configs/discovery_boundary.json (SETTINGS_PATH) is the only file read. No environment
  variable, CLI flag or other file can supply or widen the boundary: this module reads no
  environment (attack s95x A1-A3 removed TFM_DISCOVERY_BOUNDARY_EXTRA). Test suites point the
  module attribute SETTINGS_PATH at their fixture file inside their own process; no
  production entry point sets it. Without a match the run is refused.

ENTRY ADMISSION [s95f] (Beta R1 Q2) [s95g] (Beta R3 Q1)
  window_optimizer.main calls admit_prefix_file on a screen run before the P0.5 dataset gate.
  In order: the publication alias and pointer are refused by name (nothing opened); the path
  is os.stat'ed (no open) and anything that is not a regular file of exactly
  draw_history.size_bytes bytes is refused (nothing opened, no byte read); only then is the
  file opened, at most size_bytes + 1 bytes are read and hashed, and the sha256 must be
  draw_history.sha256 (a same-size file with other bytes is hashed and refused; nothing is
  decoded). The later checks are unchanged.

STUDY BINDING [s95c]
  enforce_screen_run returns the settings file's sha256; the call site appends it and the
  dataset sha256 to the screen study tag, so a resumed bayesian screen study created on another
  dataset or another boundary file is refused by screen_study_check before its first sieve.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional, Sequence, Tuple

SCHEMA = "tfm.discovery_boundary.v2"     # [s95c] v1 named the full history; refused
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SETTINGS_PATH = os.path.join(_ROOT, "configs", "discovery_boundary.json")
PREFIX_TOOL = "scripts/make_discovery_prefix.py"


class DiscoveryBoundaryError(ValueError):
    """A screen run that could read a draw outside the discovery boundary. Never adjusted."""


def _is_int(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def load_settings(path: str) -> Dict[str, Any]:
    """Read and validate one settings file. Fail closed on anything missing or malformed."""
    import hashlib
    try:
        with open(path, "rb") as f:
            raw = f.read()
        obj = json.loads(raw.decode("utf-8"))
    except (OSError, ValueError, RecursionError) as exc:
        raise DiscoveryBoundaryError(
            f"discovery boundary: settings file {path!r} missing or unreadable ({exc}); "
            f"a screen run is refused without it") from exc
    if not isinstance(obj, dict) or obj.get("schema") != SCHEMA:
        raise DiscoveryBoundaryError(f"discovery boundary: {path!r} is not schema {SCHEMA}")
    end = obj.get("end_exclusive")
    if not _is_int(end) or end < 1:
        raise DiscoveryBoundaryError(f"discovery boundary: {path!r} end_exclusive {end!r} "
                                     f"is not an int >= 1")
    dh = obj.get("draw_history")
    if (not isinstance(dh, dict) or not isinstance(dh.get("sha256"), str)
            or len(dh["sha256"]) != 64 or not _is_int(dh.get("record_count"))):
        raise DiscoveryBoundaryError(f"discovery boundary: {path!r} draw_history needs sha256 "
                                     f"(64 hex) and record_count (int)")
    if not _is_int(dh.get("size_bytes")) or dh["size_bytes"] < 1:
        # [s95g] Beta R3 Q1: the entry admission refuses on size before it opens the file
        raise DiscoveryBoundaryError(f"discovery boundary: {path!r} draw_history needs "
                                     f"size_bytes (int >= 1, the prefix file's byte size)")
    if end > dh["record_count"]:
        raise DiscoveryBoundaryError(f"discovery boundary: {path!r} end_exclusive {end} > "
                                     f"record_count {dh['record_count']}")
    src = obj.get("source_history")
    if src is not None and (not isinstance(src, dict) or not isinstance(src.get("sha256"), str)
                            or len(src["sha256"]) != 64 or not _is_int(src.get("record_count"))
                            or src["record_count"] < end):
        raise DiscoveryBoundaryError(f"discovery boundary: {path!r} source_history needs sha256 "
                                     f"(64 hex) and record_count (int >= end_exclusive)")
    obj["_path"] = path
    obj["_sha256"] = hashlib.sha256(raw).hexdigest()
    return obj


def _names(settings: Dict[str, Any], sha256: str, record_count: int,
           key: str = "draw_history") -> bool:
    dh = settings.get(key)
    if dh is None:
        return False
    return dh["sha256"].lower() == str(sha256).lower() and dh["record_count"] == record_count


def resolve_settings(dataset_sha256: str, record_count: int) -> Dict[str, Any]:
    """The settings that govern the loaded history, or a refusal."""
    committed = load_settings(SETTINGS_PATH)
    if _names(committed, dataset_sha256, record_count):
        return committed
    if _names(committed, dataset_sha256, record_count, "source_history"):
        return committed     # provenance only: refused by the prefix check in enforce_screen_run
    raise DiscoveryBoundaryError(
        f"discovery boundary: the loaded draw history (sha256 {dataset_sha256}, "
        f"{record_count} rows) is not the history {SETTINGS_PATH} was decided on "
        f"(sha256 {committed['draw_history']['sha256']}, "
        f"{committed['draw_history']['record_count']} rows); refused")


def _refuse(what: str, index: int, end: int, path: str) -> None:
    raise DiscoveryBoundaryError(
        f"discovery boundary: {what} reaches draw index {index}, outside [0, {end}) "
        f"({path}); refused before any study, trial or sieve")


def trace_reachable(plan, domain, end: int, path: str = "") -> Dict[str, Any]:
    """Every index the screen run can read, traced; refuse the first one >= end.
    Returns a summary of the largest indices found."""
    if plan.selection_end_max > end:
        _refuse(f"screen selection_end_max {plan.selection_end_max} (exclusive end of every "
                f"selection block)", plan.selection_end_max - 1, end, path)
    from utils.window_anchor_domain import WindowAnchorDomainError
    gap = plan.settings["selection_gap"]
    draws = plan.settings["selection_draws"]
    max_win, max_sel, n_pairs = -1, -1, 0
    for opt in domain.session_options:
        comb = plan.combined_by_option[tuple(sorted(opt))]
        for ws in range(int(domain.window_size_min), int(domain.window_size_max) + 1):
            try:
                lo, hi = domain.effective_range(ws, list(opt))
            except WindowAnchorDomainError:
                continue                  # no trial can run here: check_window_choice refuses
            n_pairs += 1
            if lo < 0:
                _refuse(f"anchor {lo} (window_size {ws}, sessions {list(opt)})", lo, end, path)
            c_last = comb[hi + ws - 1]    # comb is increasing: the highest anchor is the worst
            if c_last >= end:
                _refuse(f"sieve window anchor {hi}, window_size {ws}, sessions {list(opt)}",
                        c_last, end, path)
            s1 = c_last + 1 + gap + draws
            if s1 > end:
                _refuse(f"selection block [{c_last + 1 + gap}, {s1}) of anchor {hi}, "
                        f"window_size {ws}, sessions {list(opt)}", s1 - 1, end, path)
            max_win, max_sel = max(max_win, c_last), max(max_sel, s1 - 1)
    return {"max_window_index": max_win, "max_selection_index": max_sel,
            "window_choices_traced": n_pairs}


def check_trse_context(trse_context_file: Optional[str], end: int) -> Optional[int]:
    """A Step 0 context the search would read must not be built on draws past the boundary.
    Returns the context's record count, or None when no file is read (empty or absent path)."""
    if not trse_context_file or not os.path.exists(trse_context_file):
        return None
    try:
        with open(trse_context_file) as f:
            ctx = json.load(f)
        n = ctx["context_identity"]["dataset"]["record_count"]
    except Exception as exc:                                    # noqa: BLE001
        raise DiscoveryBoundaryError(
            f"discovery boundary: Step 0 context {trse_context_file!r} is present but its "
            f"draw horizon cannot be read ({type(exc).__name__}: {exc}); pass "
            f"--trse-context '' for a screen run") from exc
    if not _is_int(n) or n > end:
        raise DiscoveryBoundaryError(
            f"discovery boundary: Step 0 context {trse_context_file!r} was built on "
            f"{n!r} rows, reaching draw index {n - 1 if _is_int(n) else n!r}, outside [0, {end})"
            f"; Rule A reads it to set the window-size ceiling. Pass --trse-context '' for a "
            f"screen run")
    return n


def admit_prefix_file(dataset_arg: str) -> Dict[str, Any]:
    """[s95f] Beta X-DISCOVERY-BOUNDARY R1 Q2; [s95g] R3 Q1: prefix admission at the entry point.

    Called by window_optimizer.main on a screen run only, before the P0.5 dataset gate. The
    settings file (SETTINGS_PATH, the only source) is the only file read before step 3.
      1. the publication alias and pointer are refused by name (P0.5 would swap in the file
         the pointer names): nothing opened;
      2. os.stat (no open): anything that is not a regular file, or whose size is not
         draw_history.size_bytes, is refused: nothing opened, no byte read. A full
         publication and any renamed over-limit copy stop here;
      3. only a regular file of exactly size_bytes bytes is opened; at most size_bytes + 1
         bytes are read, in binary, and hashed. No JSON is decoded, no row is looked at. It
         is refused unless the sha256 is draw_history.sha256 (and the bytes read are exactly
         size_bytes: a file that grew after step 2 is refused too).
    The later check in optimize_window (enforce_screen_run) still runs."""
    import hashlib
    import stat as _stat
    from miner.dataset_authority import LEGACY_ALIAS_NAME, POINTER_MANIFEST_NAME
    s = load_settings(SETTINGS_PATH)
    dh = s["draw_history"]
    want = dh["size_bytes"]
    path = os.path.abspath(dataset_arg)
    tail = (f"A screen run is admitted only on the prefix [0, {s['end_exclusive']}) that "
            f"{s['_path']} names (sha256 {dh['sha256']}, {want} bytes, {dh['record_count']} "
            f"rows), cut by {PREFIX_TOOL}")
    for name in {os.path.basename(path), os.path.basename(os.path.realpath(path))}:
        if name in (LEGACY_ALIAS_NAME, POINTER_MANIFEST_NAME):
            raise DiscoveryBoundaryError(
                f"discovery boundary: --lottery-file {dataset_arg!r} is the publication "
                f"{'alias' if name == LEGACY_ALIAS_NAME else 'pointer'} ({name}); the run "
                f"would resolve it to the full history. {tail}. Refused by name: the file was "
                f"not opened")
    try:
        st = os.stat(path)
    except OSError as exc:
        raise DiscoveryBoundaryError(
            f"discovery boundary: --lottery-file {dataset_arg!r} cannot be stat'ed ({exc}). "
            f"Refused: the file was not opened") from exc
    if not _stat.S_ISREG(st.st_mode):
        raise DiscoveryBoundaryError(
            f"discovery boundary: --lottery-file {dataset_arg!r} is not a regular file. "
            f"{tail}. Refused: the file was not opened")
    if st.st_size != want:
        raise DiscoveryBoundaryError(
            f"discovery boundary: --lottery-file {dataset_arg!r} is {st.st_size} bytes, not "
            f"the prefix's {want} bytes. {tail}. Refused on size: the file was not opened and "
            f"no byte of it was read")
    h = hashlib.sha256()
    n = 0
    try:
        with open(path, "rb") as f:
            while n <= want:
                chunk = f.read(min(1 << 20, want + 1 - n))
                if not chunk:
                    break
                h.update(chunk)
                n += len(chunk)
    except OSError as exc:
        raise DiscoveryBoundaryError(
            f"discovery boundary: --lottery-file {dataset_arg!r} could not be read ({exc}). "
            f"Refused: nothing decoded") from exc
    sha = h.hexdigest()
    if n != want or sha != dh["sha256"].lower():
        what = (f"its size changed after the size check ({n} bytes read, {want} expected)"
                if n != want else "the same size as the prefix but other bytes")
        raise DiscoveryBoundaryError(
            f"discovery boundary: --lottery-file {dataset_arg!r} has sha256 {sha} over {n} "
            f"bytes: {what}. {tail}. Refused after hashing: {n} bytes were read in binary and "
            f"hashed; nothing was decoded")
    return {"admitted_path": path, "admitted_sha256": sha, "admitted_size_bytes": n,
            "end_exclusive": s["end_exclusive"], "record_count": dh["record_count"],
            "settings_file": s["_path"], "settings_sha256": s["_sha256"]}


def enforce_screen_run(plan, domain, trse_context_file: Optional[str]) -> Dict[str, Any]:
    """The one call. Settings and identity first, then every traced reader."""
    if plan is None or domain is None:
        raise DiscoveryBoundaryError("discovery boundary: screen run with no plan or no anchor "
                                     "domain resolved; refused")
    if str(domain.dataset_sha256).lower() != str(plan.dataset_sha256).lower():
        raise DiscoveryBoundaryError(
            f"discovery boundary: anchor domain sha256 {domain.dataset_sha256} != screen plan "
            f"sha256 {plan.dataset_sha256}; refused")
    n_rows = len(plan.sessions_by_row)
    s = resolve_settings(plan.dataset_sha256, n_rows)
    end = s["end_exclusive"]
    if n_rows > end:
        raise DiscoveryBoundaryError(
            f"discovery boundary: the loaded draw history has {n_rows} rows (sha256 "
            f"{plan.dataset_sha256}), more than end_exclusive {end} ({s['_path']}); discovery "
            f"must be given the prefix file [0, {end}) cut by {PREFIX_TOOL}, never the full "
            f"history; refused before any study, trial or sieve")
    rec = trace_reachable(plan, domain, end, s["_path"])
    rec["trse_context_rows"] = check_trse_context(trse_context_file, end)
    rec.update(end_exclusive=end, settings_file=s["_path"],
               draw_history_sha256=s["draw_history"]["sha256"], settings_sha256=s["_sha256"],
               dataset_sha256=plan.dataset_sha256)
    return rec
