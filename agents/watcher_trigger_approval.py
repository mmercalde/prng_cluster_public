"""B129 Chapter 13 trigger authority, separate from routing and the replay fixture."""
from contextlib import contextmanager
from datetime import date, datetime, timezone
import fcntl
import hashlib
import json
import logging
import os
from pathlib import Path
from stat import S_ISREG
from uuid import uuid4

from agents.watcher_loop import (ChildJournal, StepHook, child_states, fsync_dir, is_practice_workspace,
                                 write_json_atomic)

from chapter_13_triggers import (
    APPROVAL_REQUEST_FILE, TRIGGER_HISTORY_FILE,
    WATCHER_APPROVAL_DIRECTORY as DIRECTORY,
    read_retrain_histories_policy, read_trigger_policy as load_policy,
    select_trigger_approver as selected,
)
import pool_contract as pool
from pool_contract import SESSIONS, time_order_key

logger = logging.getLogger(__name__)
POLICY = "watcher_policies.json"
SCOPE = "steps_3_5_6"
STEPS = [3, 5, 6]
FINAL = ("GRADED_HIT", "GRADED_MISS")
POLICY_UNAVAILABLE = "POLICY_UNAVAILABLE"
PERSON_UNAVAILABLE = "PERSON_ANSWER_UNAVAILABLE"
PERSON_REFUSALS = ("PERSON_REJECTED_DRAW", "PERSON_RETRAIN_APPROVED")
RETRY_DEFERRED = "RETRY_DEFERRED"
HISTORIES_PREPARING = "HISTORIES_PREPARING"
RETRAIN_REFUSED = "RETRAIN_REFUSED"
PROMOTION_UNFINISHED = "RETRAIN_PROMOTION_UNFINISHED"
EVIDENCE = ("cycle_id", "stream_id", "dataset_version", "dataset_sha256",
            "draw_id", "grade_id", "grade_state")
REFERENCES = ("grade_ref", "seal_ref", "seal_sha256", "receipt_ref", "receipt_sha256")
RETRYABLE = ("AUTHORITY_UNAVAILABLE", "RUN_BUSY", "HALTED", "CHILD_RUNNING",
             "REQUEST_RECEIPT_UNAVAILABLE", PROMOTION_UNFINISHED)


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def read_object(path):
    try:
        value = json.loads(Path(path).read_bytes())
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"Invalid JSON in {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def boot_id():
    value = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    if not value:
        raise ValueError("Empty boot identity")
    return value


GRADE_SOURCE = ("dataset_pointer", "sealed_ledger", "pool_grades", "primary_arm")
GRADE_IDENTITY = ("state", "arm_id", "record_sha256", "ledger_line", "membership_hit")


def _stream(source):
    return digest([os.path.abspath(source[key]) for key in GRADE_SOURCE[:-1]]
                  + [source["primary_arm"]])


def _grade_evidence(grade, cycle_id, stream_id):
    target = grade["target"]
    return {
        "cycle_id": cycle_id,
        "stream_id": stream_id,
        "dataset_version": grade["grading_version_id"],
        "dataset_sha256": grade["grading_dataset_sha256"],
        "draw_id": f"{target['date']}:{target['session']}",
        "grade_id": digest({key: grade.get(key) for key in GRADE_IDENTITY}),
        "grade_state": grade["state"],
    }


def grade_reference(cycle_id, sealed):
    """Bind the request to the grading source selected by Chapter 13."""
    grade = sealed.get("due_grade") or {}
    target = sealed.get("due_target") or {}
    if not (sealed.get("counted_due_new") is True and grade.get("state") in FINAL
            and grade.get("arm_id") == sealed.get("primary_arm")
            and all(target.get(key) for key in ("date", "session"))
            and grade.get("record_sha256") and grade.get("ledger_line") is not None
            and all(sealed.get(key) for key in GRADE_SOURCE + ("grading_version_id",
                                                              "grading_dataset_sha256"))):
        return None
    source = {key: os.path.realpath(sealed[key]) for key in GRADE_SOURCE[:-1]}
    source["primary_arm"] = sealed["primary_arm"]
    line = dict(grade, target=target, grading_version_id=sealed["grading_version_id"],
                grading_dataset_sha256=sealed["grading_dataset_sha256"])
    return dict(_grade_evidence(line, cycle_id, _stream(source)), **source)


def _grading_dataset(pointer):
    from miner.dataset_authority import resolve_pointer

    frozen = resolve_pointer(str(pointer))
    return frozen.version_id, frozen.sha256, pool.latest_draw_key(pool.load_rows(frozen.path))


def read_authority(root, request=None):
    """Re-read the governing counted line, bound to the request's source and time."""
    if request is None:
        return None
    binding = request.get("evidence")
    if not _evidence_valid(binding) or not all(
            isinstance(binding.get(key), str) and binding[key] for key in GRADE_SOURCE):
        return None
    if _stream(binding) != binding["stream_id"]:
        return None
    pointer, ledger, grades_path = (Path(binding[key]).resolve(strict=True)
                                    for key in GRADE_SOURCE[:-1])
    if any(path != Path(binding[key]) or not path.is_relative_to(root) or not path.is_file()
           for key, path in zip(GRADE_SOURCE, (pointer, ledger, grades_path))):
        return None
    version, dataset_sha, target = _grading_dataset(pointer)
    if target is None or f"{target[0]}:{target[1]}" != binding["draw_id"]:
        return None
    arm = binding["primary_arm"]
    grades = pool._read_grades(grades_path)
    line = pool.governing_grade(pool.key_grade_lines(grades, *target, arm, version, dataset_sha))
    if (line is None or line.get("schema") != pool.SCHEMA_GRADE
            or not pool.grade_shows_checked_seal(line)):
        return None
    graded_at = _answer_time(line.get("graded_at_utc"))
    if graded_at > _answer_time(request.get("created_at")):
        return None
    current = _grade_evidence(line, binding["cycle_id"], binding["stream_id"])
    if any(current[key] != binding[key] for key in EVIDENCE):
        return None

    receipt = pool.receipts_path(ledger).resolve(strict=True)
    if not receipt.is_relative_to(root) or not receipt.is_file():
        return None
    seal_key = (line["ledger_line"], line["line_sha256"])
    receipt_time = pool.read_receipts(receipt).get(seal_key)
    seal = next((obj for number, sha, obj, error in pool.read_ledger(ledger)
                 if not error and (number, sha) == seal_key), None)
    if not (receipt_time and isinstance(seal, dict) and seal.get("arm_id") == arm
            and seal.get("record_sha256") == line["record_sha256"]
            and all(seal.get("target", {}).get(key) == val
                    for key, val in zip(("date", "session"), target))):
        return None

    ordered = {}
    for row in pool.counted_view([row for row in grades if row.get("arm_id") == arm],
                                 {(arm, *target): line}):
        if pool.grade_shows_checked_seal(row):
            evidence = _grade_evidence(row, f"grade:{row['line_sha256']}", binding["stream_id"])
            ordered[evidence["draw_id"]] = evidence
    ordered[current["draw_id"]] = current
    history = sorted(ordered.values(), key=lambda row: _draw_order(row["draw_id"]))
    return {
        "current": dict(current, graded_at_utc=line["graded_at_utc"],
                        grade_ref=f"{grades_path}#{digest(line)}",
                        seal_ref=f"{ledger}#{seal_key[0]}", seal_sha256=seal_key[1],
                        receipt_ref=f"{receipt}#{seal_key[0]}",
                        receipt_sha256=digest([*seal_key, receipt_time])),
        "grades": history,
        "charges": [],
    }


def is_retrain(request):
    return request.get("action_required", "learning_loop") == "learning_loop"


def _legacy_pending(path):
    try:
        request = _person_record(path)
    except (OSError, ValueError, TypeError, RecursionError):
        return False  # The person-answer reader will hold and notify.
    if request is None:
        return False
    return (request.get("status") in ("pending", "processing", "processing_by_watcher", "approved")
            and is_retrain(request))


def person_draw(evidence):
    if isinstance(evidence, dict) and all(
            isinstance(evidence.get(key), str) and evidence[key] for key in ("stream_id", "draw_id")):
        return {key: evidence[key] for key in ("stream_id", "draw_id")}
    return None


def holds_request_or_approval(root):
    """Read the existing WATCHER store without initializing it."""
    directory = root / DIRECTORY
    try:
        try:
            requests = list((directory / "requests").iterdir())
        except FileNotFoundError:
            requests = []
        if any(path.suffix == ".json" for path in requests):
            return True
        state_path = directory / "state.json"
        try:
            if not S_ISREG(state_path.lstat().st_mode):
                return True
        except FileNotFoundError:
            pass
        return any(row.get("outcome") == "pending"
                   or row.get("launch", {}).get("outcome") in ("approved", "intent", "attention")
                   for row in _state(directory)["decisions"].values())
    except (OSError, ValueError, TypeError, AttributeError, RecursionError):
        return True


def _person_record(path):
    try:
        if not S_ISREG(path.lstat().st_mode):
            raise ValueError("Expected a regular Chapter 13 record")
        return read_object(path)
    except FileNotFoundError:
        return None


def _answer_time(value, *, archive=False):
    if not isinstance(value, str):
        raise ValueError("Expected a Chapter 13 answer time")
    if value.endswith("Z"):
        value = value[:-1] + "+00:00"
    stamp = datetime.fromisoformat(value)
    if stamp.tzinfo is None:
        if archive:
            # The WATCHER archive writer uses datetime.utcnow().isoformat().
            return stamp.replace(tzinfo=timezone.utc)
        raise ValueError("Expected timezone on Chapter 13 answer")
    return stamp


def _grading_time(grade):
    for field in ("graded_at_utc", "ingested_at"):
        try:
            return _answer_time(grade.get(field))
        except ValueError:
            continue
    return None


def _matching_answer(row, draw, graded_at, *, slot=False, archive=False):
    if not isinstance(row, dict):
        raise ValueError("Expected a Chapter 13 answer object")
    status = row.get("status")
    statuses = ("completed_by_cli", "failed_by_cli", "completed_by_watcher", "failed_by_watcher")
    action = row.get("action_required" if slot else "action")
    steps = row.get("steps_to_run" if slot else "steps")
    if isinstance(action, str) and action != "learning_loop":
        return None
    if isinstance(steps, list) and all(type(step) is int for step in steps) and steps != STEPS:
        return None
    if status in ("pending", "processing", "processing_by_watcher", "audit_only"):
        return None
    raw_draw = row.get("draw")
    answer_draw = person_draw(raw_draw)
    rejected = status == "rejected"
    if answer_draw is not None and answer_draw != draw:
        if not (rejected and draw is not None and answer_draw["draw_id"] == draw["draw_id"]):
            return None
    if raw_draw is not None and answer_draw is None:
        raise ValueError("Invalid Chapter 13 draw")
    if status not in (statuses if archive else ("rejected", "approved", "completed", "failed")):
        raise ValueError("Expected a Chapter 13 answer status")
    if action != "learning_loop" or steps != STEPS or any(type(step) is not int for step in steps):
        raise ValueError("Expected Chapter 13 answer action and steps")
    field = ("rejected_at" if rejected else "approved_at") if slot else "timestamp"
    when = _answer_time(row.get(field), archive=archive)
    if answer_draw is None:
        # Regrading can move the grade time of the very draw a person rejected, never the draw's date.
        # A rejection says nothing about a draw of a later date (UTC runs ahead of the draw's clock).
        if rejected:
            if draw is not None and draw["draw_id"][:10] > when.astimezone(timezone.utc).date().isoformat():
                return None
        elif graded_at is not None and when < graded_at:
            return None
    return when, rejected


def _person_prevention(root, evidence, grade, unavailable=None, *, pending_path=None):
    draw = person_draw(evidence)
    graded_at = _grading_time(grade) if isinstance(grade, dict) else None
    answers = []
    path = root / TRIGGER_HISTORY_FILE
    try:
        history = _person_record(path)
        rows = [] if history is None else history.get("triggers")
        if not isinstance(rows, list):
            raise ValueError("Expected Chapter 13 history rows")
        answers.extend(_matching_answer(row, draw, graded_at) for row in rows)

        # Read the live answer after history. Then check the archive so a slot
        # removed by --approve already has its replacement visible here.
        default_slot = root / APPROVAL_REQUEST_FILE
        for path in dict.fromkeys((default_slot, (root / pending_path) if pending_path else default_slot)):
            slot = _person_record(path)
            if slot is not None:
                answers.append(_matching_answer(slot, draw, graded_at, slot=True))
        archive = root / "watcher_requests" / "archive"
        path = archive
        try:
            archived = list(archive.iterdir())
        except FileNotFoundError:
            archived = []
        for path in archived:
            if not path.match("pending_approval_*.json"):
                continue
            row = _person_record(path)
            if row is not None:
                answers.append(_matching_answer(row, draw, graded_at, slot=True, archive=True))
    except (OSError, ValueError, TypeError, RecursionError):
        if unavailable is not None:
            unavailable(path)
        return PERSON_UNAVAILABLE

    matches = [answer for answer in answers if answer is not None]
    if matches:
        return "PERSON_REJECTED_DRAW" if max(matches)[1] else "PERSON_RETRAIN_APPROVED"
    return None


@contextmanager
def claim(root):
    directory = root / DIRECTORY
    directory.mkdir(exist_ok=True)
    fsync_dir(root)
    with (directory / "claim.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield directory


def _request_path(directory, request_id):
    return directory / "requests" / (digest(request_id) + ".json")


def write_bound(root, request, context, policies):
    directory = root / DIRECTORY
    request = dict(request, request_id=f"ch13_{uuid4().hex}", mode="actionable",
                   bound_schema=1, request_type="learning_loop", scope=SCOPE,
                   boot_id=boot_id(), evidence=context.get("evidence"),
                   provenance=context.get("provenance", "unverified"),
                   synthetic=bool(policies.get("test_mode") or policies.get("auto_approve_in_test_mode")))
    request.pop("approval_instructions", None)
    path = _request_path(directory, request["request_id"])
    path.parent.mkdir(parents=True, exist_ok=True)
    fsync_dir(root)
    fsync_dir(directory)
    request["payload_sha256"] = digest(request)
    staging = path.with_suffix(".staged")
    sha = write_json_atomic(staging, request)
    write_json_atomic(path.with_suffix(".receipt"), {"request_id": request["request_id"],
                                                     "request_sha256": sha})
    os.replace(staging, path)
    fsync_dir(path.parent)
    return path, request, sha


def _limits(policies):
    block = policies.get("trigger_approval_limits")
    if isinstance(block, dict):
        cap, cooldown = block.get("max_streak"), block.get("cooldown_graded_draws")
        if all(type(value) is int and value > 0 for value in (cap, cooldown)):
            return cap, cooldown
    return None, None


def _sha(value):
    return (isinstance(value, str) and len(value) == 64
            and all(c in "0123456789abcdef" for c in value))


def _evidence_valid(grade):
    return (isinstance(grade, dict)
            and all(isinstance(grade.get(key), str) and grade[key] for key in EVIDENCE)
            and _sha(grade["grade_id"]) and _sha(grade["dataset_sha256"])
            and grade["grade_state"] in FINAL)


def _draw_order(draw_id):
    day, _, session = draw_id.partition(":")
    if date.fromisoformat(day).isoformat() != day or session not in SESSIONS:
        raise ValueError(f"Invalid counted draw identity {draw_id!r}")
    return time_order_key((day, session))


def _verified_snapshot(root, request):
    try:
        snapshot = read_authority(root, request)
    except Exception as exc:
        logger.error("Trigger grade authority unreadable: %s", exc)
        return None
    if not isinstance(snapshot, dict):
        return None
    current = snapshot.get("current")
    grades = snapshot.get("grades")
    charges = snapshot.get("charges")
    if not (_evidence_valid(current) and isinstance(grades, list) and grades
            and all(_evidence_valid(g) for g in grades)
            and all(grades[-1][key] == current[key] for key in EVIDENCE)
            and all(isinstance(current.get(key), str) and current[key] for key in REFERENCES)
            and _sha(current["seal_sha256"]) and _sha(current["receipt_sha256"])
            and isinstance(charges, list)):
        return None
    try:
        order = [_draw_order(grade["draw_id"]) for grade in grades]
    except ValueError as exc:
        logger.error("Invalid trigger grade history: %s", exc)
        return None
    if order != sorted(order):
        logger.error("Authoritative counted draws are out of order")
        return None
    for prior, grade in zip(grades, grades[1:]):
        if (prior["draw_id"] == grade["draw_id"]
                and any(prior[key] != grade[key] for key in EVIDENCE)):
            logger.error("Conflicting authoritative grades for %s", grade["draw_id"])
            return None
    for event in charges:
        if not (isinstance(event, dict) and isinstance(event.get("id"), str) and event["id"]
                and event.get("kind") in ("refused_retrain", "same_model_rollback")
                and isinstance(event.get("cycle_id"), str) and event["cycle_id"]
                and isinstance(event.get("draw_id"), str) and event["draw_id"]
                and (event["kind"] == "refused_retrain"
                     or (isinstance(event.get("model_id"), str) and event["model_id"]))):
            return None
    return snapshot


def _empty_state():
    return {"schema": 2, "decisions": {}, "limits": {}, "notices": []}


def _state(directory):
    try:
        state = read_object(directory / "state.json")
    except FileNotFoundError:
        if (directory / "state.initialized").exists() or any(directory.glob("children-*.jsonl")):
            raise ValueError("Approval state missing after initialization")
        return _empty_state()
    sha = state.pop("payload_sha256", None)
    if (sha != digest(state) or state.get("schema") != 2 or not isinstance(state.get("decisions"), dict)
            or not isinstance(state.get("limits"), dict) or not isinstance(state.get("notices"), list)):
        raise ValueError("Invalid trigger approval state")
    return state


def _save(directory, state):
    marker = directory / "state.initialized"
    path = directory / "state.json"
    if not marker.exists():
        # Establish a recoverable empty store before sealing initialization.
        # No decision may be written until the marker is durable.
        if not path.exists():
            empty = _empty_state()
            write_json_atomic(path, dict(empty, payload_sha256=digest(empty)))
        write_json_atomic(marker, {"schema": 2})
    write_json_atomic(path, dict(state, payload_sha256=digest(state)))


def _notice(state, code, **fields):
    state["notices"].append(dict(fields, code=code, time_utc=now()))


def _publish(directory, state, previous_notices):
    _save(directory, state)
    for notice in state["notices"][previous_notices:]:
        logger.warning("Trigger approval owner notice %s", json.dumps(notice, sort_keys=True))


def notice_once(state, decision, reason, *, detail=None, **fields):
    if decision is not None:
        fields["approval_id"] = decision["approval_id"]
    if reason == PROMOTION_UNFINISHED and detail is not None:  # [Beta R4 Q2] another diagnosis is told as well
        fields["detail"] = detail
    if not any(row["code"] == reason and all(row.get(key) == value for key, value in fields.items())
               for row in state["notices"]):
        if detail is not None:
            fields["detail"] = detail
        _notice(state, reason, **fields)


def _notice_person_unavailable(state, path):
    try:
        info = path.lstat()
        version = [info.st_ino, info.st_mtime_ns, info.st_ctime_ns, info.st_size]
    except OSError:
        version = None
    notice_once(state, None, PERSON_UNAVAILABLE, path=str(path), version=version,
                action="Repair the answer file so WATCHER can read it.")


def _prepares_histories(policies):
    try:
        return read_retrain_histories_policy(settings=policies) is not None
    except ValueError:
        return True  # Dispatch will name the invalid setting before any child.


def _has_child_journal(directory, decision):
    try:
        _journal(directory, decision).lstat()
    except FileNotFoundError:
        return False
    except OSError:
        return True  # An unreadable journal cannot prove that nothing started.
    return True


def _close_kept(directory, state, decision, reason):
    count = len(state["notices"])
    decision["launch"].update(outcome="prevented", reason=reason, time_utc=now())
    notice_once(state, decision, reason)
    _publish(directory, state, count)
    return "REFUSED"


def _cap_notice(state, limits, cap, stream):
    if limits["streak"] >= cap and not limits["cap_notified"]:
        _notice(state, "CAP_REACHED", stream_id=stream, streak=limits["streak"])
        limits["cap_notified"] = True


def _track(state, snapshot, cap):
    stream = snapshot["current"]["stream_id"]
    limits = state["limits"].setdefault("global", {
        "draws": {}, "events": {}, "rollbacks": {}, "charged_cycles": {},
        "streak": 0, "last_hit_ordinal": None, "approved_at_draw": None, "cap_notified": False,
    })
    draws = limits["draws"]
    previous_hit = limits["last_hit_ordinal"]
    latest = {grade["draw_id"]: grade["grade_state"] for grade in snapshot["grades"]}
    if draws.keys() - latest.keys():
        logger.error("Authoritative counted draw history lost recorded draws; approval held")
        return None

    # A late grade can fill an earlier slot. Keep charges and cooldown anchored
    # to their original draws when the chronological positions move.
    ordinals = {}
    for ordinal, (draw_id, disposition) in enumerate(latest.items()):
        if draw_id in draws:
            ordinals[draws[draw_id]["ordinal"]] = ordinal
        draws[draw_id] = {"ordinal": ordinal, "state": disposition}
    limits["charged_cycles"] = {
        cycle: ordinals[ordinal] for cycle, ordinal in limits["charged_cycles"].items()
    }
    previous_approval = limits["approved_at_draw"]
    if previous_approval is not None:
        limits["approved_at_draw"] = ordinals[previous_approval - 1] + 1
    if previous_hit is not None:
        previous_hit = ordinals[previous_hit]
    limits["last_hit_ordinal"] = max(
        (draw["ordinal"] for draw in draws.values() if draw["state"] == "GRADED_HIT"),
        default=None,
    )
    if limits["last_hit_ordinal"] is not None and (
            previous_hit is None or limits["last_hit_ordinal"] > previous_hit):
        _refresh_streak(limits)
        if limits["streak"] < cap:
            limits["cap_notified"] = False
    for event in snapshot["charges"]:
        key = event["id"]
        if key in limits["events"]:
            if limits["events"][key] != event:
                raise ValueError("Authoritative charge changed")
            continue
        limits["events"][key] = event
        if event["draw_id"] not in limits["draws"]:
            raise ValueError("Authoritative charge references an unknown counted draw")
        if event["kind"] == "refused_retrain":
            _charge_cycle(limits, event["cycle_id"], event["draw_id"])
        else:
            model = event["model_id"]
            count = limits["rollbacks"].get(model, 0) + 1
            limits["rollbacks"][model] = count
            if count == 2:
                _charge_cycle(limits, event["cycle_id"], event["draw_id"])
    _refresh_streak(limits)
    _cap_notice(state, limits, cap, stream)
    return limits


def _journal(directory, decision):
    return directory / f"children-{decision['approval_id']}.jsonl"


def _child_states(directory, decision):
    path = _journal(directory, decision)
    if not path.exists():
        return {}
    data = path.read_bytes()
    if not data or not data.endswith(b"\n"):
        raise ValueError(f"Incomplete child journal {path}")
    events = {}
    for line in data.splitlines():
        try:
            row = json.loads(line)
        except (ValueError, RecursionError) as exc:
            raise ValueError(f"Invalid child journal {path}: {exc}") from exc
        key, event = row["key"], row["event"]
        prior = events.get(key)
        if event not in {None: ("intent",), "intent": ("started", "launch_failed"),
                         "started": ("ended",)}.get(prior, ()):
            raise ValueError(f"Invalid child transitions in {path}")
        events[key] = event
    children = child_states(path)
    if children.keys() != events.keys():
        raise ValueError(f"Unreadable child journal {path}")
    return children


def _charge(state, decision, cap):
    binding = decision["evidence"]
    limits = state["limits"]["global"]
    _charge_cycle(limits, binding["cycle_id"], binding["draw_id"])
    _refresh_streak(limits)
    _cap_notice(state, limits, cap, binding["stream_id"])


def _charge_cycle(limits, cycle, draw):
    ordinal = limits["draws"][draw]["ordinal"]
    previous = limits["charged_cycles"].get(cycle, ordinal)
    limits["charged_cycles"][cycle] = min(previous, ordinal)


def _refresh_streak(limits):
    last_hit = limits["last_hit_ordinal"]
    limits["streak"] = sum(last_hit is None or ordinal >= last_hit
                           for ordinal in limits["charged_cycles"].values())


def _reconcile(directory, state, cap, *, histories_enabled=False):
    blocker = None
    for decision in state["decisions"].values():
        launch = decision.get("launch")
        if not launch or launch["outcome"] in ("completed", "failed", "prevented", "interrupted"):
            continue
        same_boot = decision["boot_id"] == boot_id()
        journalled = _has_child_journal(directory, decision)
        if launch["outcome"] == "approved" and same_boot and not journalled:
            continue  # No launch intent was written. Revalidate the request before retrying.
        try:
            journal = _journal(directory, decision)
            if journalled and not S_ISREG(journal.lstat().st_mode):
                raise ValueError(f"Expected a regular child journal: {journal}")
            children = _child_states(directory, decision)
        except (OSError, ValueError, KeyError, TypeError, RecursionError):
            if not (histories_enabled or launch["outcome"] == "approved"):
                raise
            children = {"unreadable": {"state": "unknown"}}
        if same_boot and any(c["state"] == "alive" for c in children.values()):
            blocker = "CHILD_RUNNING"
            continue
        if launch["outcome"] == "approved" and not children:
            launch.update(outcome="prevented", reason="INTERRUPTED_BEFORE_HANDOFF", time_utc=now())
            notice_once(state, decision, launch["reason"])
        elif children and all(c["state"] in ("ended", "launch_failed", "dead")
                              or (c["state"] == "alive" and decision["boot_id"] != boot_id())
                              for c in children.values()):
            told = launch.get("reason")         # [item 26] what recover found out about this retrain
            launch.update(outcome="interrupted", time_utc=now(), reason=(
                "CHILDREN_RECONCILED" if told in (None, HISTORIES_PREPARING) else told))
            if any(c["step"] == 5 and c["state"] != "launch_failed" for c in children.values()):
                _charge(state, decision, cap)
        else:
            if launch["outcome"] != "attention":
                fields = {}
                if histories_enabled or journalled:
                    fields["journal"] = str(_journal(directory, decision))
                    fields["action"] = (
                        "Inspect the child journal and process state for this approval. "
                        "Have the owner reconcile the existing approval before submitting a fresh request."
                    )
                _notice(state, "LAUNCH_UNRESOLVED", approval_id=decision["approval_id"], **fields)
                launch.update(outcome="attention", reason="LAUNCH_UNRESOLVED", time_utc=now())
            blocker = "LAUNCH_UNRESOLVED"
    return blocker


def _request_refusal(directory, request, raw_sha, policies):
    steps = request.get("steps_to_run")
    if request.get("status") == "audit_only" or request.get("record_only") is True:
        return "MODE_NOT_ACTIONABLE"
    if (request.get("request_type") != "learning_loop"
            or request.get("action_required", "learning_loop") != "learning_loop"
            or request.get("scope", SCOPE) != SCOPE
            or (steps is not None and steps != STEPS)):
        return "ACTION_NOT_ALLOWED"
    if request.get("mode") != "actionable" or request.get("status") != "pending":
        return "MODE_NOT_ACTIONABLE"
    provenance = request.get("provenance")
    if provenance in ("escalated", "rejected", "audit_only", "ineligible", "action_mismatch"):
        return "PROPOSAL_" + provenance.upper()
    if provenance in ("human_check_unavailable", "trigger_only"):
        return "HUMAN_CHECK_UNAVAILABLE"
    # Owner, 2026-12-25, 1:44 PM: no language-model check in synthetic practice runs, and only there.
    if provenance != "accepted" and not (provenance == "loop_trigger" and is_practice_workspace(
            directory.parent, request.get("evidence"))):
        return "UNVERIFIED_PROPOSAL"
    if (not isinstance(request.get("request_id"), str) or not request["request_id"]
            or request.get("bound_schema") != 1 or steps != STEPS
            or any(type(step) is not int for step in steps)):
        return "UNBOUND_REQUEST"
    original = _request_path(directory, request["request_id"])
    payload = {key: value for key, value in request.items() if key != "payload_sha256"}
    try:
        receipt = read_object(original.with_suffix(".receipt"))
    except FileNotFoundError:
        return "UNBOUND_REQUEST"
    except OSError:
        return "REQUEST_RECEIPT_UNAVAILABLE"
    except ValueError:
        return "REQUEST_RECEIPT_INVALID"
    if (receipt != {"request_id": request["request_id"], "request_sha256": raw_sha}
            or request.get("payload_sha256") != digest(payload)):
        return "REQUEST_CHANGED"
    if request.get("boot_id") != boot_id():
        return "STALE_BOOT"
    if request.get("synthetic") is not False or policies.get("test_mode") or policies.get("auto_approve_in_test_mode"):
        return "SYNTHETIC_POLICY"
    evaluation = request.get("evaluation")
    if not (isinstance(evaluation, dict) and evaluation.get("should_trigger") is True
            and evaluation.get("action") == "learning_loop"):
        return "TRIGGER_INELIGIBLE"
    return None


def _reason(root, request, config_pending, halted, busy, snapshot, limits, cap, cooldown,
            blocker, decisions):
    if _legacy_pending(config_pending) or _legacy_pending(root / APPROVAL_REQUEST_FILE):
        return "LEGACY_PENDING"
    if halted():
        return "HALTED"
    if busy():
        return "RUN_BUSY"
    if blocker:
        return blocker
    if cap is None:
        return "INVALID_LIMITS"
    if snapshot is None:
        return "AUTHORITY_UNAVAILABLE"
    binding = request.get("evidence")
    current = snapshot["current"]
    if not _evidence_valid(binding):
        return "MISSING_GRADE_BINDING"
    for key in EVIDENCE:
        if binding[key] != current[key]:
            return "MISMATCH_" + key.upper()
    if limits["streak"] >= cap:
        return "CAP_REACHED"
    if any(row["outcome"] == "approved"
           and not (row["launch"]["outcome"] == "prevented"
                    and not _has_child_journal(root / DIRECTORY, row))
           and row["evidence"]["stream_id"] == binding["stream_id"]
           and (row["evidence"]["cycle_id"] == binding["cycle_id"]
                or row["evidence"]["draw_id"] == binding["draw_id"])
           for row in decisions.values()):
        return "CYCLE_ALREADY_APPROVED"
    previous = limits["approved_at_draw"]
    if previous is not None and len(limits["draws"]) - previous < cooldown:
        return "COOLDOWN"
    return "ELIGIBLE"


class ApprovalStepHook(StepHook):
    # The normal dispatch defaults remain in effect; use only the child journal hooks.
    list_keys = ()

    def __init__(self, journal, prevention, *, request, policies, begin=None):
        super().__init__(journal)
        self.request = request
        self.policies = policies
        self.prevention = prevention
        self.prevented = None
        self.first = True
        self.begin = begin
        self.retrain_refusal = None
        self.asked_person = False
        self.unfinished = None
        self.step_failure = "no reason was given"

    def intent(self, step, argv):
        self.prevented = self.prevention(check_person=self.first)
        if self.prevented:
            raise RuntimeError(self.prevented)
        if self.first and self.begin is not None:
            self.begin()
            self.prevented = self.prevention()
            if self.prevented:
                raise RuntimeError(self.prevented)
        self.first = False
        return super().intent(step, ["sha256:" + digest([str(arg) for arg in argv])])


def _decide(root, directory, state, request_path, request, raw_sha, pending_path, policies, policy_path,
            snapshot, limits, cap, cooldown, blocker, halted, busy, launch, request_refusal):
    request_id = request.get("request_id")
    if not isinstance(request_id, str) or not request_id:
        request_id = None
    key = digest(request_id) if request_id else raw_sha
    decisions = state["decisions"]
    if key in decisions and decisions[key]["request_sha256"] != raw_sha:
        key = raw_sha
    prior = decisions.get(key)
    resume = prior and prior.get("launch", {}).get("outcome") == "approved"
    if prior and not resume and prior["reason"] not in RETRYABLE:
        return "ALREADY_DECIDED"
    count = len(state["notices"])
    reason = request_refusal or _reason(root, request, pending_path, halted, busy,
                                         snapshot, limits, cap, cooldown, blocker,
                     {k: row for k, row in decisions.items() if k != key} if resume else decisions)
    binding = request.get("evidence")
    grade = {}
    if snapshot is not None and binding and person_draw(binding) == person_draw(snapshot["current"]):
        grade = dict(snapshot["grades"][-1], **snapshot["current"])
    if grade and reason in ("ELIGIBLE", "LEGACY_PENDING"):     # an answer is read against the grade's time
        answer = _person_prevention(root, binding, grade,
                                    lambda path: _notice_person_unavailable(state, path),
                                    pending_path=pending_path)
        if answer == PERSON_UNAVAILABLE:
            if len(state["notices"]) != count:
                _publish(directory, state, count)
            return RETRY_DEFERRED
        reason = answer or reason
    if resume:
        if reason in RETRYABLE or reason in ("LEGACY_PENDING", "LAUNCH_UNRESOLVED"):
            return RETRY_DEFERRED
        if reason != "ELIGIBLE":
            return _close_kept(directory, state, prior, reason)
        return _launch(directory, state, prior, cap, halted, busy, launch, policy_path, grade,
                       request=request, policies=policies, pending_path=pending_path)
    approved = reason == "ELIGIBLE"
    waiting = reason in RETRYABLE or reason == "HUMAN_CHECK_UNAVAILABLE"
    if prior and prior["reason"] == reason:
        return "ALREADY_DECIDED"
    decision = {
        "schema": 1, "approval_id": uuid4().hex, "time_utc": now(), "approver": "watcher",
        "outcome": "approved" if approved else ("pending" if waiting else "refused"),
        "reason": reason,
        "request_id": request_id, "request_sha256": raw_sha, "request_path": str(request_path),
        "boot_id": boot_id(), "evidence": binding, "provenance": request.get("provenance"),
        "trigger_type": (request.get("evaluation") or {}).get("trigger_type")
                        if isinstance(request.get("evaluation"), dict) else None,
        "action": request.get("action_required", request.get("request_type")),
        "steps": request.get("steps_to_run"), "policy_sha256": digest(policies),
        "limits": {"cap": cap, "cooldown_graded_draws": cooldown,
                   "streak": limits["streak"] if limits else None,
                   "graded_draws": len(limits["draws"]) if limits else None,
                   "last_approval_draw_count": limits["approved_at_draw"] if limits else None},
    }
    if prior:
        state.setdefault("prior_decisions", {})[prior["approval_id"]] = prior
    decisions[key] = decision
    if not approved:
        if reason != "CAP_REACHED":
            _notice(state, reason, request_id=request_id, approval_id=decision["approval_id"])
        _publish(directory, state, count)
        return "PENDING" if waiting else "REFUSED"

    current = snapshot["current"]
    decision["authoritative_evidence"] = {key: current[key] for key in EVIDENCE + REFERENCES}
    if "graded_at_utc" in current:
        decision["authoritative_evidence"]["graded_at_utc"] = current["graded_at_utc"]
    decision["approved_at"] = now()
    decision["launch"] = {"outcome": "approved", "time_utc": now()}
    if _prepares_histories(policies):
        decision["launch"]["reason"] = HISTORIES_PREPARING
    _publish(directory, state, count)
    return _launch(directory, state, decision, cap, halted, busy, launch, policy_path, grade,
                   request=request, policies=policies, pending_path=pending_path)


def _launch(directory, state, decision, cap, halted, busy, launch, policy_path, grade,
            *, request, policies, pending_path):
    count = len(state["notices"])
    prepare = _prepares_histories(policies)
    if prepare:
        decision["launch"].setdefault("reason", HISTORIES_PREPARING)

    def prevention(*, check_person=True):
        try:
            policy_sha = digest(read_object(policy_path))
        except (OSError, ValueError, RecursionError):
            return POLICY_UNAVAILABLE
        if policy_sha != decision["policy_sha256"]:
            return "POLICY_CHANGED"
        if halted():
            return "HALTED_AT_HANDOFF"
        if busy():
            return "RUN_BUSY_AT_HANDOFF"
        if check_person:
            if decision["launch"]["outcome"] == "approved" and (        # nothing has started yet
                    _legacy_pending(Path(pending_path)) or _legacy_pending(directory.parent / APPROVAL_REQUEST_FILE)):
                return "LEGACY_PENDING"
            return _person_prevention(directory.parent, decision["evidence"], grade,
                                      lambda path: _notice_person_unavailable(state, path),
                                    pending_path=pending_path)
        return None

    temporary = ("HALTED_AT_HANDOFF", "RUN_BUSY_AT_HANDOFF", "HALTED_AT_DISPATCH", "HALTED_BEFORE_STEP",
                 "LEGACY_PENDING", PERSON_UNAVAILABLE)
    reason = prevention()
    if reason in temporary:
        if len(state["notices"]) != count:
            _publish(directory, state, count)
        return RETRY_DEFERRED
    if reason == "POLICY_CHANGED" or reason in PERSON_REFUSALS:
        return _close_kept(directory, state, decision, reason)
    if reason == POLICY_UNAVAILABLE:
        notice_once(state, decision, reason)
        if len(state["notices"]) != count:
            _publish(directory, state, count)
        return POLICY_UNAVAILABLE

    limits = state["limits"]["global"]
    previous_draw = limits["approved_at_draw"]
    approved = decision["launch"].copy()

    def defer(reason):
        decision["launch"] = approved
        limits["approved_at_draw"] = previous_draw
        if reason == POLICY_UNAVAILABLE:
            notice_once(state, decision, reason)
        _publish(directory, state, count)
        return POLICY_UNAVAILABLE if reason == POLICY_UNAVAILABLE else RETRY_DEFERRED

    journal = _journal(directory, decision)

    def begin():
        decision["launch"].update(outcome="intent", journal=journal.name, time_utc=now())
        limits["approved_at_draw"] = len(limits["draws"])
        _save(directory, state)

    if not prepare:
        begin()
        reason = prevention()
        if reason == POLICY_UNAVAILABLE or reason in temporary:
            return defer(reason)
        if reason:
            if reason in PERSON_REFUSALS or reason == "POLICY_CHANGED":
                limits["approved_at_draw"] = previous_draw
            return _close_kept(directory, state, decision, reason)
    hook = ApprovalStepHook(ChildJournal(journal), prevention, request=request, policies=policies,
                            begin=begin if prepare else None)
    try:
        ok, run_id = launch(hook)
    except Exception as exc:
        if not prepare or not hook.first or decision["launch"]["outcome"] == "intent":
            logger.exception("Trigger launch outcome unresolved for %s", decision["approval_id"])
            return "UNRESOLVED"
        hook.retrain_refusal = (f"{type(exc).__name__}: {exc}", False)
        ok, run_id = False, None
    children = _child_states(directory, decision)
    if any(c["state"] not in ("ended", "launch_failed", "dead") for c in children.values()):
        return "UNRESOLVED"
    outcome = "completed" if ok else "failed"
    reason = hook.prevented
    if reason:
        if not children and (reason == POLICY_UNAVAILABLE or reason in temporary):
            return defer(reason)
        if not children and reason in PERSON_REFUSALS:
            limits["approved_at_draw"] = previous_draw
            return _close_kept(directory, state, decision, reason)
        if prepare and not children and reason == "POLICY_CHANGED":
            limits["approved_at_draw"] = previous_draw
            return _close_kept(directory, state, decision, reason)
        if not children:
            outcome = "prevented"
        notice_once(state, decision, reason, detail="This retrain is closed and did not go live; the live model "
                    "stays." if reason == PERSON_UNAVAILABLE else None)
    elif not children and (prepare or hook.retrain_refusal is not None):
        if hook.retrain_refusal is None and decision["launch"]["outcome"] == "intent":
            return "UNRESOLVED"
        detail, retryable = hook.retrain_refusal or ("The first step did not reach launch.", False)
        limits["approved_at_draw"] = previous_draw
        reason = f"{RETRAIN_REFUSED}: {detail}"
        decision["launch"].update(outcome="approved" if retryable else "prevented",
                                  reason=reason, time_utc=now())
        action = ("Approve with python3 agents/watcher_agent.py --approve, or reject with "
                  "python3 chapter_13_triggers.py --reject." if hook.asked_person
                  else "Repair the named prerequisite and WATCHER will recheck this request."
                  if retryable else "Resolve the named problem before submitting a new request.")
        notice_once(state, decision, RETRAIN_REFUSED, detail=detail,
                    refusal=detail, action=action)
        _publish(directory, state, count)
        return RETRY_DEFERRED if retryable else "REFUSED"
    elif hook.retrain_refusal is not None:      # [item 26] trained, checked and not put live
        detail = hook.retrain_refusal[0]
        code = PROMOTION_UNFINISHED if hook.unfinished else RETRAIN_REFUSED
        reason = f"{code}: {detail}"
        notice_once(state, decision, code, detail=detail,
                    **({"action": hook.unfinished} if hook.unfinished else {}))
    elif any(c["state"] == "dead" for c in children.values()):
        reason = "CHILD_EXIT_UNRECORDED"
    decision["launch"].update(outcome=outcome, n1_run_id=run_id, time_utc=now(), reason=reason)
    from agents.retrain_check import keep_result

    keep_result(directory, decision)
    if ok or any(c["step"] == 5 and c["state"] != "launch_failed" for c in children.values()):
        _charge(state, decision, cap)
    _publish(directory, state, count)
    return outcome.upper()


def _process_request(root, directory, state, path, pending_path, policies, policy_path,
                     cap, cooldown, blocker, halted, busy, launch):
    kept = None
    for row in state["decisions"].values():
        phase = row.get("launch", {}).get("outcome")
        if phase in ("approved", "prevented") and Path(row["request_path"]).absolute() == path.absolute():
            if phase == "prevented":
                # Queue aliases can be reused. Only the bound filename belongs to this row.
                if path.absolute() == _request_path(directory, row["request_id"]):
                    return "ALREADY_DECIDED"
                continue
            kept = row
            break
    raw_sha = None
    try:
        if not S_ISREG(path.lstat().st_mode):
            raise ValueError("Expected a regular request file")
        raw = path.read_bytes()
        raw_sha = hashlib.sha256(raw).hexdigest()
        if kept is not None and raw_sha != kept["request_sha256"]:
            return _close_kept(directory, state, kept, "REQUEST_CHANGED")
        request = json.loads(raw)
        if not isinstance(request, dict):
            raise ValueError("Expected request object")
        digest(request)  # Reject non-finite values before including them in durable state.
    except FileNotFoundError as exc:
        if kept is not None:
            return _close_kept(directory, state, kept, "REQUEST_MISSING")
        logger.warning("Will retry unreadable trigger request %s: %s", path, exc)
        return "REQUEST_UNAVAILABLE"
    except OSError as exc:
        logger.warning("Will retry unreadable trigger request %s: %s", path, exc)
        return "REQUEST_UNAVAILABLE"
    except (ValueError, RecursionError):
        if kept is not None:
            return _close_kept(directory, state, kept, "REQUEST_INVALID")
        key = digest([str(path), raw_sha])
        if key in state["decisions"]:
            return "ALREADY_DECIDED"
        count = len(state["notices"])
        decision = {"schema": 1, "approval_id": uuid4().hex, "time_utc": now(),
                    "approver": "watcher", "outcome": "refused", "reason": "REQUEST_INVALID",
                    "request_path": str(path), "request_sha256": raw_sha}
        state["decisions"][key] = decision
        _notice(state, "REQUEST_INVALID", request_path=str(path), approval_id=decision["approval_id"])
        _publish(directory, state, count)
        return "REFUSED"
    request_refusal = _request_refusal(directory, request, raw_sha, policies)
    snapshot = None
    limits = None
    if cap is not None and request_refusal is None:
        snapshot = _verified_snapshot(root, request)
        if snapshot is not None:
            count = len(state["notices"])
            before = digest(state)
            limits = _track(state, snapshot, cap)
            if limits is None:
                snapshot = None
            if digest(state) != before:
                _publish(directory, state, count)
    return _decide(root, directory, state, path, request, raw_sha, pending_path, policies, policy_path,
                   snapshot, limits, cap, cooldown, blocker, halted, busy, launch, request_refusal)


def _request_order(path):
    try:
        return path.lstat().st_mtime_ns, path.name
    except OSError:
        return 0, path.name  # Let the per-request reader handle the failure.


def _kept(state):
    return [row for row in state["decisions"].values()
            if row.get("launch", {}).get("outcome") == "approved"]


def has_kept(root):
    """Read-only probe so a person-mode scan need not create or take a claim."""
    directory = Path(root) / DIRECTORY
    try:
        return bool(_kept(_state(directory)))
    except (OSError, ValueError, KeyError, TypeError, RecursionError):
        return False


def _recover_swaps(root, directory, recover):
    """[item 26] A promotion that a kill broke off is finished whoever approves now."""
    state = _state(directory)
    count, before = len(state["notices"]), digest(state)
    for approval_id, detail, action in recover(root, directory, state):
        if action is None:
            notice_once(state, {"approval_id": approval_id}, RETRAIN_REFUSED, detail=detail)
        else:
            notice_once(state, {"approval_id": approval_id}, PROMOTION_UNFINISHED, detail=detail, action=action)
    if digest(state) != before:
        _publish(directory, state, count)


@contextmanager
def _cap_texts(directory, notify):
    """[s928a] One text for each time this look saved that the limit is reached; a text that fails changes nothing.
    An approval closed at the limit has the same code, but no streak: no text of its own."""
    try:
        start = len(_state(directory)["notices"]) if notify is not None else None
    except Exception as exc:  # noqa: BLE001 - the look itself names a bad store
        start = None
        logger.error("Trigger approval: a CAP_REACHED text of this look is not sent, notices unread: %r", exc)
    try:
        yield
    finally:
        try:
            state = _state(directory) if start is not None else _empty_state()
            rows = [row for row in state["notices"][start:] if row["code"] == "CAP_REACHED" and "streak" in row]
            for row in rows:                    # [Beta R2 Q2] only the last limit of a look can still stand
                active = row is rows[-1] and state["limits"]["global"]["cap_notified"]
                try:
                    if notify(dict(row, active=active, later=row is not rows[-1])) is False:
                        logger.error("Trigger approval CAP_REACHED text not sent: the sender did not start")
                except Exception as exc:  # noqa: BLE001 - one text that fails keeps no other back
                    logger.error("Trigger approval CAP_REACHED text not sent: %r", exc)
        except Exception as exc:  # noqa: BLE001 - the notice and its log line stay
            logger.error("Trigger approval CAP_REACHED text not sent: %r", exc)


def process(root, pending_path, *, halted, busy, launch, request_path=None, policy_path=None, recover=None,
            notify=None):
    """One claim for direct queue callers, daemon scans and process-requests scans."""
    root = Path(root).resolve()
    policy_path = Path(policy_path).absolute() if policy_path is not None else root / POLICY
    off = "WAITING_FOR_PERSON" if request_path is not None else 0
    if selected(load_policy(policy_path)) != "watcher" and not has_kept(root) and recover is None:
        return off
    try:
        with claim(root) as directory, _cap_texts(directory, notify):
            if recover is not None and not busy():
                _recover_swaps(root, directory, recover)
            try:
                policies = read_object(policy_path)
                policy_sha = digest(policies)
            except (OSError, ValueError, RecursionError):
                return off
            watcher = selected(policies) == "watcher"
            state = _state(directory)
            closed = set()
            for row in _kept(state):
                if policy_sha != row["policy_sha256"]:
                    path = Path(row["request_path"]).absolute()
                    _close_kept(directory, state, row, "POLICY_CHANGED")
                    closed.add(path)
            if request_path is not None and Path(request_path).absolute() in closed:
                return "REFUSED"
            if not watcher:
                return off
            cap, cooldown = _limits(policies)
            count = len(state["notices"])
            before = digest(state)
            blocker = (_reconcile(directory, state, cap, histories_enabled=_prepares_histories(policies))
                       if cap is not None else "INVALID_LIMITS")
            from agents.retrain_check import going_live

            if blocker is None and going_live(directory):
                blocker = PROMOTION_UNFINISHED
            if digest(state) != before:
                _publish(directory, state, count)
            if _legacy_pending(Path(pending_path)) or _legacy_pending(root / APPROVAL_REQUEST_FILE):
                logger.error("WATCHER approval held by a legacy retrain in the pending slot")
            paths = ([Path(request_path)] if request_path is not None
                     else sorted(set((directory / "requests").glob("*.json")) |
                                 {Path(row["request_path"]) for row in _kept(state)}, key=_request_order))
            processed = len(closed)
            for path in paths:
                if path.absolute() in closed:
                    continue
                result = _process_request(root, directory, state, path, Path(pending_path), policies,
                                          policy_path, cap, cooldown, blocker, halted, busy, launch)
                if request_path is not None:
                    return "PENDING" if result == RETRY_DEFERRED else result
                processed += result not in ("ALREADY_DECIDED", RETRY_DEFERRED,
                                            "REQUEST_UNAVAILABLE", POLICY_UNAVAILABLE)
                if result in ("COMPLETED", "FAILED", "UNRESOLVED", POLICY_UNAVAILABLE):
                    break  # Re-read authoritative grading before considering another launch.
            return processed
    except BlockingIOError:
        logger.info("Trigger approval claim is held by another caller")
        return "CLAIM_BUSY" if request_path is not None else 0
    except (OSError, ValueError, KeyError, TypeError, RecursionError) as exc:
        logger.error("Trigger approval store or evidence unavailable: %s", exc)
        return "APPROVAL_UNAVAILABLE" if request_path is not None else 0
