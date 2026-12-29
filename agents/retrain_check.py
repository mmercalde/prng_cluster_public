"""M1 item 26: a retrain that WATCHER approved is checked on held-back draws, then goes live whole.

One model is trained, without the held-back draws. It and the live model vote on the same draws, and
the files that were judged are the files that go live.

Everything is trained in a clone made by scripts/make_loop_workspace.py. The live folder is written
only by _promote and _put_back, from the three (with the Step 2 binding four) sums, new and old, in the
PROMOTING line of this request's journal, so a start after a kill can finish it or keep a newer model. TFM is judged by its hit rate against
k/1000 on unseen draws; this check only refuses. A model that passes is "not refused", no more.
"""
from contextlib import contextmanager
import json
import logging
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

from agents import retrain_swap as swap
from agents.watcher_loop import MODEL_FILES, StepHook, append_jsonl, fsync_dir, read_jsonl
from pool_contract import draw_key, load_rows, sha256_file, time_order_key
from utils import dataset_histories as histories

logger = logging.getLogger("watcher_dispatch")

class CheckRefused(RuntimeError):
    """The retrain is not put live, or was not started. The live model stays."""


class Unfinished(CheckRefused):
    """Going live broke off and is still open, or it is done and Step 6 did not run."""
    action = "WATCHER tries again at each look; repair what is named here."

    def __init__(self, words, action=None):
        super().__init__(words)
        self.action = action or self.action


class WaitsForPerson(RuntimeError):
    """Not raised since a first deployment is decided by the floor alone; watcher_dispatch imports it."""


# ------------------------------------------------------------------ this request's journal and clone
def _journal(directory, approval_id):
    return Path(directory) / f"swap-{approval_id}.jsonl"


def _clone_path(root, approval_id):
    return Path(root).with_name(f"{Path(root).name}_retrain_{approval_id}")


def _phase(rows):
    """(PROMOTING line still to finish, clone still there, PROMOTED line whose Step 6 never began)."""
    promoting = clone = step6 = None
    for row in rows:
        event = row.get("event")
        if event == "CLONE":
            clone = row
        elif event == "REMOVED":
            clone = None
        elif event == "PROMOTING":
            promoting = row
        elif event == "PROMOTED":
            promoting, step6 = None, row
        elif event == "REFUSED":
            promoting = None
        elif event == "STEP6":
            step6 = None
    return promoting, clone, step6


def unfinished(directory):
    return any(any(_phase(read_jsonl(path))) for path in Path(directory).glob("swap-*.jsonl"))


def going_live(directory):
    """A PROMOTING line without PROMOTED or REFUSED: no other retrain starts meanwhile."""
    return any(_phase(read_jsonl(path))[0] for path in Path(directory).glob("swap-*.jsonl"))


def _remove_clone(root, directory, approval_id):
    """Only the folder and the copies beside the live files that this request made, by full name."""
    clone = _clone_path(root, approval_id)
    for row in read_jsonl(_journal(directory, approval_id)):
        for name, _ in row.get("files", ()) if row.get("event") == "COPIES" else ():
            for ending in ("promote", "before"):
                _beside(root, name, ending).unlink(missing_ok=True)
    for path in (clone, clone.with_name(clone.name + ".partial")):
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
    append_jsonl(_journal(directory, approval_id), {"event": "REMOVED", "clone": str(clone)})


def _make_clone(root, clone):
    """--shared borrows the live object store (several GB) for reading; nothing live is written."""
    done = subprocess.run([sys.executable, str(root / "scripts" / "make_loop_workspace.py"), "create",
                           "--source", str(root), "--workspace", str(clone), "--shared"],
                          cwd=root, capture_output=True, text=True)
    if done.returncode:
        raise OSError(f"the clone was not made: {done.stderr.strip()[-300:]}")


def _copy_checked(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    want = sha256_file(source)
    if sha256_file(target) != want:
        raise OSError(f"{source.name}: the copy in the clone differs")
    return want


# ------------------------------------------------------------------ going live
def _beside(root, name, ending):
    """Beside the live file, under a name that no reader of the live folder looks for."""
    live = Path(root) / name
    return live.with_name(f".{live.name}.{ending}")


def _sum(path):
    return sha256_file(path) if path.is_file() else None


def _copy_beside(root, clone, files, old):
    """Every new file (.promote) and every old one it replaces (.before) stands beside its place,
    compared with its sum, before the first live file is touched."""
    todo = []
    for name, want in files:
        live = Path(root) / name
        now = _sum(live)
        if now != want:
            todo.append((Path(clone) / name, _beside(root, name, "promote"), want))
            if now is not None and now == old[name]:
                todo.append((live, _beside(root, name, "before"), now))
    todo = [(source, target, want) for source, target, want in todo if _sum(target) != want]
    need = sum(source.stat().st_size for source, _, _ in todo)
    free = shutil.disk_usage(root).free
    if need > free:
        raise OSError(f"the copies need {need:,} bytes and the disk has {free:,} free")
    for source, target, want in todo:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        with open(target, "rb") as handle:
            os.fsync(handle.fileno())
        if sha256_file(target) != want:
            raise OSError(f"{source} is not the file that was checked")
        fsync_dir(target.parent)


def _promote(root, files, old):
    """Model, scored rows, record last: renames only. Until the record is in, Step 6 refuses the
    folder, because the record names the sums of both others."""
    if any(_sum(Path(root) / name) not in (want, old[name]) for name, want in files):
        raise OSError("another model or other rows were made in the live folder right before going live")
    for name, want in files:
        live = Path(root) / name
        if _sum(live) != want:
            os.replace(_beside(root, name, "promote"), live)
            fsync_dir(live.parent)


def _put_back(root, files, old):
    """The old bytes again, for each file of this promotion. A file of anyone else is left alone."""
    for name, want in files:
        live, was = Path(root) / name, old[name]
        now = _sum(live)
        if now == was or now not in (want, None):
            continue
        if was is None:
            live.unlink()
        elif _sum(_beside(root, name, "before")) == was:
            os.replace(_beside(root, name, "before"), live)
        else:
            raise OSError(f"the old bytes of {name} are not there")
        fsync_dir(live.parent)


def _copy_whole(source, target):
    """A live report is replaced whole or stays as it was; no file is left cut off."""
    part = Path(f"{target}.part")
    try:
        shutil.copy2(source, part)
        os.replace(part, target)
    except OSError:
        part.unlink(missing_ok=True)
        raise
    return target


def _cause(exc):
    """The error with its number in front: the folder names in it may be longer than what is kept."""
    numbers = dict.fromkeys(re.findall(r"\[Errno \d+\][^:'\"]*", str(exc)))
    return "; ".join([*numbers, f"{type(exc).__name__}: {exc}"])[:400]


def _same(one, other):
    """True when both can be read and hold the same bytes; a report that cannot be read never stops a retrain."""
    try:
        return sha256_file(one) == sha256_file(other)
    except OSError:
        return False


def _set_aside(reports, live, approval_id):
    """The files that Chapter 14's readers open in the live folder are this training's or not there: one of an earlier
    training gets a name beside it that no reader opens, with its bytes. {name: new name, or why it is still there}."""
    out = {}
    for path in [*sorted(live.glob("*_diagnostics.json")), live / "compare_models_summary_latest.json"]:
        if path.is_file() and not _same(path, reports / path.name):
            aside = path.with_name(f".{path.name}.before-{approval_id}")
            try:
                os.replace(path, aside)
                out[path.name] = aside.name
            except OSError as exc:
                out[path.name] = f"STILL THERE, not this model's: {_cause(exc)}"
    return out


def _finish(root, directory, approval_id, row):
    """From the PROMOTING line to PROMOTED. CheckRefused: closed, nothing of this retrain is live.
    Unfinished: still open; its words say what stands in the live folder."""
    clone, journal = _clone_path(root, approval_id), _journal(directory, approval_id)
    files, old = row["files"], dict(row["old"])
    record = files[-1][0]

    def close(why):
        try:
            append_jsonl(journal, {"event": "REFUSED", "reason": why})
        except OSError as exc:
            raise Unfinished(f"{why}; this could not be written down ({exc}), so WATCHER looks at it again "
                             "at its next look") from exc
        raise CheckRefused(why)

    try:
        now = {name: _sum(Path(root) / name) for name, _ in files}
    except OSError as unread:     # [s987a] a failed read is no refusal: the promotion stays open
        raise Unfinished(f"going live is not finished: the present state of the live files could not be verified "
                         f"({unread}); WATCHER tries again at its next look") from unread
    if any(now[name] not in (want, old[name]) for name, want in files):
        # Someone made another model after PROMOTING. With the old record still there only a part
        # was made: then the files of this promotion go out again.
        if now[record] == old[record]:
            try:
                _put_back(root, files, old)
            except OSError as exc:
                raise Unfinished(f"{exc}; the live folder holds newer files beside files of this retrain; "
                                 "WATCHER tries again at its next look") from exc
        elif now[record] == files[-1][1]:
            newer = ", ".join(name for name, want in files if now[name] not in (want, old[name]))
            close(f"the live folder is mixed: this retrain's record is live, but these files were made after it: "
                  f"{newer}. Step 6 refuses the folder. Step 5 by hand on the rows that are there makes it whole "
                  "again, and so does the next retrain that goes live")
        other = ", ".join(name for name, want in files if now[name] not in (want, old[name]))
        close(f"these live files were changed or removed after the check: {other}. The newer live files stay and "
              "this retrain does not go live" + ("" if now[record] != old[record] else
              ". The live record is still the old model's; if it does not name these files, Step 6 refuses the "
              "folder until Step 5 has run on them"))
    try:
        _copy_beside(root, clone, files, old)
        _promote(root, files, old)
    except OSError as exc:
        try:
            _put_back(root, files, old)
        except OSError as worse:        # [Beta R2 Q3] the words from the sums of every file of this promotion
            try:
                now = [_sum(Path(root) / name) for name, _ in files]
            except OSError as unread: # [Beta R3 Q2] no sums: nothing is said of the files
                raise Unfinished(f"{exc}; going live is not finished and putting back failed ({worse}). The present state "
                                 f"of the live files could not be verified ({unread}); WATCHER tries again at its next look") from exc
            new, was = (sum(now_ == want for (_, want), now_ in zip(files, now)),
                        sum(now_ == old[name] for (name, _), now_ in zip(files, now)))
            raise Unfinished(f"{exc}; going live is not finished and putting back failed ({worse}). " + (
                f"All {len(files)} files of this promotion are as they were before it" if was == len(files) else "The new model stands whole in the live folder; its Step 6 "
                "starts when going live is finished" if new == len(files) else
                f"{new} of {len(files)} live files are new, {was} old") + (
                "; no operational model is available" if old[record] is None and now[-1] is None else "") +
                "; WATCHER tries again at its next look") from exc
        close(f"{exc}; " + ("the live model stays" if old[record] is not None else "no model goes live"))
    try:
        reports = clone / "diagnostics_outputs"      # Chapter 14 reads this training's reports
        live, lost = Path(root) / reports.name, None
        if not reports.is_dir():
            lost = "this training left no reports"
        else:
            try:
                shutil.copytree(reports, live, dirs_exist_ok=True, copy_function=_copy_whole,
                                ignore=shutil.ignore_patterns("why_report_flags.jsonl"))
            except OSError as exc:      # Neither Step 6 nor the next retrain reads them: the new model goes on.
                lost = _cause(exc)
        try:                        # also behind a whole copy: a family without a report leaves its earlier one there
            aside, missing = _set_aside(reports, live, approval_id), []
            if lost:
                missing = [str(path.relative_to(reports)) for path in sorted(reports.rglob("*")) if path.is_file()
                           and path.name != "why_report_flags.jsonl" and not _same(path, live / path.relative_to(reports))]
        except OSError as exc:
            aside, missing = {}, [f"not known: {_cause(exc)}"]
        if lost or aside or missing:
            lost = lost or "this training left no such reports"
            row = dict(row, live_reports_missing=missing, live_reports_error=lost, live_reports_set_aside=aside)
            logger.warning("[item 26] the new model is live, but these reports of its training are not in the live "
                           "folder: %s (%s); earlier reports set aside: %s", ", ".join(missing) or "all", lost, aside)
        append_jsonl(journal, dict(row, event="PROMOTED"))
    except OSError as exc:
        raise Unfinished(f"{exc}; the new model stands whole in the live folder, but going live is not finished: "
                         "WATCHER writes it down and starts Step 6 at its next look") from exc
    text = f"promoted ({len(files)} files, record sha {files[-1][1][:12]})" + (
        f"; the live model is the {row['refit']['words']}" if row.get("refit") else "")
    logger.info("[item 26] %s", text)
    print(text)


def recover(watcher, root, directory, state, halted):
    """After a kill: finish a started promotion, start its Step 6 once, remove a leftover clone.
    Returns what a person must hear about: (approval, words, what happens next or None if closed)."""
    from agents.watcher_trigger_approval import (HISTORIES_PREPARING, PROMOTION_UNFINISHED, _charge_cycle,
                                                 _child_states, _refresh_streak)

    problems = []
    for path in sorted(Path(directory).glob("swap-*.jsonl")):
        approval_id = path.stem[len("swap-"):]
        rows = read_jsonl(path)
        promoting, clone, _ = _phase(rows)
        launches = [decision["launch"] for decision in state["decisions"].values()
                    if decision["approval_id"] == approval_id and decision.get("launch")]
        try:
            if promoting:
                late = {"outcome": "completed", "reason": "the going live was finished at a later look"}
                try:
                    _finish(root, directory, approval_id, promoting)
                except Unfinished:
                    raise
                except CheckRefused as exc:
                    problems.append((approval_id, str(exc), None))
                    late = {"reason": f"RETRAIN_REFUSED: {exc}"}
                for launch in launches:         # the look that broke off had written "not finished"
                    launch.update(late if launch["outcome"] == "failed" else {"reason": late["reason"]})
            # Cut off by a kill before PROMOTING, or right after REFUSED: nobody has been told yet.
            cut = [] if promoting or any(row.get("event") == "PROMOTED" for row in rows) else [
                launch for launch in launches if launch["outcome"] in ("intent", "interrupted")
                and launch.get("reason") in (HISTORIES_PREPARING, "CHILDREN_RECONCILED")]
            if clone or cut:
                children = _child_states(Path(directory), {"approval_id": approval_id}).values()
                over = all(child["state"] in ("ended", "launch_failed", "dead") for child in children)
                if cut and children and over:
                    why = next((row["reason"] for row in reversed(rows) if row.get("event") == "REFUSED"),
                               "this retrain was cut off (a kill, a restart or a program error) before it went "
                               "live and is not started again; the live model stays")
                    problems.append((approval_id, why, None))
                    for launch in cut:
                        launch["reason"] = f"RETRAIN_REFUSED: {why}"
                if clone and over:
                    _remove_clone(root, directory, approval_id)
        except (OSError, ValueError, KeyError, TypeError, Unfinished) as exc:
            words = str(exc) if isinstance(exc, Unfinished) else f"{type(exc).__name__}: {exc}"
            problems.append((approval_id, words, Unfinished.action))
            for launch in launches if promoting else ():  # [Beta R4 Q2] an earlier diagnosis of going live gives way
                if str(launch.get("reason")).startswith(PROMOTION_UNFINISHED):
                    launch["reason"] = f"{PROMOTION_UNFINISHED}: {words}"
            continue
        for decision in state["decisions"].values():
            if decision["approval_id"] == approval_id and decision.get("launch"):
                keep_result(directory, decision)
        row = _phase(read_jsonl(path))[2]
        if row and watcher is not None and not halted():
            missing = _step6_after_kill(watcher, path, row)
            if missing:
                problems.append((approval_id, str(missing), missing.action))
            for launch in launches:
                launch["reason"] = (f"{PROMOTION_UNFINISHED}: {missing}" if missing else
                                    "the new model is live and Step 6 ran at a later look")
                if launch["outcome"] == "intent":       # left by a kill: it counts, as in _reconcile
                    binding, limits = next((row["evidence"], state["limits"]["global"]) for row in
                                           state["decisions"].values() if row.get("launch") is launch)
                    _charge_cycle(limits, binding["cycle_id"], binding["draw_id"])
                    _refresh_streak(limits)
                launch["outcome"] = "failed" if missing else "completed"
    return problems


def _step6_missing(begun, why):
    if begun:
        return Unfinished(f"the new model is live, but Step 6 failed ({why}), so there is no new prediction",
                          "WATCHER does not start this Step 6 again; repair what is named here and run Step 6 by hand.")
    return Unfinished(f"the new model is live, but Step 6 did not start ({why}), so there is no new prediction",
                      "WATCHER starts Step 6 again at each look; repair what is named here.")


def _step6_begun(journal):
    """Written when Step 6's process is there. Without the line the next look starts Step 6 again."""
    try:
        append_jsonl(journal, {"event": "STEP6"})
    except OSError as exc:
        logger.warning("[item 26] Step 6 runs, but its start was not written down: %s", exc)


class _Step6Hook(StepHook):
    """Step 6 at a later look: only its start is written, into this request's journal."""
    list_keys = ()
    begun = False

    def intent(self, step, argv):
        return "step6"

    def started(self, key, pid):
        self.begun = True
        _step6_begun(self.journal)

    def ended(self, key, rc):
        pass

    def launch_failed(self, key, err=""):
        pass


def _step6_after_kill(watcher, path, row):
    """None when Step 6 ran, else what he must hear."""
    from miner import dataset_authority as DA

    previous, force = DA.get_frozen_dataset(), getattr(watcher.config, "force_steps", None)
    hook = _Step6Hook(path)
    try:
        DA.freeze_run_dataset(DA.resolve_pointer(row["snapshot"]), run_label="retrain_step6")
        watcher.config.force_steps = {6}
        result = watcher.run_step(6, row["step6"], _loop=hook)
        if result is None:
            return _step6_missing(hook.begun, "Step 6 returned no result")
        if isinstance(result, dict) and result.get("success") is False:
            lines = result.get("reason_lines") or [result.get("error") or "no reason was given"]
            return _step6_missing(hook.begun, f"Step 6: {lines[-1]}")
        return None
    except Exception as exc:
        logger.exception("Step 6 after a finished promotion failed")
        return _step6_missing(hook.begun, f"Step 6 returned no result ({type(exc).__name__}: {exc})")
    finally:
        watcher.config.force_steps = force
        if previous is None:
            DA.clear_frozen_dataset()


def keep_result(directory, decision):
    """Both counts and the sums that went live stand in the decision record."""
    for row in read_jsonl(_journal(directory, decision["approval_id"])):
        if row.get("event") in ("CHECK", "PROMOTED"):
            decision["launch"]["check" if row["event"] == "CHECK" else "promoted"] = {
                key: value for key, value in row.items() if key not in ("event", "step6", "snapshot")}


# ------------------------------------------------------------------ the check
def held_back(rows, count):
    """(rows to leave out of the file's end, the last `count` draws in release order). A date's
    evening stands before its midday in the file, so the cut may need one row more."""
    keys = [draw_key(row) for row in rows]
    order = sorted(range(len(rows)), key=lambda index: time_order_key(keys[index]))
    for left_out in (count, count + 1):
        if left_out < len(rows) and set(order[-left_out:]) == set(range(len(rows) - left_out, len(rows))):
            return left_out, [keys[index] for index in order[-count:]]
    raise swap.SwapRefusal("FRAME_INVALID", f"the last {count} draws are not the end of the dataset file")


def _search_sentence(root):
    try:
        kept = json.loads((Path(root) / "optimal_window_config.json").read_bytes())
        return (f"The last window search kept here read {int(kept['window_size'])} draws at offset "
                f"{int(kept['offset'])}; what earlier searches read is not known.")
    except (OSError, ValueError, KeyError, TypeError):
        return "What the search was allowed to see is not known."


def _live_record(root, fit):
    return Path(root) / (fit.get("output_dir") or "models/reinforcement") / "best_model.meta.json"


def has_live_model(root, fit):
    """Only a folder with neither a record nor a model file is a first deployment. A damaged record, or
    a model whose record is missing, is a live model that cannot be compared."""
    record = _live_record(root, fit)
    try:
        record.lstat()
    except FileNotFoundError:
        return any(os.path.lexists(record.with_name(name)) for name in MODEL_FILES)
    except OSError:
        pass
    return True


def _live_seen(root, fit, rows, first, recipe):
    """How many draws from the file's start the live model was made with. Refused: another recipe, a
    record that does not say it, draws from `first` on, or other draws than today's file starts with."""
    from agents.watcher_loop import aligned_workspace

    try:
        data = json.loads(_live_record(root, fit).read_bytes()).get("data_context") or {}
        kept = data.get("retrain_recipe")
        ends = [(data.get(name) or {}).get("end_draw") for name in ("training_window", "holdout_window")]
        sums = [(data.get(name) or {}).get("file_sha256") for name in ("lottery_data", "holdout_data")]
    except FileNotFoundError as exc:
        raise ValueError("the live model's record is missing") from exc
    except (OSError, ValueError, AttributeError, RecursionError) as exc:
        raise ValueError(f"the live model's record cannot be read ({type(exc).__name__}: {exc})") from exc
    if not kept:
        raise ValueError("the live model's recipe is not kept")
    if kept != recipe:
        live_aligned = bool(data.get("sequence_alignment"))
        if live_aligned != (aligned_workspace(root) is not None):
            raise ValueError("one of the two models, the live one or this retrain's, is made with survivors that "
                             "keep their place behind the window (sequence_alignment) and the other is not; they "
                             "are not compared")
        raise ValueError("the recipe has changed since the live model was made")
    split, end = ends
    if any(type(value) is not int for value in ends) or not 0 < split < end:
        raise ValueError("the live model's record does not say up to which draw it was made")
    if end > first:
        raise ValueError(f"the live model was made with the first {end} draws of the file and the held-back draws "
                         f"start after draw {first}, so it has seen {end - first} of them")
    draws = [row["draw"] for row in rows[:end]]
    if sums != [swap.sha256_bytes(histories.encode_history(part)) for part in (draws[:split], draws[split:])]:
        raise ValueError("the draws the live model was made with are not the beginning of today's file")
    return end


def _names(folder, models, scored):
    """(role to file, record) of the model that stands in a folder. In this order the files go live."""
    from utils.step2_config import sidecar_path_for

    record, binding = f"{models}/best_model.meta.json", str(sidecar_path_for(scored))
    side = json.loads((folder / record).read_bytes())
    model = f"{models}/{Path(side['checkpoint_path']).name}"
    if side["checkpoint_path"] != model:
        raise ValueError(f"the record names its model as {side['checkpoint_path']}")
    names = {"model": model, "binding": binding, "scored": scored, "sidecar": record}
    if not (folder / binding).is_file():
        del names["binding"]
    return names, side


JUDGED = "judged_reference"     # refit_on_all_draws: the judged model of the live pair, laid out as the live folder


def _reference(root, fit, models, scored):
    """(folder, pair) of the model that votes for the live side: the judged one when its pair file names
    exactly the live record and every judged file is whole; else the live folder itself, as without the setting."""
    folder = Path(root) / JUDGED
    try:
        pair = json.loads((folder / "pair.json").read_bytes())
        names, _ = _names(folder, models, scored)
        if (pair["refit"]["files"]["sidecar"] == _sum(_live_record(root, fit))
                and pair["judged"]["files"] == {role: _sum(folder / name) for role, name in names.items()}):
            return folder, pair
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError):
        pass
    return Path(root), None


def _bundle(clone, models, scored, built, recipe):
    """The files Step 5 left, with their sums, after checking they are this training's."""
    names, side = _names(clone, models, scored)
    data = side["data_context"]
    if data.get("retrain_recipe") != recipe:
        raise ValueError("the clone trained with another recipe than the live folder holds")
    for key, part in (("lottery_data", "train"), ("holdout_data", "holdout")):
        if data[key]["file_sha256"] != built[part]["sha256"]:
            raise ValueError(f"the model was not trained on the {part} history built for it")
    return names, {role: sha256_file(clone / name) for role, name in names.items()}, side


def _orderings(hook, clone, frozen, first, total, bundle, scored, models, predict, pool_size, who="new"):
    """One model's votes on the held-back draws. Both models are called with the same command: only
    the sums, the model's own files and the output folder differ."""
    names, sums, side = bundle
    out = clone / f"retrain_check_votes_{who}"
    printed = out.with_suffix(".log")
    argv = [sys.executable, "scripts/diagnostics/e2e_vote_harness.py", "--survivors", scored,
            "--dataset", frozen.path, "--seal-from", str(first), "--data-cutoff-index", str(first),
            "--block-start", str(first), "--block-end", str(total),
            "--config", predict["config"], "--models-dir", models,
            "--k", str(predict["k"]), "--pool-size", str(predict["pool_size"]),
            "--expect-sidecar-sha256", sums["sidecar"], "--expect-checkpoint-sha256", sums["model"],
            "--emit-value-ordering", "full_vote", "--out-dir", str(out),
            # The harness's rule for a sealed dataset: exactly the draws before the seal.
            "--history", histories.TRAIN_NAME, histories.HOLDOUT_NAME]
    if side.get("model_type") == "neural_net":      # it is loaded on the GPU, which the harness hides
        argv.append("--allow-gpu")
    key = hook.intent("vote_harness", argv)
    with open(printed, "wb") as log:
        child = subprocess.Popen(argv, cwd=clone, stdout=log, stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL, start_new_session=True)
        hook.started(key, child.pid)
        code = child.wait()
    hook.ended(key, code)
    if code:
        tail = printed.read_text(errors="replace").strip()[-300:]
        raise ValueError(f"the vote harness ended with {code} for the {who} model: {tail}")
    survivors = side["data_context"]["training_input"]["rows"]
    # Vote t was made with t draws before it: it is for the draw at place t in time, not for row t of the file.
    in_time = sorted((draw_key(row) for row in load_rows(frozen.path)), key=time_order_key)
    rows = read_jsonl(out / "pools.jsonl")
    if [row["target"]["combined_index"] for row in rows] != list(range(first, total)):
        raise ValueError(f"the {who} model's votes are not one for each draw from {first} to {total - 1}")
    result = {}
    for at, row in enumerate(rows, first):
        target = (row["target"]["date"], row["target"]["session"])
        if row.get("dataset_sha256") != frozen.sha256 or row.get("abstain") or target != in_time[at]:
            raise ValueError(f"no vote for {target} by the {who} model: {row.get('abstain_reason')}")
        result[in_time[at]] = swap.ordering_from_value_scores(row.get("value_scores"), survivors, pool_size)
    return result, sha256_file(out / "pools.jsonl")


@contextmanager
def _working_in(watcher, root, clone):
    """WATCHER starts its children in the current folder. Its stop file is still read in the live one."""
    watcher._live_root = str(root)
    os.chdir(clone)
    try:
        yield
    finally:
        os.chdir(root)
        del watcher._live_root


def run(watcher, hook, frozen, steps, *, manifest_defaults, step_params, workspace=None):
    """The approved request from the recipe to Step 6. `steps(numbers, params, verify)` is WATCHER's
    own step loop; `step_params(folder)` its parameters for histories in that folder. `workspace`: the dispatch's one
    reading of the loop marker; a refit only on an accepted request where it said "pair" (never on loop_trigger)."""
    from utils.step2_config import load_pinned, pin_path_for

    root = Path.cwd().resolve()
    directory = Path(hook.journal.path).parent
    approval_id = Path(hook.journal.path).stem[len("children-"):]
    journal, clone = _journal(directory, approval_id), _clone_path(root, approval_id)
    limits = hook.policies["retrain_swap"]
    score, fit, predict = (manifest_defaults[step] for step in (3, 5, 6))
    models = fit.get("output_dir") or "models/reinforcement"
    scored = fit.get("survivors") or "survivors_with_scores.json"
    predict = {"config": predict.get("config") or "reinforcement_engine_config.json",
               "k": predict.get("k") or 20, "pool_size": predict.get("pool_size") or 20}

    pin = load_pinned(score["config"], expect_npz=score["survivors"])
    recipe = swap.recipe_of(root, pin.step5_record(), {"step2_apply": "on"})
    if recipe is None:
        raise ValueError("the recipe of this retrain cannot be told")
    rows = load_rows(frozen.path)
    left_out, targets = held_back(rows, limits["holdback_draws"])
    first = len(rows) - left_out
    live, record_sum = has_live_model(root, fit), _sum(_live_record(root, fit))
    stays = "the live model stays" if live else "no model goes live"
    refit = (limits.get("refit_on_all_draws") is True and (workspace or [None])[0] == "pair"
             and hook.request.get("provenance") == "accepted")
    ref, pair = _reference(root, fit, models, scored) if refit and live else (root, None)
    seen = _live_seen(ref, fit, rows, first, recipe) if live else None     # of the very model that votes
    if not (root / predict["config"]).is_file():
        raise ValueError(f"the vote needs {predict['config']}, which is not there")
    if clone.exists():
        raise ValueError(f"{clone} exists and is not of this request")
    append_jsonl(journal, {"event": "CLONE", "clone": str(clone), "recipe": recipe})

    def verify(leave_out=left_out):
        check = histories.verify_histories(str(clone), frozen.sha256, leave_out_last=leave_out)
        if not check.ok:
            raise ValueError(check.reason)

    promoting = False
    try:
        _make_clone(root, clone)
        inputs = {score["survivors"], score["config"], str(pin_path_for(score["config"])), predict["config"],
                  "optimal_window_config.json"}
        copied = {name: _copy_checked(root / name, clone / name) for name in sorted(inputs)
                  if not Path(name).is_absolute() and (root / name).is_file()}
        if swap.recipe_of(clone, pin.step5_record(), {"step2_apply": "on"}) != recipe:
            raise ValueError("the clone holds the committed programs and settings of Steps 3 and 5, the live "
                             "folder holds others")
        built = histories.build_from_frozen(frozen, str(clone), leave_out_last=left_out)

        def vote(bundle, who):
            return _orderings(hook, clone, frozen, first, len(rows), bundle, scored, models, predict,
                              limits["k_broken"], who)

        old_votes = old_votes_sha = old_sums = None
        if live:        # It votes before the training: if it cannot, no training is spent.
            old_names, side = _names(ref, models, scored)
            old_sums = {role: _copy_checked(ref / name, clone / name) for role, name in old_names.items()}
            if (old_sums["sidecar"] != (pair["judged"]["files"]["sidecar"] if pair else record_sum)
                    or _sum(_live_record(root, fit)) != record_sum):
                raise ValueError("the live model changed while it was read")
            swap.verify_bundle(clone, old_names, old_sums, lambda paths: True)
            old_votes, old_votes_sha = vote((old_names, old_sums, side), "judged" if pair else "live")
            for name in old_names.values():         # Step 5 starts without the old model's files
                (clone / name).unlink()

        reports = clone / "diagnostics_outputs"
        shutil.rmtree(reports, ignore_errors=True)
        with _working_in(watcher, root, clone):
            done = steps([3, 5], step_params(clone), verify)
        kept = directory / f"training-{approval_id}"
        lost = None
        if reports.is_dir():        # the four families' scores and Chapter 14's files outlive the clone
            try:
                shutil.copytree(reports, kept, dirs_exist_ok=True)
            except OSError as exc:  # The vote reads none of them, so the retrain goes on without this copy.
                lost = f"the training's reports could not be kept: {_cause(exc)}"
                logger.warning("[item 26] %s; the check goes on", lost)
                shutil.rmtree(kept, ignore_errors=True)     # half a copy would take the room of the model's files
        if not done:
            if hook.prevented:
                return False
            if hook.first:
                raise ValueError((hook.retrain_refusal or ("the first step did not start",))[0])
            raise CheckRefused(f"a training in the clone failed ({hook.step_failure}); {stays}")
        names, sums, side = _bundle(clone, models, scored, built, recipe)
        votes, votes_sha = vote((names, sums, side), "new")
        keys = [draw_key(row) for row in rows]
        frame = swap.freeze_frame(sorted(keys, key=time_order_key), cutoff=None, targets=targets, reserved=(),
                                  trained_keys=keys[:first], incumbent_trained_keys=keys[:seen] if live else None)
        outcome = {draw_key(row): row["draw"] for row in rows}
        verdict = swap.compare_pools(
            frame, [(key, outcome[key], old_votes[key] if live else None, votes[key]) for key in targets],
            ks=(limits["k_record"], limits["k_worse"], limits["k_broken"]),
            holdback_draws=limits["holdback_draws"], loss_margin=limits["loss_margin"],
            broken_floor=limits["broken_floor"])
        totals = verdict["totals"]
        broken, worse = (totals.get(limits[name], {}) for name in ("k_broken", "k_worse"))
        other = ("judged reference" if pair else "reference (the live model, which has not seen them)") if refit \
            else "live model"
        why = verdict.get("reason") or (
            f"{limits['k_broken']}-number pool {broken['challenger_hits']} of {len(targets)}, floor "
            f"{limits['broken_floor']}; {limits['k_worse']}-number pool {worse['challenger_hits']}, " +
            (f"{other} {worse['incumbent_hits']}, at most {limits['loss_margin']} fewer allowed" if live
             else "no live model to compare with"))
        words = {"pass": "not refused", "broken": "refused: broken", "worse": "refused: worse"}
        check = {"verdict": words.get(verdict["status"], "not decided"), "reason": why, "recipe": recipe,
                 "held_back_draws": len(targets), "first_held_back": list(targets[0]),
                 "last_held_back": list(targets[-1]), "totals": {str(k): row for k, row in totals.items()},
                 "broken_floor": limits["broken_floor"], "loss_margin": limits["loss_margin"],
                 "search": _search_sentence(root), "dataset_sha256": frozen.sha256, "inputs": copied,
                 "histories": {part: built[part]["sha256"] for part in ("train", "holdout")},
                 "new_model": {"files": sums, "made_with_draws": first, "votes_sha256": votes_sha},
                 "reference" if refit else "live_model": {"files": old_sums, "made_with_draws": seen,
                                                          "votes_sha256": old_votes_sha} if live else None,
                 "training_reports": kept.name if kept.is_dir() and not lost else None}
        if lost:
            check["training_reports_lost"] = lost
        if workspace:
            check["loop_marker"] = workspace[1]         # [Beta R2 finding 2] path and sha256, or "absent"
        if refit:
            check["compared"] = f"the new model against the {other}" if live else "the new model against the floor"
        append_jsonl(journal, dict(check, event="CHECK"))
        text = f"check: trained without the last {left_out} draws | {why} | verdict: {check['verdict']}"
        logger.info("[item 26] %s", text)
        print(text)
        if verdict["status"] != "pass":
            raise CheckRefused(f"{check['verdict']}: {why}; {stays}")

        # The sums were taken before the vote: what goes live is what was judged.
        swap.verify_step6_bundle(clone, names, sums, timeout=900)
        files, refit_row = [(name, sums[role]) for role, name in names.items()], None
        if refit:       # the judged files beside, then a second training on all draws (s847a's train(0))
            for role, name in names.items():
                (clone / JUDGED / name).parent.mkdir(parents=True, exist_ok=True)
                os.replace(clone / name, clone / JUDGED / name)
                if _sum(clone / JUDGED / name) != sums[role]:
                    raise ValueError(f"{name}: the judged copy differs")
            for name in MODEL_FILES:        # Step 5 starts without the first training's files, as the first did
                (clone / models / name).unlink(missing_ok=True)
            try:            # whole or not at all: no report of the first training is left for the live folder
                if reports.exists():
                    os.replace(reports, clone / f".{reports.name}.judged")
            except OSError as exc:
                raise CheckRefused(f"the first training's reports could not be set aside ({_cause(exc)}); {stays}") from exc
            built_all = histories.build_from_frozen(frozen, str(clone), leave_out_last=0)
            with _working_in(watcher, root, clone):
                done = steps([3, 5], step_params(clone), lambda: verify(0))
            if not done:
                if hook.prevented:
                    return False
                raise CheckRefused(f"the second training, on all draws, failed ({hook.step_failure}); {stays}")
            refit_names, refit_sums, _ = _bundle(clone, models, scored, built_all, recipe)
            swap.verify_step6_bundle(clone, refit_names, refit_sums, timeout=900)
            refit_row = {"refit_of": sums["sidecar"], "made_with_draws": len(rows), "files": refit_sums,
                         "words": f"refit of {sums['sidecar']}, not judged on held-back draws"}
            judged = {"files": sums, "made_with_draws": first, "held_back": [list(targets[0]), list(targets[-1])],
                      "votes_sha256": votes_sha, "verdict": check["verdict"], "reason": why,
                      "totals": check["totals"], "compared": check["compared"]}
            (clone / JUDGED / "pair.json").write_text(json.dumps({"judged": judged, "refit": refit_row}, indent=1))
            files = ([(f"{JUDGED}/{name}", sums[role]) for role, name in names.items()]
                     + [(f"{JUDGED}/pair.json", _sum(clone / JUDGED / "pair.json"))]
                     + [(name, refit_sums[role]) for role, name in refit_names.items()])
            names = refit_names
        step6 = step_params(clone)[6]
        old = [(name, _sum(root / name)) for name, _ in files]
        if dict(old)[names["sidecar"]] != record_sum:
            raise CheckRefused("another model went live while this one was trained; the newer live model stays")
        append_jsonl(journal, {"event": "COPIES", "files": files})
        _copy_beside(root, clone, files, dict(old))
        reason = hook.prevention()
        if reason:      # A stop or his No given during the training: nothing live is touched.
            hook.prevented = reason
            return False
        row = {"event": "PROMOTING", "files": files, "old": old, "step6": step6,
               "dataset_sha256": frozen.sha256,
               "snapshot": hook.request["retrain_grade"]["snapshot_pointer"]["path"]}
        if refit_row:
            row["refit"] = refit_row
        append_jsonl(journal, row)
        promoting = True
        try:
            _finish(root, directory, approval_id, row)
        except Unfinished:
            raise
        except CheckRefused:
            promoting = False
            raise
        promoting = False
    except RuntimeError:
        if not hook.prevented:
            raise
        return False            # The stop came between a check and the start of a child.
    finally:
        if not promoting:       # A promotion that broke off is finished from the clone at the next look.
            try:
                _remove_clone(root, directory, approval_id)
            except OSError as exc:
                logger.warning("[item 26] %s is removed at the next look: %s", clone, exc)

    reason = hook.prevention(check_person=False)
    if reason:                  # Step 6 follows at the next look, when the stop is lifted.
        hook.prevented = reason
        return False
    started, begun = hook.started, []

    def begin(key, pid):
        begun.append(pid)
        started(key, pid)
        _step6_begun(journal)

    hook.started = begin
    if steps([6], {6: step6}, None):
        return True
    if hook.prevented:
        return False
    raise _step6_missing(begun, hook.step_failure)
