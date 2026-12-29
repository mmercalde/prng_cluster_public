"""The place of a survivor's sequence on the draws of its session (setting `sequence_alignment`, values off and
practice; owner 2026-12-26, 12:15 and 2:24 PM; Beta 3:10 and 3:18 PM). Practice workspaces only; off everywhere
by default. The setting is the practice workspace's marker (agents/watcher_loop.py aligned_workspace).

Two things, kept apart in every record:
- RECONSTRUCTION ("walk"), exact: the sieve kernel's walk inside the search window, made again from the saved seed,
  window and session (prng_registry.py JAVA_LCG_KERNEL, JAVA_LCG_HYBRID_KERNEL and their reverse twins). Its match
  counts must equal the saved ones, or Step 3 stops.
- CONTINUATION, a hypothesis: behind the window the survivor goes on from its last hit, gap + 1 outputs for each
  draw of the session. Nobody knows whether the source does that. A missed draw between the last hit and the
  window's end counts as one draw with the chosen gap.

A row is counted from the first draw of the (one-session) file; output 1 is the first output after the seed.
Every refusal is a ValueError with a plain sentence. A place that is missing, damaged or does not fit is refused,
never taken as "off" (Beta, 2026-12-26, 5:24 PM).
"""
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np

SETTING = "sequence_alignment"
RULE = "last_hit_most_frequent_gap.v1"
PLACE_KEYS = ("walk", "continuation", "draws_compared")
WALK_KEYS = ("seed", "session", "window_first_row", "window_size", "skip_mode", "last_hit", "output", "hits",
             "reverse_hits", "counts_agree")
CONTINUATION_KEYS = ("rule", "status", "gap")
SEARCHED = (0, 16)      # the skips the miner's constant kernel tries while deliver_skip_range is off
CHUNK = 20000
MULTIPLIER = np.uint64(0x5DEECE66D)
ADDEND = np.uint64(11)
MASK = np.uint64((1 << 48) - 1)


def fewest_compared(temporal_window_size):
    """The fewest draws behind the window for which none of the 89 inputs falls to a default or is undefined
    (survivor_scorer.py extract_ml_features_batch): below 2 the standard deviations are not defined, below 8 the
    23 battery inputs are zero, below 11 the tenth autocorrelation lag is zero, below half the temporal window the
    five temporal inputs are zero, and at exactly half there is one temporal window, so its spread is not defined."""
    return max(11, temporal_window_size // 2 + 1)


# ------------------------------------------------------------------ the generator, many steps at once
def _jump(state, steps):
    """The state `steps` outputs on. 64-bit wrap-around is exact here: 2**48 divides 2**64."""
    steps = np.asarray(steps, np.uint64)
    mult = np.ones_like(steps)
    add = np.zeros_like(steps)
    a, c = MULTIPLIER, ADDEND
    for bit in range(int(steps.max()).bit_length()):
        on = (steps >> np.uint64(bit)) & np.uint64(1) == 1
        mult, add = np.where(on, mult * a, mult), np.where(on, add * a + c, add)
        a, c = a * a, a * c + c
    return mult * state + add


def _number(state):
    return (((state & MASK) >> np.uint64(16)) & np.uint64(0xFFFFFFFF)) % np.uint64(1000)


def _laid(seeds, first, step, n):
    """[survivor, i] = its output number first + i * step, by the stride form: one multiplier for each survivor."""
    state = _jump(np.asarray(seeds, np.uint64), first)
    add = _jump(np.uint64(0), step)
    mult = _jump(np.uint64(1), step) - add
    out = np.empty((len(seeds), n), np.int64)
    for i in range(n):
        out[:, i] = _number(state)
        state = mult * state + add
    return out


def outputs(seeds, records, first_row, n):
    """The one formula of the continuation: each survivor's outputs for rows first_row .. first_row + n - 1.
    Step 3's inputs and target, Step 6's vote and the vote programs all come here."""
    last_hit_row = np.array([r["walk"]["window_first_row"] + r["walk"]["last_hit"] for r in records], np.int64)
    last_output = np.array([r["walk"]["output"] for r in records], np.int64)
    step = np.array([r["continuation"]["gap"] for r in records], np.int64) + 1
    if (last_hit_row >= first_row).any():
        raise ValueError(f"row {first_row} is not behind the last hit of every survivor")
    return _laid(seeds, last_output + (first_row - last_hit_row) * step, step, n)


def _fault(row, place):
    """What is wrong with this row's place, in words; None when it is whole and fits the row."""
    def has(part, keys):
        return isinstance(part, dict) and all(key in part for key in keys)

    if not has(place, PLACE_KEYS) or not has(place["walk"], WALK_KEYS) or \
            not has(place["continuation"], CONTINUATION_KEYS):
        return "is empty, or a part of it is missing"
    walk, gap = place["walk"], place["continuation"]["gap"]
    lowest = {"window_first_row": 0, "window_size": 1, "last_hit": 0, "output": 1, "hits": 1, "reverse_hits": 0}
    numbers = [(name, walk[name], low) for name, low in lowest.items()]
    for name, value, low in numbers + [("gap", gap, 0), ("draws_compared", place["draws_compared"], 1)]:
        if type(value) is not int or not low <= value < 2**31:
            return f"is damaged: {name} is {value!r}, not a whole number from {low} on"
    first, size, last, output = (walk[k] for k in ("window_first_row", "window_size", "last_hit", "output"))
    if last >= size:
        return f"is damaged: its last hit {last} is not inside its window of {size} draws"
    if walk["hits"] > last + 1 or walk["reverse_hits"] > size:
        return "is damaged: it counts more hits than draws"
    if walk["skip_mode"] not in ("constant", "variable") or walk["session"] not in ("midday", "evening") or \
            walk["counts_agree"] is not True or \
            (place["continuation"]["rule"], place["continuation"]["status"]) != (RULE, "hypothesis"):
        return "is damaged: it names another skip mode, session, rule or status than Step 3 writes"
    if output < last + gap + 1 or walk["skip_mode"] == "constant" and (
            gap > SEARCHED[1] or output != (last + 1) * (gap + 1)):
        return f"is damaged: output {output} at its last hit {last} cannot come from the gap {gap}"
    if type(walk["seed"]) is not int or walk["seed"] != row.get("seed"):
        return f"is the place of another survivor, seed {walk['seed']!r}"
    for name, own in (("window_size", size), ("offset", first)):
        if name in row and row[name] != own:
            return f"is of another window: the row says {name} {row[name]!r}, its place {own}"
    return None


def records_of(rows, split=None, sessions=None):
    """The places of these rows, in order; None when no row has the key. One place for every program: some with and
    some without, an empty, damaged or foreign place, or places of different splits, windows of one trial or
    sessions are refused. split: the number of training draws, sessions: those of the history, where the caller
    knows them."""
    placed = [isinstance(r, dict) and SETTING in r for r in rows]
    if not any(placed):
        return None
    if not all(placed):
        raise ValueError("some survivors carry their place on the draws and some do not")
    found = [r[SETTING] for r in rows]
    windows = {}
    for row, place in zip(rows, found):
        fault = _fault(row, place)
        walk = place["walk"] if fault is None else {}
        window = walk.get("window_first_row"), walk.get("window_size")
        # [s947a] a trial is its row number AND window, as GROUP_KEYS and the published record name it: the number
        # alone is a per-process ordinal (prediction_generator.py). Rows without window fields keep the old check.
        trial = row.get("trial_number", window), row.get("window_size"), row.get("offset")
        if fault is None and windows.setdefault(trial, window) != window:
            fault = f"is of another window than the other survivors of trial {row['trial_number']}"
        if fault:
            raise ValueError(f"survivor {row.get('seed')}: its place on the draws (sequence_alignment) {fault}")
    splits = {p["walk"]["window_first_row"] + p["walk"]["window_size"] + p["draws_compared"] for p in found}
    if len(splits) != 1 or split not in (None, *splits):
        raise ValueError(f"the survivors' places on the draws (sequence_alignment) are made for a split at draw "
                         f"{sorted(splits)[:3]}" + ("" if split is None else f"; the training draws end at {split}"))
    held = {p["walk"]["session"] for p in found}
    if len(held) != 1 or sessions is not None and held != set(sessions):
        raise ValueError(f"the survivors' places on the draws (sequence_alignment) are for the session {sorted(held)}"
                         + ("" if sessions is None else f"; the history holds {sorted(map(str, sessions))}"))
    return found


def _marker(folder):
    """The practice part of a folder's marker, the source it names and the folder it was written for; a marker that
    cannot be read is refused."""
    path = Path(folder) / "loop_workspace.json"         # agents/watcher_loop.py MARKER_NAME
    if not os.path.lexists(path):
        return {}, None, None
    try:
        marker = json.loads(path.read_bytes())
        practice, source, made_as = marker.get("practice", {}), marker.get("source"), marker.get("workspace")
        practice.get(SETTING)
    except (OSError, ValueError, AttributeError) as exc:
        raise ValueError(f"{path} cannot be read ({type(exc).__name__}), so it is not known whether this folder "
                         "is set up with sequence_alignment") from exc
    return practice, source, made_as


def _model_names_it(folder):
    """True when the record of the model in this folder names the rule (Step 5 wrote it there). A record that is not
    there or cannot be read says nothing here; Steps 5 and 6 treat it as they always did."""
    try:
        return SETTING in json.loads((folder / "models/reinforcement/best_model.meta.json").read_bytes())["data_context"]
    except (OSError, ValueError, KeyError, TypeError, RecursionError):
        return False


def setting_of(folder):
    """practice or off: what this folder, or for a retrain's clone the practice it was made from, is set up with.
    A folder that asks for it and is not a synthetic practice workspace is refused. Off imports nothing more.
    A marker that is not there is off, as in the live folder, unless something else still names the rule: the model's
    record here or in the source, or the source's marker. Then it is refused (Beta and owner, 2026-12-26, 9:06 PM).
    The source is the one that the marker names, else the folder that a retrain's clone names by its own name."""
    folder = Path(folder).resolve()
    practice, source, made_as = _marker(folder)
    setting, made_as = practice.get(SETTING, "off"), Path(str(made_as or folder))
    beside = made_as.name.rpartition("_retrain_")[0]    # agents/retrain_check.py _clone_path
    source = Path(str(source)) if source else made_as.with_name(beside) if beside else folder
    if setting == "off":
        if made_as.name.startswith(f"{source.name}_retrain_") and not source.is_dir():
            raise ValueError(f"{source}, which this retrain's clone was made from, is not there, so it is not known "
                             "whether this folder is set up with sequence_alignment")
        setting = _marker(source)[0].get(SETTING, "off")    # a source without a marker, as the live folder: off
    if setting == "off":
        for asked in (folder, source):
            if _model_names_it(asked):
                raise ValueError(f"the model in {asked} was made with sequence_alignment and the marker "
                                 "loop_workspace.json there does not name it; the marker is lost or changed")
        return "off"
    from agents.watcher_loop import aligned_workspace
    if aligned_workspace(folder) is None:
        raise ValueError("sequence_alignment practice belongs to a synthetic practice workspace and only there; "
                         "it is off for real draws. This folder or the one it was made from is set up with it, and "
                         "this one is no such workspace: its marker is lost or changed, or it was moved or renamed")
    return "practice"


def places_for(rows, model_record=None, sessions=None, folder=None):
    """records_of for the programs that vote, with what they know beside the rows. Refused as well: a model whose
    record (data_context) names the rule or a folder set up with it and rows without a place; rows with a place and
    a model whose record does not name the rule. A program that votes from another folder gives none."""
    context = model_record or {}
    named = context.get(SETTING)
    window = context.get("training_window")
    records = records_of(rows, window.get("end_draw") if isinstance(window, dict) else None, sessions)
    if records is None and (SETTING in context or folder is not None and setting_of(folder) == "practice"):
        raise ValueError("the model or this folder is set up with sequence_alignment and the survivors carry no place "
                         "on the draws; they do not vote by the old counting")
    if records is not None and context and (not isinstance(named, dict) or named.get("rule") != RULE):
        raise ValueError(f"the survivors carry a place on the draws (sequence_alignment) and the model's record "
                         f"does not name its rule {RULE}")
    return records


def votes_at(rows, targets):
    """[survivor, j] the output that each row votes for the draw at row targets[j]; None when no row has a place."""
    records = records_of(rows)
    if records is None:
        return None
    targets = np.asarray(targets, np.int64)
    first = int(targets.min())
    split = sum(records[0]["walk"][k] for k in ("window_first_row", "window_size")) + records[0]["draws_compared"]
    if first < split:
        raise ValueError(f"draw {first} is before draw {split}, where the survivors' training draws end; no vote for it")
    laid = outputs([int(r["seed"]) for r in rows], records, first, int(targets.max()) - first + 1)
    return laid[:, targets - first]


# ------------------------------------------------------------------ RECONSTRUCTION
def _constant(seeds, draws):
    """The first skip with the most matches: rows matches, last hit, its output, skip."""
    best = np.zeros((4, len(seeds)), np.int64)
    for skip in range(SEARCHED[0], SEARCHED[1] + 1):
        step = np.full(len(seeds), skip + 1)
        hit = _laid(seeds, step, step, len(draws)) == draws
        matches = hit.sum(1)
        last = len(draws) - 1 - hit[:, ::-1].argmax(1)
        found = [matches, last, (last + 1) * step, step - 1]
        best = np.where(matches > best[0], found, best)
    return best


def _walk(seeds, draws, misses, tolerance, forward):
    """One strategy of the variable kernel: (gap of each hit or -1, last hit, its output, not stopped). Forward the
    gap is looked for around the last one, and a miss leaves the state at the last skip tried; in reverse it is
    looked for from 0 to the tolerance, and a miss gives the state back."""
    count = len(seeds)
    alive = np.ones(count, bool)
    gaps = np.full((count, len(draws)), -1)
    state = seeds
    place, missed, last, output = np.zeros((4, count), np.int64)
    expected = np.full(count, 5)
    tried = np.arange(2 * tolerance + 1)
    for i, draw in enumerate(draws):
        if forward:
            low = np.maximum(expected - tolerance, 0)
            high = expected + tolerance
        else:
            low = np.zeros(count, np.int64)
            high = low + tolerance
        hit = _laid(state, low + 1, 1, len(tried)) == draw
        hit &= low[:, None] + tried <= high[:, None]
        found = hit.any(1) & alive
        gap = low + hit.argmax(1)
        step = np.where(found, gap + 1, high if forward else 0)
        state = _jump(state, step)
        place = place + step
        gaps[found, i] = gap[found]
        last[found] = i
        output[found] = place[found]
        expected = np.where(found, gap, expected)
        missed = np.where(found, 0, missed + 1)
        alive &= missed < misses + (not forward)
    return gaps, last, output, alive


def most_frequent_gap(gaps):
    """The gap that hit most often among one survivor's hits (-1 is no hit); on a tie the one that hit latest."""
    hits = [int(g) for g in gaps if g >= 0]
    if not hits:
        return 0
    counts = Counter(hits)
    top = max(counts.values())
    return next(g for g in reversed(hits) if counts[g] == top)


def _variable(seeds, draws, strategies, threshold):
    """(as _constant, with the most frequent gap among the hits; reverse matches). Forward the first strategy with
    the most matches wins, in reverse the first that ends and reaches the threshold."""
    best = np.zeros((4, len(seeds)), np.int64)
    back, decided = np.zeros(len(seeds), np.int64), np.zeros(len(seeds), bool)
    for misses, tolerance in strategies:
        gaps, last, output, _ = _walk(seeds, draws, misses, tolerance, True)
        matches = (gaps >= 0).sum(1)
        gap = np.array([most_frequent_gap(row) for row in gaps], np.int64)
        best = np.where(matches > best[0], [matches, last, output, gap], best)
        gaps, _, _, ended = _walk(seeds, draws[::-1], misses, tolerance, False)
        matches = (gaps >= 0).sum(1)
        ended &= matches.astype(np.float32) / np.float32(len(draws)) >= np.float32(threshold)
        back, decided = np.where(~decided & ended, matches, back), decided | ended      # 0 matches decide too
    return best, back


# ------------------------------------------------------------------ Step 3: every survivor gets its record
GROUP_KEYS = ("trial_number", "window_size", "offset", "skip_min", "skip_max", "skip_mode", "prng_type")


def _refuse_shared_seeds(survivors):
    """Steps 3 and 6 key a survivor by its seed (full_scoring_worker.py survivor_metadata): one seed in two trials
    would share one place, so it is refused by name."""
    trials = {}
    for s in survivors:
        trials.setdefault(int(s["seed"]), []).append(int(s["trial_number"]))
    shared = {seed: found for seed, found in trials.items() if len(found) > 1}
    if shared:
        seed, found = next(iter(shared.items()))
        raise ValueError(f"{len(shared)} seed(s) are found more than once, e.g. seed {seed} in trials {found}; "
                         "each would need its own place, and Steps 3 and 6 keep one row for each seed")


def _used(trial, mode):
    """[s947a] The setting of a published trial that decides whether attach may place its survivors: its sessions.
    [s948a] The reverse threshold is not one: it only checks the sieve's reverse count, and the place does not name it
    (see the walk below)."""
    return json.dumps(trial.get("sessions"))


def _of_run(mine, s, mode):
    """[s947a] The published trials among `mine` whose provenance holds this survivor: skip range, skip mode and the
    seed range of the run that published them (window_optimizer_bayesian.py describe_published_generation). A field
    that a record lacks narrows nothing, so it can only leave a doubt, which is refused."""
    seed = int(s["seed"])
    return [t for t in mine if all(t.get(k, s[k]) == s[k] for k in ("skip_min", "skip_max"))
            and mode in t.get("rows_by_skip_mode", (mode,))
            and t.get("seed_start", seed) <= seed < t.get("seed_start", seed) + t.get("seed_count", 1)]


def attach(survivors, train, holdout, root, prng_type, mod, temporal_window_size):
    """Put the record on every survivor, in place, or refuse and leave every row as it was. None is dropped.
    Returns one line for each group of survivors: its trial, window and the number of draws compared."""
    from agents.watcher_loop import aligned_workspace
    from hybrid_strategy import get_all_strategies
    from miner.dataset_authority import resolve_pointer
    from pool_contract import load_rows
    from utils.prng_encoding import decode_prng_type, decode_skip_mode

    rows = load_rows(resolve_pointer(aligned_workspace(root).watch_pointer).path)
    sessions = sorted({r["session"] for r in rows})
    split = len(train)
    if len(sessions) != 1 or [r["draw"] for r in rows[:split + len(holdout)]] != train + holdout:
        raise ValueError(f"the histories are not the first draws of a practice stream with one session "
                         f"(it holds {sessions})")
    _refuse_shared_seeds(survivors)
    trials = json.loads((Path(root) / "optimal_window_config.json").read_bytes()).get("published_trials") or []
    strategies = [(s.max_consecutive_misses, s.skip_tolerance) for s in get_all_strategies()]
    fewest = fewest_compared(temporal_window_size)
    groups = {}
    for s in survivors:
        groups.setdefault(tuple(int(s[k]) for k in GROUP_KEYS), []).append(s)
    lines, made = [], []
    for (trial, size, first, skip_min, skip_max, mode, family), members in groups.items():
        mode, family = decode_skip_mode(mode), decode_prng_type(family)
        name = f"trial {trial} (window {size} at {first})"
        mine = [t for t in trials if (t["row_trial_number"], t["window_size"], t["offset"]) == (trial, size, first)]
        compared = split - first - size
        if (prng_type, mod, family.removesuffix("_hybrid")) != ("java_lcg", 1000, "java_lcg"):
            raise ValueError(f"{name}: sequence_alignment knows java_lcg with mod 1000 only, not {family} with mod {mod}")
        parts = {}      # [s947a] other settings under this number and window: the survivors' provenance decides
        for s in (members if len(mine) > 1 else []):        # [s948a] whatever their settings
            own = _of_run(mine, s, mode)
            parts.setdefault(tuple(map(id, own)), (own, []))[1].append(s)
        parts = list(parts.values()) or [(mine, members)]
        for own, held in parts:
            if len({_used(t, mode) for t in own}) > 1:
                runs = sorted({str(t.get("run_id")) for t in own})
                raise ValueError(f"{name}: survivor {held[0]['seed']} fits {len(own)} published trials of the runs "
                                 f"{runs} with other sessions, and their skip range, skip mode "
                                 "and seed range do not tell them apart")
            if not own or any(t["sessions"] != sessions for t in own):
                searched = [t["sessions"] for t in own] or "not known"
                raise ValueError(f"{name} searched the sessions {searched}; this run is {sessions}")
        if compared < 0:
            raise ValueError(f"{name} reaches into the holdout, which starts at draw {split}")
        if compared < fewest:
            raise ValueError(f"{name} leaves {compared} draws between the window and the holdout; the inputs need "
                             f"at least {fewest} (temporal window {temporal_window_size})")
        if mode == "constant" and (skip_min, skip_max) != SEARCHED:
            raise ValueError(f"{name}: skip range {[skip_min, skip_max]} is not {list(SEARCHED)}; the range that "
                             "was searched is not kept")
        window = np.array(train[first:first + size])
        for own, part in ((own, p[at:at + CHUNK]) for own, p in parts for at in range(0, len(p), CHUNK)):
            seeds = np.array([s["seed"] for s in part], np.uint64)
            if mode == "constant":
                walks, back = _constant(seeds, window), _constant(seeds, window[::-1])[0]
            else:
                walks, back = _variable(seeds, window, strategies, own[0]["reverse_threshold"])
                # [s948a] candidates that differ only in reverse threshold: the count matches the sieve's under one of
                # them, or the check below refuses it; the place is the same under every one of them
                saved = np.array([round(s["reverse_matches"] * size) for s in part])
                for other in sorted({t["reverse_threshold"] for t in own} - {own[0]["reverse_threshold"]}):
                    if (back == saved).all():                # [s956a] every count matches: done
                        break
                    back = np.where(back == saved, back, _variable(seeds, window, strategies, other)[1])
            for s, (hits, last, output, gap), reverse in zip(part, walks.T.tolist(), back.tolist()):
                saved = [round(s[k] * size) for k in ("forward_matches", "reverse_matches")]
                if saved != [hits, reverse]:
                    raise ValueError(f"survivor {s['seed']} of {name}: the sieve counted {saved} forward and reverse "
                                     f"matches, the walk made again has {[hits, reverse]}: wrong window or wrong draws")
                walk = {"seed": int(s["seed"]), "session": sessions[0], "window_first_row": first, "window_size": size,
                        "skip_mode": mode, "last_hit": last, "output": output, "hits": hits, "reverse_hits": reverse,
                        "counts_agree": True}
                continuation = {"rule": RULE, "status": "hypothesis", "gap": gap}
                made.append((s, {"walk": walk, "continuation": continuation, "draws_compared": compared}))
        lines.append(f"{name}, {mode} skip: {len(members)} survivors, {compared} draws compared "
                     f"(rows {first + size} to {split - 1}), at least {fewest}")
    records_of([dict(s, **{SETTING: place}) for s, place in made], split, sessions)     # as every reader checks it
    for s, place in made:
        s[SETTING] = place
    return lines
