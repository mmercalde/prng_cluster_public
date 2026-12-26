#!/usr/bin/env python3
"""utils/scraper_config.py - scraper unit U4: the committed settings (REV9 section 12, 15.1; 10b).

Every setting is required and none has a default in code. A missing, unknown or malformed one
refuses the run before any request (ConfigError). Values the owner has not set yet stand in the
file as null: they are listed by `unset`, a dry run then prints its plan and page count and
fetches nothing, and --stage is refused.

An error names a setting, never its content.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import date as _date

from utils import draw_source_decide as D

SCHEMA = "tfm.scraper_6p2.config.v1"
WAITS = ("official_late_notice_seconds", "official_late_repeat_seconds",
         "stall_notice_seconds", "never_drawn_wait_seconds")
# limits that may still be null (the owner sets them after the dry run shows the page count)
UNSET_LIMITS = ("run_request_cap", "host_request_cap", "timeout_seconds", "max_page_bytes",
                "request_deadline_seconds")
# "user_agent" (the text a site sees) stands in the limits too, and may still be null
RULED_LIMITS = ("requests_at_once_per_host", "min_gap_seconds", "max_retries")
# owner 2026-12-22 9:25 and 11:15: the wait before a retry is 5 s, then 10 s, never above 60 s; a site
# that asks for more than 120 s, or for a crawl delay above 60 s, is left alone for this run
RULED_WAITS = {"backoff_start_seconds": (5, 60), "backoff_ceiling_seconds": (5, 60),
               "retry_after_limit_seconds": (1, 120), "crawl_delay_limit_seconds": (1, 60)}
LONGEST_WAIT = max(high for _, high in RULED_WAITS.values())
_TOP = {"schema", "schedule", "official_source", *WAITS, "stage_image_wait_notice_seconds",
        "stage_image_look_seconds", "floor_log_changes_handled", "limits", "sources"}
_SOURCE_KEYS = {"host", "provenance", "pages"}
_PAGE_KEYS = {"path", "from", "to", "session"}
_ENTRY_KEYS = {"date", "file", "remembered_length", "remembered_sha256", "accepted_length",
               "accepted_sha256", "reason", "approval_file"}
_HOST_RE = re.compile(r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]*[a-z0-9])?)+", re.A)
_PATH_RE = re.compile(r"/[A-Za-z0-9._~/?=&-]*", re.A)
_SHA_RE = re.compile(r"[0-9a-f]{64}", re.A)
_KEY_RE = re.compile(r"[A-Za-z_]{1,40}", re.A)
_NAME_RE = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9._-]{0,199}", re.A)


class ConfigError(ValueError):
    """The settings cannot be used. `problems` holds fixed names only."""

    def __init__(self, problems):
        self.problems = tuple(problems)
        super().__init__("CONFIG_REFUSED: " + ", ".join(self.problems))


@dataclass(frozen=True)
class Page:
    source: str
    host: str
    path: str
    first: object    # first date the page covers, or None: the page itself shows its reach
    last: object     # last date, or None: up to the day of the request
    session: object  # the one session the page lists, or None: both


@dataclass(frozen=True)
class Config:
    settings: D.Settings
    limits: dict
    pages: tuple
    provenance: dict
    image_wait_notice_seconds: int
    image_look_seconds: object
    handled: tuple
    unset: tuple
    sha256: str

    @property
    def allowed(self):
        """The exact (host, path) pairs that may be asked for."""
        return tuple((p.host, p.path) for p in self.pages)


def _pos_int(v):
    # Beta R2:74 (U4-5): U2 accepts int subclasses; the loader passes plain ints only
    return type(v) is int and v > 0


def _day(v):
    if type(v) is not str:
        return False
    try:
        return _date.fromisoformat(v).isoformat() == v
    except ValueError:
        return False


def _no_repeats(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise ValueError
        out[k] = v
    return out


def _bad_constant(_):
    raise ValueError


def _names(got, want, where, bad):
    """Name each missing and each unknown key of one part (an odd text only as `?`). Returns the
    missing ones."""
    gone = set(want) - set(got)
    bad += [f"missing:{where}{k}" for k in gone]
    bad += [f"unknown:{where}{k if _KEY_RE.fullmatch(k) else '?'}" for k in set(got) - set(want)]
    return gone


def _check_pages(src, spec, bad):
    pages = []
    host = spec["host"]
    if host is not None and not (type(host) is str and _HOST_RE.fullmatch(host)):
        bad.append(f"sources.{src}.host")
        return pages
    if type(spec["pages"]) is not list:
        bad.append(f"sources.{src}.pages")
        return pages
    for i, p in enumerate(spec["pages"]):
        where = f"sources.{src}.pages[{i}]"
        if type(p) is not dict:
            bad.append(where)
            continue
        if _names(p, _PAGE_KEYS, where + ".", bad):
            continue
        ok = type(p["path"]) is str and _PATH_RE.fullmatch(p["path"]) \
            and (p["to"] is None or _day(p["to"])) \
            and (p["session"] is None or p["session"] in D.SESSIONS) \
            and (_day(p["from"]) or (p["from"] is None and src == D.SRC_O))
        if ok and p["from"] and p["to"] and p["from"] > p["to"]:
            ok = False
        if not ok or host is None:
            bad.append(where)
            continue
        pages.append(Page(src, host, p["path"], p["from"], p["to"], p["session"]))
    return pages


def _check_handled(entries, bad):
    if type(entries) is not list:
        bad.append("floor_log_changes_handled")
        return ()
    for i, e in enumerate(entries):
        ok = type(e) is dict and set(e) == _ENTRY_KEYS and _day(e["date"]) \
            and all(type(e[k]) is int and e[k] >= 0
                    for k in ("remembered_length", "accepted_length")) \
            and all(type(e[k]) is str and _SHA_RE.fullmatch(e[k])
                    for k in ("remembered_sha256", "accepted_sha256")) \
            and all(type(e[k]) is str and e[k] for k in ("file", "reason")) \
            and type(e["approval_file"]) is str and _NAME_RE.fullmatch(e["approval_file"])
        if not ok:
            bad.append(f"floor_log_changes_handled[{i}]")
    return tuple(entries)


def parse_config(raw: bytes) -> Config:
    try:
        o = json.loads(raw.decode("utf-8"), object_pairs_hook=_no_repeats,
                       parse_constant=_bad_constant)
    except (ValueError, RecursionError):
        raise ConfigError(["not_json"]) from None
    if type(o) is not dict:
        raise ConfigError(["not_json"])
    bad = []
    gone = _names(o, _TOP, "", bad)
    o = {**dict.fromkeys(gone), **o}           # looked at to the end, so that every bad one is named
    if o["schema"] != SCHEMA:
        bad.append("schema")
    if o["official_source"] != D.SRC_O:
        bad.append("official_source")
    settings = D.Settings(schedule=o["schedule"], **{k: o[k] for k in WAITS})
    bad += D.settings_problems(settings)
    bad += [k for k in WAITS if not _pos_int(o[k])]
    if not _pos_int(o["stage_image_wait_notice_seconds"]):
        bad.append("stage_image_wait_notice_seconds")
    unset = []
    look = o["stage_image_look_seconds"]
    if look is None:
        unset.append("stage_image_look_seconds")
    elif not _pos_int(look):
        bad.append("stage_image_look_seconds")
    handled = _check_handled(o["floor_log_changes_handled"], bad)
    lim = o["limits"]
    if type(lim) is not dict:
        bad.append("limits")
        lim = {}
    else:
        _names(lim, {"user_agent", *UNSET_LIMITS, *RULED_LIMITS, *RULED_WAITS}, "limits.", bad)
    # owner 2026-12-10 10:57: 1 request at a time per host, 5-second gap, at most 2 retries
    if "requests_at_once_per_host" in lim and not (
            type(lim["requests_at_once_per_host"]) is int
            and lim["requests_at_once_per_host"] == 1):
        bad.append("limits.requests_at_once_per_host")
    if "min_gap_seconds" in lim and not (
            type(lim["min_gap_seconds"]) is int and lim["min_gap_seconds"] >= 5):
        bad.append("limits.min_gap_seconds")
    if "max_retries" in lim and not (
            type(lim["max_retries"]) is int and 0 <= lim["max_retries"] <= 2):
        bad.append("limits.max_retries")
    for k, (low, high) in RULED_WAITS.items():
        if k in lim and not (_pos_int(lim[k]) and low <= lim[k] <= high):
            bad.append("limits." + k)
    # the second retry waits twice the start (5 s, then 10 s): the ceiling may not shorten it
    start, ceiling = (lim.get("backoff_" + k + "_seconds") for k in ("start", "ceiling"))
    if lim.get("max_retries") == 2 and _pos_int(start) and _pos_int(ceiling) and ceiling < 2 * start:
        bad.append("limits.backoff_ceiling_seconds")
    if "user_agent" not in lim:
        pass                                   # named above
    elif lim["user_agent"] is None:
        unset.append("limits.user_agent")
    elif not (type(lim["user_agent"]) is str and lim["user_agent"].strip()):
        bad.append("limits.user_agent")
    for k in (k for k in UNSET_LIMITS if k in lim):
        if lim[k] is None:
            unset.append("limits." + k)
        elif not _pos_int(lim[k]):
            bad.append("limits." + k)
    pages, prov = [], {}
    if type(o["sources"]) is not dict:
        bad.append("sources")
    else:
        _names(o["sources"], D.SOURCES, "sources.", bad)
        for src in (s for s in D.SOURCES if s in o["sources"]):
            spec = o["sources"][src]
            if type(spec) is not dict:
                bad.append(f"sources.{src}")
                continue
            if _names(spec, _SOURCE_KEYS, f"sources.{src}.", bad):
                continue
            if spec["provenance"] not in D.PROVENANCE_WORDS:
                bad.append(f"sources.{src}.provenance")
            prov[src] = spec["provenance"]
            got = _check_pages(src, spec, bad)
            if not got:
                unset.append(f"sources.{src}.pages")
            pages += got
        if len({(p.host, p.path) for p in pages}) != len(pages):
            bad.append("sources.repeated_page")
    if bad:
        raise ConfigError(sorted(set(bad) - gone))
    return Config(settings=settings, limits=dict(lim), pages=tuple(pages), provenance=prov,
                  image_wait_notice_seconds=o["stage_image_wait_notice_seconds"],
                  image_look_seconds=look, handled=handled, unset=tuple(unset),
                  sha256=hashlib.sha256(raw).hexdigest())


def load_config(path) -> Config:
    try:
        with open(path, "rb") as f:
            raw = f.read()
    except OSError:
        raise ConfigError(["cannot_read"]) from None
    return parse_config(raw)
