#!/usr/bin/env python3
"""Mutants of scraper unit U4. Run it only inside a throw-away tree (a `git archive` copy):

    python3 tests/scraper_u4_mutants.py --tree /tmp/some_tree [ID ...]

Each mutant changes the text of one or more files, runs its own tests in one process, and puts the
files back. KILLED needs a named test that fails or errs after a clean load; a load error or a
time-out does not count. The numbers are REV9 section 9.6's; an `N-` name is this unit's own."""
import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

X, G, S, C, EV, IGN = ("daily3_scraper.py", "utils/scraper_guards.py", "utils/scraper_sources.py",
                       "utils/scraper_config.py", "utils/scraper_evidence.py", ".gitignore")
SERVICE, TIMER = ("docs/scraper_6p2/daily3scraper.service.txt",
                  "docs/scraper_6p2/daily3scraper.timer.txt")
READ = "                got.append(S.read_page(pl, res, base[\"frontier\"], sch))\n"
FETCH = "                res = self.link.fetch(pl.page.host, pl.page.path)\n"
LOOK = "        return RUNNING if IMAGE_MARK in names else CLEAR\n"
DUE_FAIL = "        if self._due(c, now):\n            self._say_not_open(s)\n"
SETTINGS = "                settings=cfg.settings, now=self.last_fetch,"


def wait(n):
    return ("                settings=D.Settings(**{**cfg.settings.__dict__, "
            f"'official_late_notice_seconds': {n}}}), now=self.last_fetch,")


# id: (what it breaks, [(file, old text, new text)], tests)
MUTANTS = {
    "10": ("leave a failed page out and decide without it",
           [(X, READ, "                if res.ok:\n    " + READ)], "TestPages"),
    "18a": ("trust a wrong declared count",
            [(S, "bool(rows) and declared == len(rows)", "bool(rows)")], "TestPages"),
    "18b": ("take an empty page for a whole one",
            [(S, "bool(rows) and declared == len(rows)", "declared == len(rows)")], "TestPages"),
    "19a": ("pass an error text on from the intake",
            [(X, "        except BaseException:                  # no text of it is kept: it can hold "
                 "page content\n            code = \"INTAKE_ABORTED\"\n",
              "        except BaseException as e:\n            code = \"INTAKE_ABORTED \" + str(e)\n")],
            "TestIntake"),
    "19b": ("pass an error text on from the stage",
            [(X, "        except Exception:                      # its message can name a staged file\n"
                 "            status, name = \"REFUSED\", None",
              "        except Exception as e:\n            self.env.say(str(e))\n"
              "            status, name = \"REFUSED\", None")], "TestNoValue"),
    "19c": ("let the option parser echo the rejected text",
            [(X, "        raise Stop(\"BAD_OPTION\")\n\n\ndef",
              "        raise Stop(\"BAD_OPTION \" + message)\n\n\ndef")], "TestNoValue"),
    "30": ("fetch outside the intake in a dry run",
           [(X, "            info, fetched = PC.outcome_known_intake(\n",
             "            info, fetched = (PC.outcome_known_intake if self.stage else (\n"
             "                lambda p, r, **k: ({'known_utc': '', 'keys_read': [], 'keys_written': [],"
             " 'adopted': []}, r()[1])))(\n")], "TestIntake"),
    "31": ("write known lines only for draws the official site has",
           [(S, "    for f in fetched:\n        for s in f.unit.sightings:\n            if D.is_valid",
             "    for f in fetched:\n        if f.unit.source != D.SRC_O:\n            continue\n"
             "        for s in f.unit.sightings:\n            if D.is_valid")], "TestIntake"),
    "42": ("stop the run when a page fails",
           [(X, READ, "                if not res.ok:\n"
                      "                    raise IntakeAborted('PAGE')\n" + READ)], "TestPages"),
    "44": ("count a session not yet drawn as a failed page",
           [(S, "_whole(declared, rows), cover",
             "_whole(declared, rows) and any(r.date == today and r.session == 'evening' "
             "for r in rows), cover")], "TestPages"),
    "46": ("remove the staging line from .gitignore",
           [(IGN, "data/dataset_staging/\n", "")], "TestTree"),
    "N-config-ignored": ("remove the settings' exception from .gitignore",
                         [(IGN, "!/configs/scraper_6p2.json\n", "")], "TestTree"),
    "48a": ("write a known line for a row after the request",
            [(S, " and D.scheduled_epoch(s.key, sch) <= f.unit.request_time:", ":")], "TestPages"),
    "48b": ("give the page a later request time",
            [(S, "D.ST_OK, res.request_time,", "D.ST_OK, res.request_time + 7200,")], "TestPages"),
    "69": ("write known lines and close the intent after an abort",
           [(X, FETCH, "                try:\n    " + FETCH + "                except BaseException:\n"
             "                    self.last_fetch = self.env.now()\n"
             "                    return S.seen_keys(got, sch), got\n")], "TestIntake"),
    "70": ("judge 'future' by the run's start",
           [(X, "S.read_page(pl, res, base", "S.read_page(pl, S.FetchOutcome(res.ok, start, "
                                             "res.body, res.code), base")], "TestPages"),
    "71a": ("allow a dry run inside the closed window",
            [(X, "        if G.window_closed(", "        if self.stage and G.window_closed(")],
            "TestWindow"),
    "71b": ("leave out the second look at the window",
            [(X, "                self.window(read_authority(self.root))\n", "                pass\n")],
            "TestWindow"),
    "71c": ("close the window after a partial stage",
            [(G, "D.phys(newest_key) >= D.phys(latest_due(now, schedule))", "True")], "TestWindow"),
    "129": ("accept two backups without the official site before the wait",
            [(X, SETTINGS, wait(1))], "TestPages"),
    "132": ("hold a draw past the wait", [(X, SETTINGS, wait(10**8))], "TestPages"),
    "133": ("give the wait a default in code",
            [(C, "    gone = _names(o, _TOP",
              "    o.setdefault('official_late_notice_seconds', 86400)\n    gone = _names(o, _TOP")],
            "TestSettings"),
    "139": ("put the run's own value into a report the owner reads",
            [(EV, "\"code\": d.code, \"sources\": dict(d.sources)}",
              "\"code\": d.code, \"sources\": dict(d.sources), \"seen\": [s.value for f in fetched "
              "for s in f.unit.sightings if s.key == k]}")], "TestNoValue"),
    "162": ("leave the reach out of the report",
            [(EV, "\"official_reach\": r,", "\"official_reach\": None,")], "TestPages"),
    "164": ("print the record's content",
            [(X, "            new = self.notice(n.code, target",
              "            self.env.say((self.root / rec).read_text())\n"
              "            new = self.notice(n.code, target")], "TestNoValue"),
    "165": ("put a page's sha256 into the stage report",
            [(EV, "\"detail\": f.detail,", "\"detail\": f.sha256,")], "TestNoValue"),
    "166": ("put the value into the record's file name",
            [(EV, "f\"{key[0]}_{key[1]}_{UNSEEN}.jsonl\"",
              "f\"{key[0]}_{key[1]}_{UNSEEN}_{[x['shown'] for x in lines if x['shown']][1]['value']}"
              ".jsonl\"")], "TestNoValue"),
    "168": ("overwrite the record when a site changes its row",
            [(EV, "            append_durable(path, data)\n",
              "            path.write_bytes(data)\n")],
            "TestRowsAndNotices"),
    "169": ("write the notice when the record failed, as if it stood",
            [(X, "fetched) or \"NOT_WRITTEN\"", "fetched) or 'x'")],
            "TestRowsAndNotices"),
    "170a": ("let a record folder lead out of the staging area",
             [(EV, "        if not Path(os.path.realpath(folder)).is_relative_to(", "        if False and "
                   "not Path(os.path.realpath(folder)).is_relative_to(")], "TestRowsAndNotices"),
    "170b": ("make the record readable by other accounts",
             [(EV, "os.O_NOFOLLOW, 0o600)", "os.O_NOFOLLOW, 0o644)")], "TestRowsAndNotices"),
    "172": ("end the run without the notice",
            [(G, "            self._say_not_open(s)\n            return\n", "            return\n")],
            "TestFloorLog"),
    "173": ("write it only once", [(G, DUE_FAIL, "")], "TestFloorLog"),
    "174": ("use a number in code for the repetition",
            [(G, "// self.repeat)", "// 86400)")], "TestFloorLog"),
    "175": ("leave the file's name out",
            [(G, "        f = {\"file\": self.rel, \"error_kind\"",
              "        f = {\"file\": \"\", \"error_kind\"")], "TestFloorLog"),
    "176": ("ask a site before the trial",
            [(X, "        self.trials()\n", "        self.env.transport.open_run({}, cfg.allowed)."
                                            "fetch(cfg.pages[0].host, cfg.pages[0].path)\n"
                                            "        self.trials()\n")], "TestFloorLog"),
    "177": ("resolve it without a trial that worked",
            [(G, "                self._fail(s, x, now)\n                self._flush(s)\n",
              "                self._fail(s, x, now)\n                self._end_not_open(s, "
              "\"OPENS_AGAIN\")\n                self._flush(s)\n")], "TestFloorLog"),
    "178": ("go on writing after the file opens",
            [(G, "                    self._end_not_open(s, \"OPENS_AGAIN\")\n",
              "                    self._say_not_open(s) if self._due(c, now) else None\n")],
            "TestFloorLog"),
    "179": ("take a damaged line for a log that cannot be opened",
            [(G, "            return OPENS, data\n", "            if data and data[-1:] != b'\\n':\n"
              "                return NOT_OPEN, 'read error'\n            return OPENS, data\n")],
            "TestFloorLog"),
    "183": ("end the notice when the log opens but is changed",
            [(G, "                if back and not c[\"needs_durable\"]:",
              "                if not c[\"needs_durable\"]:")], "TestFloorLog"),
    "184": ("compare the length only",
            [(G, "hashlib.sha256(data[:mark[\"length\"]]).hexdigest() != mark[\"sha256\"]", "False")],
            "TestFloorLog"),
    "185": ("compare the hash of the whole file",
            [(G, "hashlib.sha256(data[:mark[\"length\"]])", "hashlib.sha256(data)")], "TestFloorLog"),
    "186": ("move the mark after a failed comparison",
            [(G, "                case = {\"mark\": active,", "                case = {\"mark\": "
                                                            "s[\"second\"],")], "TestFloorLog"),
    "187": ("take a missing log for a new one",
            [(G, "            data = x\n", "            data = x\n            if data is None:\n"
                                           "                s[\"mark\"] = None\n")], "TestFloorLog"),
    "188": ("leave the notice of its own out",
            [(G, "                self._say_changed(s, case, data)\n            elif",
              "                pass\n            elif")], "TestFloorLog"),
    "189a": ("take a fresh mark in silence when the state file is gone",
             [(G, "lost=self.ran_before)\n        except", "lost=False)\n        except")],
             "TestFloorLog"),
    "189b": ("take a fresh mark in silence when the state file is damaged",
             [(G, "            return self._fresh(lost=True)", "            return self._fresh(lost="
                                                               "False)")], "TestFloorLog"),
    "191": ("stop the fetch because the log changed",
            [(X, "        if st[\"state\"] == G.BUSY:", "        if st[\"changed_cases\"]:\n"
              "            raise Stop(\"CHANGED\")\n        if st[\"state\"] == G.BUSY:")],
            "TestFloorLog"),
    "192": ("watch the ledger only",
            [(X, "(LEDGER_REL, str(self.receipts.relative_to(self.root))):", "(LEDGER_REL,):")],
            "TestSealFiles"),
    "193": ("one clock for both files",
            [(G, "(Path(rel).name + \".mark.json\")",
              "((Path(rel).name if floor else 'seal') + \".mark.json\")")], "TestSealFiles"),
    "194": ("write the seal notice only once", [(G, DUE_FAIL, "")], "TestSealFiles"),
    "195": ("a number in code for the seal repetition",
            [(G, "// self.repeat)", "// (self.repeat if self.floor else 86400))")], "TestSealFiles"),
    "197": ("end it when the file opens shorter",
            [(G, "                if back and not c[\"needs_durable\"]:",
              "                if not c[\"needs_durable\"]:")], "TestSealFiles"),
    "198": ("hold the fetch while a seal file does not open",
            [(X, "                self._note(t)\n", "                self._note(t)\n"
              "                if t._load()[\"not_open\"]:\n                    raise Stop(\"SEAL\")\n")],
            "TestSealFiles"),
    "225": ("leave the old mark in place after a valid entry",
            [(G, "            s[\"changed\"].remove(case)\n", "")], "TestFloorLog"),
    "226": ("do not check the accepted bytes",
            [(G, "        if _begins(data, {\"length\": e[\"accepted_length\"], \"sha256\": "
                 "e[\"accepted_sha256\"]}):", "        if False:")], "TestFloorLog"),
    "227": ("write the line before the mark is durable",
            [(G, "        self._save(s)\n        self.notice_failed, self.failed = False, []\n",
              "        self._save({**s, \"outbox\": []})\n"
              "        self.notice_failed, self.failed = False, []\n")],
            "TestFloorLog"),
    "228": ("let one entry end every later finding",
            [(G, "        if e[\"remembered_length\"] != m[\"length\"] or e[\"remembered_sha256\"] != "
                 "m[\"sha256\"]:", "        if False:"),
             (G, "            if ident in s[\"handled\"]:", "            if False:")], "TestFloorLog"),
    "229": ("refuse the run because an entry does not fit",
            [(X, "        if st[\"state\"] == G.BUSY:", "        if st[\"entry\"]:\n"
              "            raise Stop(\"ENTRY\")\n        if st[\"state\"] == G.BUSY:")],
            "TestFloorLog"),
    "N-approval": ("do not look at the approval's numbers",
                   [(G, "        if not isinstance(a, dict) or any(k not in a or type(a[k]) is not "
                        "type(e[k])\n                                          or a[k] != e[k] for k in "
                        "four) \\\n                or not (", "        if not (")], "TestFloorLog"),
    "265": ("hand U3 no look of its own",
            [(X, "image_look=self.image.look_held))", "image_look=lambda: G.CLEAR))")], "TestImage"),
    "266": ("look only before the version file",
            [(X, "            if self.stage:\n                self.wait_for_image()\n", ""),
             (X, "                if self.stage and self.image.look() != G.CLEAR:\n"
                 "                    continue\n", "")], "TestImage"),
    "267": ("go ahead after a fixed time",
            [(G, LOOK, "        self.n = getattr(self, 'n', 0) + 1\n"
                       "        return RUNNING if IMAGE_MARK in names and self.n < 100 else CLEAR\n")],
            "TestImage"),
    "268": ("end with an error instead of waiting",
            [(X, "            self.image.waiting(self.env.now())\n",
              "            raise Stop(\"IMAGE\", EXIT_WAIT)\n")], "TestImage"),
    "269": ("write no notice", [(G, "        if not self.told and now", "        if False and now")],
            "TestImage"),
    "270": ("a number in code for the 30 minutes",
            [(G, "self.after = notice_seconds", "self.after = 1800")], "TestImage"),
    "271": ("set the clock back at a restart",
            [(G, "    def waiting(self, now):\n        self._load()\n",
              "    def waiting(self, now):\n")], "TestImage"),
    "272": ("hold the stage lock while waiting",
            [(G, "            os.close(fd)\n\n    def look_held", "            pass\n"
                                                                 "\n    def look_held")],
            "TestImage.test_no_lock_is_held_while_waiting"),
    "273": ("skip the checks after the wait",
            [(X, "        while True:\n            if self.stage:\n                self.wait",
              "        self.early = read_authority(self.root)\n"
              "        while True:\n            if self.stage:\n                self.wait"),
             (X, "        base = read_authority(self.root)\n        self.trials()",
              "        base = self.early\n        self.trials()")], "TestImage"),
    "274": ("look without the stage lock",
            [(G, "            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)\n            return self.look_held()",
              "            return self.look_held()")], "TestImage"),
    "284": ("go ahead when the mark cannot be read",
            [(G, "        except OSError:\n            return CANNOT_TELL\n        return RUNNING",
              "        except OSError:\n            return CLEAR\n        return RUNNING")], "TestImage"),
    "285": ("remove a mark after a fixed time",
            [(G, LOOK, "        self.n = getattr(self, 'n', 0) + 1\n        if self.n == 100:\n"
                       "            os.unlink(self.marks / IMAGE_MARK)\n" + LOOK)], "TestImage"),
    "287": ("no notice for a stage that cannot tell",
            [(X, "            self.image.waiting(self.env.now())\n",
              "            if self.image.look() == G.RUNNING:\n"
              "                self.image.waiting(self.env.now())\n")], "TestImage"),
    "N-limits": ("open the transport without the limits",
                 [(X, "open_run(dict(cfg.limits),", "open_run({},")], "TestSettings"),
    "N-gap": ("allow a gap under 5 seconds",
              [(C, "lim[\"min_gap_seconds\"] >= 5", "lim[\"min_gap_seconds\"] >= 1")], "TestSettings"),
    "N-retries": ("allow more than 2 retries",
                  [(C, "0 <= lim[\"max_retries\"] <= 2", "0 <= lim[\"max_retries\"]")],
                  "TestSettings"),
    "N-waits": ("allow any wait before a retry, Retry-After or crawl delay",
                [(C, " and low <= lim[k] <= high)", ")")], "TestSettings"),
    "N-waits-int": ("take a wait that is no plain int",
                    [(C, "(_pos_int(lim[k]) and low <= lim[k] <= high)",
                      "(isinstance(lim[k], (int, float)) and low - 5 <= lim[k] <= high)")],
                    "TestSettings"),
    "N-agent-unset": ("do not say that the user agent is not set",
                      [(C, "        unset.append(\"limits.user_agent\")\n", "        pass\n")],
                      "TestOldPathAndDryRun"),
    "N-agent": ("take an empty user agent",
                [(C, " is str and lim[\"user_agent\"].strip())", " is str)")], "TestSettings"),
    "N-limits-unknown": ("take an unknown limit",
                         [(C, "*RULED_WAITS}, \"limits.\", bad)", "*RULED_WAITS, *lim}, \"limits.\", bad)")],
                         "TestSettings"),
    "N-names-stop": ("name the missing settings only and stop there",
                     [(C, "    o = {**dict.fromkeys(gone), **o}",
                       "    if bad:\n        raise ConfigError(bad)\n    o = {**dict.fromkeys(gone), **o}")],
                     "TestSettings"),
    "N-plan-only": ("fetch in a dry run while a limit is not set",
                    [(X, "        elif any(x != \"stage_image_look_seconds\" for x in cfg.unset):",
                      "        elif False:")], "TestOldPathAndDryRun"),
    "N-U4-5": ("accept what is not a plain int", [(C, "type(v) is int and v > 0",
                                                   "isinstance(v, int) and v > 0")], "TestSettings"),
    "N-repeated-name": ("accept a repeated setting",
                        [(C, "        if k in out:\n            raise ValueError\n", "")],
                        "TestSettings"),
    "N-old-options": ("take the old options",
                      [(X, "    if a.json or a.recent:", "    if False:")], "TestOldPathAndDryRun"),
    "N-extreme": ("ask lotteryextreme inside the wait",
                  [(S, "        if p.source == D.SRC_EXTREME and not waited:", "        if False:")],
                  "TestPages"),
    "N-binding": ("take any of two values", [(EV, " or len(values) != 1:", ":")],
                  "TestRowsAndNotices"),
    "N-winner": ("take lottery.net's value before the official one",
                 [(EV, "src = D.SRC_O if kd.sources[D.SRC_O] == D.AGREES else D.SRC_NET",
                   "src = D.SRC_NET")], "TestRowsAndNotices"),
    "N-veto": ("hold the draw when its record fails",
               [(X, "            self.problems.append(\"RECORD_NOT_WRITTEN\")\n            return None\n",
                 "            raise Stop(\"RECORD_NOT_WRITTEN\")\n")], "TestRowsAndNotices"),
    "N-record-written": ("leave out the later RECORD_WRITTEN line",
                         [(X, "            if new is False and rec", "            if False and rec")],
                         "TestRowsAndNotices"),
    "N-stage-believed": ("believe U3 without looking at the pointer",
                         [(X, "        if not now[\"pending\"] or now[\"newest\"] != want:",
                           "        if False:")], "TestRowsAndNotices"),
    "N-never-early": ("tell of a passed slot before the stage",
                      [(X, "            if n.code == D.SLOT_NEVER_DRAWN:\n"
                           "                continue                       # after U3 confirms the stage"
                           "\n            target = {\"date\": n.key[0], \"session\": n.key[1]}\n",
                        "            target = {\"date\": n.key[0], \"session\": n.key[1]}\n"
                        "            if n.code == D.SLOT_NEVER_DRAWN:\n"
                        "                self.notice(n.code, target=target)\n"
                        "                continue\n")], "TestRowsAndNotices"),
    "N-owed-notice": ("overwrite a notice still owed",
                      [(X, "        batches = [b for b in old if b[\"last\"] in base[\"newest\"]]\n",
                        "        batches = []\n")], "TestRowsAndNotices"),
    "N-dry-notices": ("write a dry run's notices to the real file",
                      [(X, "self.root / NOTICES_REL if stage else self.area / ON.OWNER_NOTICES_NAME",
                        "self.root / NOTICES_REL")], "TestFloorLog"),
    "N-U4-1": ("count nothing in the replay",
               [(EV, "            if k in accepted and k not in lost:", "            if False:")],
               "TestReplay"),
    "N-log-address": ("show an address that is not in the settings",
                      [(EV, "            and (r[\"host\"], r[\"path\"]) in ok\n",
                        "            and True\n")], "TestNoValue"),
    # the faults of the attack s715a that no test noticed (its numbers)
    "A02": ("take a request time after now", [(S, "and start <= t <= now", "and start <= t")],
            "TestIntake"),
    "A03": ("no run lock", [(X, "fcntl.flock(lock, fcntl.LOCK_EX)", "pass")], "TestUnnoticedFaults"),
    "A05": ("raw pages and reports readable by other accounts",
            [(G, "def write_durable(path, data: bytes, mode=0o600)",
              "def write_durable(path, data: bytes, mode=0o644)")], "TestUnnoticedFaults"),
    "A07": ("no flush to disk", [(G, "            os.fsync(f.fileno())\n        os.replace",
                                  "        os.replace")], "TestUnnoticedFaults"),
    "A13": ("accept a repeated page",
            [(C, "if len({(p.host, p.path) for p in pages}) != len(pages):", "if False:")],
            "TestUnnoticedFaults"),
    "A14": ("accept a backup page without a first date",
            [(C, "(p[\"from\"] is None and src == D.SRC_O)", "(p[\"from\"] is None)")],
            "TestUnnoticedFaults"),
    "A15": ("do not check the provenance word",
            [(C, "if spec[\"provenance\"] not in D.PROVENANCE_WORDS:", "if False:")],
            "TestUnnoticedFaults"),
    "A16": ("pass free text of the transport on as a code",
            [(S, "d = res.code if type(res.code) is str and _CODE_RE.fullmatch(res.code) else "
                 "\"NO_CODE\"", "d = str(res.code)")], "TestUnnoticedFaults"),
    "A17": ("write no file of held draws", [(X, "        if q is not None:", "        if False:")],
            "TestUnnoticedFaults"),
    "A18": ("count every pair as agreeing",
            [(EV, "p[\"agree\"] += va == vb", "p[\"agree\"] += 1")], "TestFixRound1"),
    "A19": ("go on while the floor log is busy",
            [(X, "raise Stop(\"FLOOR_LOG_BUSY\", EXIT_WAIT)", "pass")],
            "TestFloorLog.test_lock_file_and_busy"),
    "A21": ("leave the window open when a seal file cannot be read",
            [(G, "    except FileNotFoundError:\n        return False\n    except OSError:\n"
                 "        return True\n", "    except OSError:\n        return False\n")],
            "TestFixRound1"),
    "A23": ("hide the robots line in the log",
            [(EV, "ok = set(allowed) | {(h, \"/robots.txt\") for h, _ in allowed}",
              "ok = set(allowed)")], "TestUnnoticedFaults"),
    "A24": ("report a failed run as good",
            [(X, "\"dry_run\", \"failed\": failed,", "\"dry_run\", \"failed\": False,")],
            "TestUnnoticedFaults"),
    "A25": ("accept two tables on one page", [(S, "if p.tables != 1 or", "if p.tables < 1 or")],
            "TestUnnoticedFaults"),
    "A26": ("a time limit on the unit", [(SERVICE, "TimeoutStartSec=infinity", "TimeoutStartSec=90")],
            "TestTree"),
    "A28": ("a valid time in the timer",
            [(TIMER, "OnCalendar=OWNER-TO-SET", "OnCalendar=*-*-* 19:00:00")], "TestTree"),
    "A29": ("accept stored rows with a bad value",
            [(X, "or not D.value_shape_ok(r.get(\"draw\")) ", "")], "TestUnnoticedFaults"),
    "A31": ("do not pass the never-drawn wait on",
            [(X, SETTINGS, "                settings=D.Settings(**{**cfg.settings.__dict__, "
                           "'never_drawn_wait_seconds': 1}), now=self.last_fetch,")],
            "TestUnnoticedFaults"),
    "A34": ("do not check the shape of a host",
            [(C, "if host is not None and not (type(host) is str and _HOST_RE.fullmatch(host)):",
              "if False:")], "TestUnnoticedFaults"),
    "A35": ("do not check the shape of a path",
            [(C, "ok = type(p[\"path\"]) is str and _PATH_RE.fullmatch(p[\"path\"])",
              "ok = type(p[\"path\"]) is str")], "TestUnnoticedFaults"),
    # fix round 1
    "F-G1a": ("close an older intent in a run without a page",
              [(X, "                raise NothingSeen\n", "                pass\n")], "TestFixRound1"),
    "F-G1b": ("close an older intent when the window is found closed",
              [(X, "                return nothing_seen([])\n", "                return [], []\n")],
              "TestFixRound1"),
    "F-G1c": ("leave every run without a page open",
              [(X, "KNOWN_REL)) > 1:", "KNOWN_REL)) > 0:")], "TestFixRound1"),
    "F-G2a": ("do not look at the ledger",
              [(G, "(_holds_lines(ledger) and not PC.ledger_is_header_only(ledger))", "False")],
              "TestFixRound1"),
    "F-G2b": ("do not look at the grade file", [(G, " or _holds_lines(grades) ", " ")],
              "TestFixRound1"),
    "F-G2c": ("do not look at the marks",
              [(G, "        or _mark_held_lines(marks, receipts) \\\n"
                   "        or _mark_held_lines(marks, ledger, PC.SETUP_HEADER_LEN + 1)\n",
                "        or False\n")], "TestFixRound1"),
    "F-G2d": ("take the setup header for a seal",
              [(G, " and not PC.ledger_is_header_only(ledger))", ")")], "TestFixRound1"),
    "F-G2e": ("count only receipts that can be read",
              [(G, "return _holds_lines(receipts) or", "return bool(PC.read_receipts(receipts)) or")],
              "TestFixRound1"),
    "F-G3a": ("do not keep a notice that was not written",
              [(X, "        if got is None:\n", "        if False:\n")], "TestFixRound1"),
    "F-G3b": ("do not try owed notices again", [(X, "        self.send_owed()\n", "")],
              "TestFixRound1"),
    "F-G3c": ("keep an owed notice after it is written",
              [(X, "            self._keep_owed(left)\n", "            pass\n")],
              "TestFixRound1.test_owed_notice_is_written_after_the_release"),
    "F-log": ("do not log a lost notice",
              [(X, "            self.log_error(\"NOTICE_NOT_WRITTEN\", {\"notice\": code, "
                   "\"target\": fields[\"target\"]})\n", "")], "TestFixRound1"),
    "F-log-guard": ("do not log a lost notice of a guard",
                    [(X, "                self.log_error(\"NOTICE_NOT_WRITTEN\", about)\n",
                      "                pass\n")], "TestFixRound1"),
    "F-log-image": ("do not log a lost notice of the image wait while it waits",
                    [(X, "if self.image.notice_failed and not logged:", "if False:")],
                    "TestFixRound1"),
    "F-hold": ("hold the draws when a notice cannot be written",
               [(X, "        self.source_notices(dec, fetched, base[\"stored\"])\n",
                 "        self.source_notices(dec, fetched, base[\"stored\"])\n        if self.problems:\n"
                 "            raise Stop('NOTICE')\n")], "TestFixRound1"),
    "F-G4": ("make no report when a run stops early",
             [(X, "                    self.leave_report(e.code if",
               "                    (lambda *a, **k: None)(e.code if")],
             "TestFixRound1"),
    "F-G4b": ("make no report when nothing is due",
              [(X, "            self.leave_report(\"NOTHING_DUE\")\n", "")], "TestFixRound1"),
    "F-G5": ("name the committed settings whatever was read",
             [(X, "\"inputs\": {self.config_name:", "\"inputs\": {CONFIG_REL:")], "TestFixRound1"),
    "F-G6a": ("forget an approval that no step record holds",
              [(G, "        self.approval_sha = list(s[\"approvals\"])\n",
                "        self.approval_sha, s[\"approvals\"] = list(s[\"approvals\"]), []\n"
                "        self._save(s)\n")], "TestFixRound1"),
    "F-G6b": ("name an approval in every later step record",
              [(X, "                self.floor.approvals_recorded(approvals)\n",
                "                pass\n")], "TestFixRound1"),
    "F-N1": ("give one reason for every entry", [(G, "\"reason\": why}", "\"reason\": \"NO\"}")],
             "TestFixRound1"),
    "F-G7a": ("add no line when a site changes its row",
              [(EV, "        if there and data:\n", "        if there and False:\n")],
              "TestFixRound1"),
    "F-G7b": ("add a line in every run", [(EV, "        if src in last and (", "        if False and (")],
              "TestFixRound1"),
    "F-G7c": ("leave out a site that has corrected its row",
              [(X, "            if k not in told and os", "            if False and os")],
              "TestFixRound1"),
    "F-G7d": ("take a page that was not read for a changed row",
              [(EV, "not rows and words[src] == D.NOT_READ", "False")], "TestFixRound1"),
    "F-G7e": ("add to a torn line", [(EV, "            data = b\"\\n\" + data\n", "            pass\n")],
              "TestFixRound1"),
    "F-G8": ("leave the record's sha256 out of the step record",
             [(X, "        self.records[rel] = sha\n", "")], "TestFixRound1"),
    "F-G8b": ("show the record's sha256 in the run report",
              [(X, "\"problems\": sorted(set(self.problems)), **self.status, **more}",
                "\"problems\": sorted(set(self.problems)), 'x': self.records, **self.status, **more}")],
              "TestFixRound1"),
    "F-G10": ("compare each site with the winner",
              [(EV, "p[\"agree\"] += va == vb", "p[\"agree\"] += w == (D.AGREES, D.AGREES)")],
              "TestFixRound1"),
    # fix round 2: R- its own, B the faults of s720a that no test saw
    'R-B1a': ('make no report once the run folder has a name',
        [(X, '        if "run_report.json" in self.written or not st \\\n',
          '        if self.folder is not None or not st \\\n')],
        'TestFixRound2'),
    'R-B1b': ('call a run that broke off a good one',
        [(X, '                                      failed=not isinstance(e, (Stop, G.GuardError)))',
          '                                      failed=False)')],
        'TestFixRound2'),
    'R-B1c': ('stop when the emptied outbox cannot be kept',
        [(G, '            except GuardError:       # the notices are out: the run must still say what it found\n                pass\n',
          '            except GuardError:\n                raise\n')],
        'TestFixRound2'),
    'R-Q1': ('compare the stored draws with the sites again',
        [(X, 'if k not in dec.key_decisions and k not in stored]',
          'if k not in dec.key_decisions]')],
        'TestFixRound2'),
    'R-B2a': ('leave the record of a draw that no page shows as it is',
        [(X, '        for k in old:\n',
          '        for k in ():\n')],
        'TestFixRound2'),
    'R-B2b': ('say no row for an official page that begins later',
        [(EV, '                and (f.page.first is not None\n                     or D.phys(key) > min(D.phys(s.key) for s in f.unit.sightings))\n',
          '')],
        'TestFixRound2'),
    'R-B2c': ('take a page of the other session for this one',
        [(EV, ' and f.page.session in (None, key[1])\n',
          '\n')],
        'TestFixRound2'),
    'R-Q1-row': ('say no row for a passed draw that a site shows again',
        [(EV, '        if any(ss for _f, ss in live):',
          '        if False:')],
        'TestFixRound2'),
    'R-B2e': ('take a folder that cannot be listed for an empty one',
        [(X, '            self.problems.append("RECORD_NOT_WRITTEN")\n            return\n        for k in old',
          '            return\n        for k in old')],
        'TestFixRound2'),
    'R-owed-a': ('take every owed entry',
        [(X, '            return False\n\n    def _drop_owed',
          '            return True\n\n    def _drop_owed')],
        'TestFixRound2'),
    'R-owed-b': ('do not log a bad owed entry',
        [(X, '                self.log_error("OWED_NOTICE_NOT_VALID", {"file": p.name, "entry": n})\n',
          '                pass\n')],
        'TestFixRound2'),
    'R-owed-c': ('end with 0 after a bad owed entry',
        [(X, '        self.problems.append("OWED_NOTICE_NOT_VALID")\n',
          '')],
        'TestFixRound2'),
    'R-owed-d': ('keep a bad owed entry in the list',
        [(X, '        self._keep_owed(good)\n\n',
          '\n')],
        'TestFixRound2'),
    'R-owed-e': ("drop the list's old bytes",
        [(X, '            G.write_durable(p.with_name(p.name + ".damaged"), raw)\n',
          '            pass\n')],
        'TestFixRound2'),
    'R-owed-f': ('drop a bad entry that could not be put aside',
        [(X, '            return                             # not kept beside it: it stays, and is skipped again\n',
          '            pass\n')],
        'TestFixRound2'),
    'R-owed-g': ('take an entry without a target',
        [(X, '            return type(fields["target"]) is dict\n',
          '            return True\n')],
        'TestFixRound2'),
    'R-N4a': ('look up a host or path that is no text',
        [(EV, 'type(r.get("host")) is str and type(r.get("path")) is str \\\n            and (r["host"], r["path"]) in ok',
          '(r.get("host"), r.get("path")) in ok')],
        'TestFixRound2'),
    'R-N4b': ('write a number that is none',
        [(EV, ' and math.isfinite(v) else None',
          ' else None')],
        'TestFixRound2'),
    'R-N4c': ('write a number of any length',
        [(EV, 'type(v) is int and v.bit_length() < 64',
          'type(v) is int')],
        'TestFixRound2'),
    'B01': ('a dry run never tries owed notices again',
        [(X, '        self.send_owed()\n',
          '        if self.stage:\n            self.send_owed()\n')],
        'TestFixRound2'),
    'B03': ('make no early report for an entry that does not fit',
        [(X, '(st["changed_cases"] or st["entry"])',
          'st["changed_cases"]')],
        'TestFixRound2'),
    'B04': ('always write stage into the error log',
        [(X, '"mode": "stage" if self.stage else "dry_run", "run_id": self.run_id,\n                "error_code"',
          '"mode": "stage", "run_id": self.run_id,\n                "error_code"')],
        'TestFixRound2'),
    'B05': ('do not flush added lines',
        [(EV, '            data = data[os.write(fd, data):]\n        os.fsync(fd)\n',
          '            data = data[os.write(fd, data):]\n')],
        'TestFixRound2'),
    'B06': ('let others read the error log',
        [(EV, 'os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)',
          'os.O_NOFOLLOW | os.O_NONBLOCK, 0o644)')],
        'TestFixRound2'),
    'B08': ('do not look at the receipts mark',
        [(G, '        or _mark_held_lines(marks, receipts) \\\n',
          '')],
        'TestFixRound2'),
    'B11': ('give the last reason for an entry',
        [(G, 'why = no if why in ("NO_OPEN_FINDING", "NOT_THIS_FINDING") else why',
          'why = no')],
        'TestFixRound2'),
    'B13': ('follow a record that is a link',
        [(EV, 'if path.is_symlink() or not path.is_file():',
          'if not path.is_file():')],
        'TestFixRound2'),
    'B14': ('log only the first lost notice of a guard',
        [(G, 'for code, _f in left]',
          'for code, _f in left[:1]]')],
        'TestFixRound2'),
    'B15': ('owe a never-drawn notice in two places',
        [(X, 'self._write_notice(\n                    D.SLOT_NEVER_DRAWN, {"target": {"date": k[0], "session": k[1]}}) is None',
          'self.notice(\n                    D.SLOT_NEVER_DRAWN, target={"date": k[0], "session": k[1]}) is None')],
        'TestFixRound2'),
    'B16': ('end with 0 after a damaged owed list',
        [(X, '        self.problems.append("OWED_NOTICES_NOT_READ")\n',
          '')],
        'TestFixRound2'),
    'B17': ('take an owed list of a wrong shape',
        [(X, '            if type(owed) is not list:\n                raise ValueError\n',
          '')],
        'TestFixRound2'),
    'B21': ('give the report of a stopped run the wrong code',
        [(X, 'self.leave_report(e.code if isinstance(e, (Stop, G.GuardError))',
          'self.leave_report(e.code if isinstance(e, Stop)')],
        'TestFixRound2'),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", required=True)
    ap.add_argument("ids", nargs="*")
    a = ap.parse_args()
    tree = Path(a.tree).resolve()
    if (tree / ".git").exists():
        sys.exit("REFUSED: a working tree; use a throw-away copy")
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")

    def tests(names, *more):
        try:
            p = subprocess.run([sys.executable, "tests/test_scraper_u4.py", *more, *names], cwd=tree, env=env,
                               capture_output=True, text=True, timeout=60)
        except subprocess.TimeoutExpired:
            return None, "TIME-OUT", 0
        m = re.search(r"^Ran (\d+) test", p.stderr, re.M)
        first = re.search(r"^(?:FAIL|ERROR): (\w+)", p.stderr, re.M)
        return p.returncode, first.group(1) if first else "", int(m.group(1)) if m else 0

    ids = a.ids or list(MUTANTS)
    need = sorted({MUTANTS[i][2] for i in ids})
    rc, first, n = tests(need)
    print(f"clean tree: rc {rc}, {n} tests in {len(need)} classes {first}", flush=True)
    if rc != 0:
        return 1
    killed = 0
    for i in ids:
        what, edits, cls = MUTANTS[i]
        before = {f: (tree / f).read_bytes() for f, _, _ in edits}
        try:
            for f, old, new in edits:
                t = (tree / f).read_text()
                if t.count(old) != 1:
                    raise SystemExit(f"mutant {i}: its text is found {t.count(old)} times in {f}")
                (tree / f).write_text(t.replace(old, new))
                if f.endswith(".py"):
                    compile((tree / f).read_text(), f, "exec")
            rc, first, n = tests([cls], "-f")
        finally:
            for f, b in before.items():
                (tree / f).write_bytes(b)
        ok = rc not in (0, None) and n > 0 and bool(first)
        killed += ok
        print(f"{'KILLED  ' if ok else 'SURVIVED'} {i:16} {what}  [{first or cls}]", flush=True)
    rc, _, n = tests(need)
    print(f"mutants killed: {killed} of {len(ids)}; clean tree after: rc {rc}, {n} tests")
    return 0 if killed == len(ids) and rc == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
