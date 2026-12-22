#!/usr/bin/env python3
"""s520a: attack reproducers for U5a (scripts/verify_dataset_publication.py, Gemini run g908a).

Claude attack agent s520a, 2026-12-21. Synthetic fixtures only; never the default paths.
Runs as a script (unittest). Every test passes on the package as built. A test named
test_limit_* or test_gap_* records what the package does today, so a later change shows.
No BREAK was found, so there is no xfail.
s537a (fix round 2, tests only): the A5 test sets the child's stdout encoding in each
case; two tests added from Beta X-U5A-VERIFIER-OUTPUT R1 (the empty file with a boolean
record_count, and the relative alias target). SWEEP_VALUES holds 34 entries.

Repo root: $S520A_REPO, else the first parent folder holding
scripts/verify_dataset_publication.py. Scratch: $S520A_SCRATCH, else <repo>/s520a_tmp
(made with tempfile.mkdtemp and removed in tearDown).
BASE comparison: `git show 34caccf:scripts/verify_dataset_publication.py`; those tests skip
when git or the commit is not available.

Nothing here measures hit rate.
"""
import contextlib
import hashlib
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

BASE_SHA = "34caccf5f44b980b4e59a5b2e695005a85db8f00"
VERIFIER_REL = os.path.join("scripts", "verify_dataset_publication.py")


def _find_repo():
    env = os.environ.get("S520A_REPO")
    if env:
        return os.path.abspath(env)
    d = os.path.dirname(os.path.abspath(__file__))
    while d != os.path.dirname(d):
        if os.path.isfile(os.path.join(d, VERIFIER_REL)):
            return d
        d = os.path.dirname(d)
    raise RuntimeError("repo root not found")


REPO = _find_repo()
VERIFIER = os.path.join(REPO, VERIFIER_REL)


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _read(path):
    with open(path, encoding="utf-8") as fh:
        return fh.read()


NEW = _load(VERIFIER, "_s520a_vnew")
MARK = "ZZMARKZZ"
THREE = "737"
TS = "20261221T000000000000"


def _records():
    return [
        {"date": "2020-01-01", "session": "midday", "draw": [1, 2, 3]},
        {"date": "2020-01-01", "session": "evening", "draw": [4, 5, 6]},
        {"date": "2020-01-02", "session": "midday", "draw": [7, 8, 9]},
    ]


# Values carrying the marker or a bare three-digit string, including grammar edges:
# a valid prefix followed by content, wrong case, wrong types, nesting, unicode digits.
SWEEP_VALUES = [
    MARK, MARK.lower(), THREE, " " + THREE, THREE + "\n", MARK + "\n", 737, -737, 737.0,
    True, None, [THREE], {MARK: THREE}, {"a": [{"b": MARK}]}, "\u0667\u0663\u0667", "",
    "a" * 64 + MARK, "A" * 64, "a" * 64 + "\n" + THREE, "MIDDAY", "Midday", "midday " + THREE,
    "2020-01-01" + MARK, "2020-02-30", "2020-1-01", "practice-%s-L001" % MARK,
    "practice-a/" + THREE + "-L001", "daily3-combined-L0" + THREE, "daily3-combined-L001\n" + MARK,
    "daily3-%sZ-aaaaaaaaaaaa\n%s" % (TS, MARK), "daily3-%sZ-aaaaaaaaaaaa.json/%s" % (TS, MARK),
    "../" + MARK + "/daily3-%sZ-aaaaaaaaaaaa.json" % TS, MARK + "daily3-%sZ-aaaaaaaaaaaa.json" % TS,
    10 ** 30,
]


class _Base(unittest.TestCase):
    def setUp(self):
        root = os.environ.get("S520A_SCRATCH") or os.path.join(REPO, "s520a_tmp")
        os.makedirs(root, exist_ok=True)
        self.root = tempfile.mkdtemp(prefix="s520a_", dir=root)

    def tearDown(self):
        for dp, dns, fns in os.walk(self.root):
            for n in dns + fns:
                p = os.path.join(dp, n)
                if not os.path.islink(p):
                    try:
                        os.chmod(p, 0o755)
                    except OSError:
                        pass
        shutil.rmtree(self.root, ignore_errors=True)

    def build(self, records=None, mutate=None, alias="symlink", raw_version=None,
              raw_manifest=None):
        d = tempfile.mkdtemp(prefix="fx_", dir=self.root)
        recs = _records() if records is None else records
        body = raw_version if raw_version is not None else json.dumps(recs, indent=1).encode()
        sha = hashlib.sha256(body).hexdigest()
        vid = "daily3-%sZ-%s" % (TS, sha[:12])
        fn = vid + ".json"
        vpath = os.path.join(d, fn)
        with open(vpath, "wb") as f:
            f.write(body)

        def ep(i, dflt):
            if isinstance(recs, list) and recs and isinstance(recs[i], dict):
                return {"date": recs[i].get("date"), "session": recs[i].get("session")}
            return dflt

        m = {
            "manifest_schema_version": 1, "version_id": vid, "filename": fn, "sha256": sha,
            "size_bytes": len(body),
            "record_count": len(recs) if isinstance(recs, list) else 0,
            "first_draw": ep(0, {"date": "2020-01-01", "session": "midday"}),
            "last_draw": ep(-1, {"date": "2020-01-02", "session": "midday"}),
            "published_utc": "2026-12-21T00:00:00.000000Z",
            "dataset_lineage_id": "daily3-combined-L001", "predecessor_sha256": None,
            "notes": {"fixture": "synthetic"},
        }
        if mutate:
            mutate(m)
        mpath = os.path.join(d, "daily3_current.json")
        with open(mpath, "wb") as f:
            f.write(raw_manifest if raw_manifest is not None else json.dumps(m).encode())
        apath = os.path.join(d, "daily3.json")
        if alias == "symlink":
            os.symlink(fn, apath)
        elif alias == "copy":
            shutil.copyfile(vpath, apath)
        return {"dir": d, "manifest": mpath, "alias": apath, "sha": sha, "vid": vid, "fn": fn,
                "vpath": vpath, "size": len(body), "m": m,
                "count": len(recs) if isinstance(recs, list) else None}

    @staticmethod
    def inproc(mod, argv):
        out, err = io.StringIO(), io.StringIO()
        rc, exc = None, None
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                rc = mod.main(argv)
            except SystemExit as e:
                rc = e.code
            except BaseException as e:  # noqa: BLE001
                exc = e
        return rc, out.getvalue(), err.getvalue(), exc

    @staticmethod
    def child(argv, cwd):
        p = subprocess.run([sys.executable, VERIFIER] + argv, capture_output=True, text=True,
                           cwd=cwd, timeout=60, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
        return p.returncode, p.stdout, p.stderr

    @staticmethod
    def scrub(text, fx):
        """Remove what the rule lets through, so any marker left is a leak."""
        t = text.replace(fx["dir"], "<FX>")
        t = re.sub(r"daily3-[0-9]{8}T[0-9]{12}Z-[0-9a-f]{12}(\.json)?", "<VID>", t)
        t = re.sub(r"[0-9a-f]{12,}", "<HEX>", t)
        t = t.replace("on disk %d" % fx["size"], "on disk <N>")
        if fx.get("count") is not None:
            t = t.replace("counted %d" % fx["count"], "counted <N>")
        return t

    def leaks(self, text, fx):
        t = self.scrub(text, fx).lower()
        return [k for k in (MARK.lower(), THREE) if k in t]

    def assert_no_leak(self, fx, label, child=False):
        for quiet in (False, True):
            argv = ["--manifest", fx["manifest"], "--alias", fx["alias"]] + (
                ["--quiet"] if quiet else [])
            rc, out, err, exc = self.inproc(NEW, argv)
            self.assertIsNone(exc, "%s quiet=%s raised %r" % (label, quiet, exc))
            self.assertEqual(err, "", "%s quiet=%s stderr" % (label, quiet))
            self.assertIn(rc, (0, 1, 2))
            self.assertEqual(self.leaks(out, fx), [], "%s quiet=%s:\n%s" % (label, quiet, out))
            if child:
                rc2, out2, err2 = self.child(argv, self.root)
                self.assertEqual((rc2, out2, err2), (rc, out, ""), label)


class TestLeakSweep(_Base):
    """Attack 1: no manifest, record, endpoint, version-file or alias input prints content."""

    def test_detector_sees_a_leak(self):
        # positive control: the scrubber leaves a marker in place when it is printed
        fx = self.build(mutate=lambda m: m.__setitem__("dataset_lineage_id", "practice-zz-L" + THREE))
        _rc, out, _e, _x = self.inproc(NEW, ["--manifest", fx["manifest"], "--alias", fx["alias"]])
        self.assertIn(THREE, self.leaks(out, fx))

    def test_every_manifest_field_and_unread_fields(self):
        fields = list(NEW.REQUIRED_FIELDS) + ["created_utc", MARK]
        for field in fields:
            for v in SWEEP_VALUES:
                with self.subTest(field=field, v=v):
                    fx = self.build(mutate=lambda m, f=field, v=v: m.__setitem__(f, v))
                    self.assert_no_leak(fx, "%s=%r" % (field, v))

    def test_every_manifest_field_child_process(self):
        for field in NEW.REQUIRED_FIELDS:
            for v in (MARK, THREE, "a" * 64 + MARK):
                with self.subTest(field=field, v=v):
                    fx = self.build(mutate=lambda m, f=field, v=v: m.__setitem__(f, v))
                    self.assert_no_leak(fx, "%s=%r" % (field, v), child=True)

    def test_endpoint_keys_and_values(self):
        for which in ("first_draw", "last_draw"):
            for key in ("date", "session", "draw", MARK, THREE):
                for v in SWEEP_VALUES:
                    with self.subTest(which=which, key=key, v=v):
                        def mut(m, which=which, key=key, v=v):
                            m[which] = dict(m[which])
                            m[which][key] = v
                        self.assert_no_leak(self.build(mutate=mut), "%s.%s" % (which, key))

    def test_record_fields_and_record_shapes(self):
        for pos in (0, -1):
            for key in ("date", "session", "draw", MARK, THREE):
                for v in SWEEP_VALUES:
                    with self.subTest(pos=pos, key=key, v=v):
                        recs = _records()
                        recs[pos] = dict(recs[pos])
                        recs[pos][key] = v
                        self.assert_no_leak(self.build(records=recs), "rec %d %s" % (pos, key))
            for v in SWEEP_VALUES:
                with self.subTest(pos=pos, whole=v):
                    recs = _records()
                    recs[pos] = v
                    self.assert_no_leak(self.build(records=recs), "rec %d whole" % pos)

    def test_version_top_level_and_broken_json(self):
        for v in SWEEP_VALUES:
            with self.subTest(v=v):
                self.assert_no_leak(self.build(raw_version=json.dumps(v).encode()), "top")
                self.assert_no_leak(self.build(raw_manifest=json.dumps(v).encode()), "mtop")
        for raw in (b'{"%s": %s, bad' % (MARK.encode(), THREE.encode()),
                    b'{"a": "%s\xff%s"}' % (MARK.encode(), THREE.encode()),
                    ('{"size_bytes": %s}' % ("7" * 5000)).encode()):
            with self.subTest(raw=raw[:20]):
                self.assert_no_leak(self.build(raw_manifest=raw), "manifest raw", child=True)
                self.assert_no_leak(self.build(raw_version=raw), "version raw", child=True)

    def test_alias_symlink_targets(self):
        for tgt in (MARK + THREE + "/{fn}", "../" + MARK.lower() + "/{fn}", "./{fn}",
                    "x" + THREE + "/../{fn}", THREE, "{abs_other}/{fn}"):
            with self.subTest(tgt=tgt):
                fx = self.build(alias="none")
                other = tempfile.mkdtemp(prefix=MARK + THREE, dir=self.root)
                t = tgt.format(fn=fx["fn"], abs_other=other)
                tp = os.path.join(fx["dir"], t)
                os.makedirs(os.path.dirname(tp), exist_ok=True)
                if not os.path.exists(tp):
                    shutil.copyfile(fx["vpath"], tp)
                os.symlink(t, fx["alias"])
                self.assert_no_leak(fx, "alias->%r" % t, child=True)
                _rc, out, _e, _x = self.inproc(NEW, ["--manifest", fx["manifest"],
                                                     "--alias", fx["alias"]])
                self.assertIn("MALFORMED:filename", out)

    def test_unreadable_files_report_type_only(self):
        if hasattr(os, "geteuid") and os.geteuid() == 0:
            self.skipTest("root reads mode-000 files")
        fx = self.build()
        os.chmod(fx["vpath"], 0)
        rc, out, err, exc = self.inproc(NEW, ["--manifest", fx["manifest"], "--alias", fx["alias"]])
        self.assertIsNone(exc)
        self.assertEqual(rc, 1)
        self.assertIn("[V2] FAIL", out)
        self.assertIn("\n           PermissionError\n", out)
        self.assertNotIn("Permission denied", out + err)
        fx = self.build(alias="copy")
        os.chmod(fx["alias"], 0)
        rc, out, err, exc = self.inproc(NEW, ["--manifest", fx["manifest"], "--alias", fx["alias"]])
        self.assertIsNone(exc)
        self.assertIn("[A1] FAIL", out)
        self.assertNotIn("Permission denied", out + err)


class TestGrammar(_Base):
    """Attack 2: the built grammar against the code's own and the schema."""

    def test_regexes_equal_utils_dataset_publication(self):
        src = _read(os.path.join(REPO, "utils", "dataset_publication.py"))
        for name, mine in (("_REAL_LINEAGE", NEW._REAL_LINEAGE_RE),
                           ("_PRACTICE_LINEAGE", NEW._PRACTICE_LINEAGE_RE),
                           ("_VERSION_NAME", NEW._VERSION_FILENAME_RE)):
            m = re.search(r'^%s = re\.compile\(r"([^"]+)"\)' % name, src, re.M)
            self.assertIsNotNone(m, name)
            self.assertEqual(mine.pattern, m.group(1), name)

    def test_limit_dataset_authority_accepts_what_verifier_marks_malformed(self):
        # ALREADY RECORDED as B191 for miner/dataset_authority.py:80.
        src = _read(os.path.join(REPO, "miner", "dataset_authority.py"))
        m = re.search(r'VERSION_FILENAME_RE = re\.compile\(\s*r"([^"]+)"', src)
        da = re.compile(m.group(1))
        for name in ("daily3-\u0662\u0660\u0662\u0666" "1221T000000000000Z-aaaaaaaaaaaa.json",
                     "daily3-%sZ-aaaaaaaaaaaa.json\n" % TS):
            self.assertTrue(da.match(name), repr(name))
            self.assertFalse(NEW._is_valid_filename(name), repr(name))

    def test_grammar_edges(self):
        ok = NEW
        self.assertTrue(ok._is_valid_date("2024-02-29"))
        for bad in ("2023-02-29", "2020-1-01", "2020-01-01\n", "\u0662020-01-01", " 2020-01-01"):
            self.assertFalse(ok._is_valid_date(bad), repr(bad))
        for bad in ("MIDDAY", "midday\n", "night", ["midday"]):
            self.assertFalse(ok._is_valid_session(bad), repr(bad))
        for bad in ("A" * 64, "a" * 63, "a" * 65, "a" * 64 + "\n"):
            self.assertFalse(ok._is_valid_sha256(bad), repr(bad))
        for bad in ("daily3-combined-L01", "daily3-combined-L0001", "practice--L001",
                    "practice-A-L001", "practice-" + "a" * 65 + "-L001", "daily3-combined-L001\n"):
            self.assertFalse(ok._is_valid_lineage_id(bad), repr(bad))
        self.assertTrue(ok._is_valid_lineage_id("practice-" + "a" * 64 + "-L001"))

    def test_limit_grammar_passing_fields_can_carry_digits_and_words(self):
        """LIMIT (rule-allowed): the practice lineage form admits a free 1-64 character
        [a-z0-9_-] stream id, and L<nnn> and the version_id timestamp are free digits."""
        for lin in ("practice-%s-L001" % MARK.lower(), "practice-%s-L001" % THREE,
                    "daily3-combined-L%s" % THREE):
            fx = self.build(mutate=lambda m, lin=lin: m.__setitem__("dataset_lineage_id", lin))
            rc, out, _e, _x = self.inproc(NEW, ["--manifest", fx["manifest"], "--alias", fx["alias"]])
            self.assertEqual(rc, 0)
            self.assertIn(lin, out)
        self.assertTrue(NEW._is_valid_version_id("daily3-99999999T999999999737Z-aaaaaaaaaaaa"))

    def test_nit_ch1p0_fixture_lineage_prints_malformed_on_pass(self):
        fx = self.build(mutate=lambda m: m.__setitem__("dataset_lineage_id",
                                                       "daily3-ch1p0-fixture-L001"))
        rc, out, _e, _x = self.inproc(NEW, ["--manifest", fx["manifest"], "--alias", fx["alias"]])
        self.assertEqual(rc, 0)
        self.assertIn("[M3] PASS   all required fields present\n"
                      "           dataset_lineage_id MALFORMED:dataset_lineage_id", out)


class TestFormatterStructure(_Base):
    def test_formatter_refuses_reason_or_detail_text(self):
        """Was test_gap_formatter_prints_any_reason_or_detail_text (GAP A2). Changed by the
        s522a fix round (owner ruling 2026-12-21): REV9 5.3 item 1 says the formatter accepts
        only keys, counts, reason codes, paths and status numbers. _format_diagnostic now
        refuses any bare text, in every slot, with a fixed-message programming error."""
        f = NEW._format_diagnostic
        desc = NEW._CHECKS["M0"]
        calls = [
            lambda: f("exc_type", MARK),
            lambda: f("top_level_type", MARK),
            lambda: f("sentinel_terminal", MARK),
            lambda: f("no_such_kind", NEW._Code("PASS")),
            lambda: f("exc_type", NEW._Code(MARK)),
            lambda: f("check_line_detail", NEW._Code("M0"), NEW._Code("PASS"),
                      NEW._Code(desc), THREE),
            lambda: f("check_line_detail", NEW._Code("M0"), NEW._Code("PASS"),
                      NEW._Code(desc), NEW._Sub("exc_type", (THREE,))),
        ]
        for i, call in enumerate(calls):
            with self.subTest(call=i):
                out, err = io.StringIO(), io.StringIO()
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                    with self.assertRaises(NEW._FormatterMisuse) as ctx:
                        call()
                self.assertEqual(str(ctx.exception), NEW._FormatterMisuse.MESSAGE)
                self.assertEqual(out.getvalue() + err.getvalue(), "")

    def test_limit_exception_type_name_is_printed_verbatim(self):
        """LIMIT (rule-ordered): the type name is printed. File input cannot choose it."""
        fx = self.build()
        T = type(MARK + THREE, (ValueError,), {})

        class FakeJson(object):
            @staticmethod
            def load(fh):
                raise T("message never printed")
        real = NEW.json
        NEW.json = FakeJson
        try:
            rc, out, _e, _x = self.inproc(NEW, ["--manifest", fx["manifest"], "--alias", fx["alias"]])
        finally:
            NEW.json = real
        self.assertEqual(rc, 1)
        self.assertIn(MARK + THREE, out)
        self.assertNotIn("message never printed", out)

    def test_nit_non_utf8_cli_path_crashes_banner(self):
        """NIT, pre-existing on BASE: a non-UTF-8 CLI path (byte 0xff) and the non-quiet
        banner. What happens depends on the child's stdout error handler, so the test sets
        it in each case (s537a, Beta X-U5A-VERIFIER-OUTPUT R1 finding 2). Under a UTF-8
        locale CPython uses strict; under the C or POSIX locale it uses surrogateescape.
        - strict, full: UnicodeEncodeError traceback, exit 1 (not 2).
        - surrogateescape, full: the path bytes are printed, M0 UNAVAILABLE, exit 2.
        - either, --quiet: exit 2, empty stderr (no path is printed).
        The text is the CLI path, not file content."""
        p = os.fsencode(self.root) + b"/nope_\xff.json"
        argv = [sys.executable, VERIFIER, b"--manifest", p, b"--alias", b"/nonexistent"]
        for enc in ("utf-8:strict", "utf-8:surrogateescape"):
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING=enc)
            env.pop("PYTHONUTF8", None)
            with self.subTest(enc=enc, quiet=False):
                r = subprocess.run(argv, capture_output=True, timeout=60, env=env)
                if enc == "utf-8:strict":
                    self.assertEqual(r.returncode, 1)
                    self.assertIn(b"UnicodeEncodeError", r.stderr)
                else:
                    self.assertEqual(r.returncode, 2)
                    self.assertEqual(r.stderr, b"")
                    self.assertIn(b"[M0] FAIL", r.stdout)
                    self.assertIn(b"TERMINAL STATE: UNAVAILABLE", r.stdout)
            with self.subTest(enc=enc, quiet=True):
                r = subprocess.run(argv + [b"--quiet"], capture_output=True, timeout=60, env=env)
                self.assertEqual(r.returncode, 2)
                self.assertEqual(r.stderr, b"")
                self.assertIn(b"- [M0] pointer manifest exists", r.stdout)
                self.assertNotIn(b"\xff", r.stdout)

    def test_limit_relative_alias_target_is_a_text_check(self):
        """LIMIT (s537a, Beta R1 Q5): the alias-folder rule compares folder strings. With
        `--alias cases/link` and link text `cases/<valid name>`, the target's folder text
        equals the alias's folder text, so A0 prints the target and the run passes, though
        the link resolves to cases/cases/<name>. The printed folder is already in the
        argument and the name passed the grammar; no other text is printed."""
        fx = self.build(alias="none")
        base = tempfile.mkdtemp(prefix="rel_", dir=self.root)
        cases = os.path.join(base, "cases")
        os.makedirs(os.path.join(cases, "cases"))
        for name in (fx["fn"], "daily3_current.json"):
            shutil.copyfile(os.path.join(fx["dir"], name), os.path.join(cases, name))
        shutil.copyfile(fx["vpath"], os.path.join(cases, "cases", fx["fn"]))
        target = "cases/" + fx["fn"]
        os.symlink(target, os.path.join(cases, "link"))
        argv = ["--manifest", "cases/daily3_current.json", "--alias", "cases/link"]
        for quiet in (False, True):
            r = subprocess.run([sys.executable, VERIFIER] + argv + (["--quiet"] if quiet else []),
                               capture_output=True, text=True, cwd=base, timeout=60,
                               env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
            self.assertEqual((r.returncode, r.stderr), (0, ""), "quiet=%s" % quiet)
            self.assertIn("TERMINAL STATE: PASS", r.stdout)
            if not quiet:
                self.assertIn("[A0] PASS", r.stdout)
                self.assertIn("\n  [A0] PASS   compatibility alias exists\n"
                              "           cases/link -> " + target + "\n", r.stdout)
            self.assertNotIn("MALFORMED", r.stdout)
            self.assertNotIn(os.path.join(cases, "cases"), r.stdout)


def _load_base(root):
    try:
        src = subprocess.run(["git", "-C", REPO, "show", "%s:%s" % (BASE_SHA, VERIFIER_REL)],
                             capture_output=True, timeout=60, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    p = os.path.join(root, "base_verifier.py")
    with open(p, "wb") as f:
        f.write(src)
    return _load(p, "_s520a_vbase")


class TestDifferential(_Base):
    """Attack 3: BASE vs NEW verify() state and (check id, ok) list."""

    def verdict(self, mod, fx):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            try:
                state, rep = mod.verify(fx["manifest"], fx["alias"], quiet=True)
            except Exception as e:  # noqa: BLE001
                return ("CRASH:" + type(e).__name__, None)
        return (state, [(r[0], r[2]) for r in rep.rows])

    # field -> list of (value spec, BASE state, NEW state); None state = same as BASE
    CHANGED = {
        ("manifest_schema_version", "1.0"): ("PASS", "FAIL", [("M4", True)], [("M4", False)]),
        ("manifest_schema_version", "true"): ("PASS", "FAIL", [("M4", True)], [("M4", False)]),
        ("predecessor_sha256", "hex+nl"): ("PASS", "FAIL", [("M6", True)], [("M6", False)]),
        ("size_bytes", "float"): ("PASS", "FAIL", [("V1", True)], [("V1", False)]),
        ("record_count", "float"): ("PASS", "FAIL", [("V5", True)], [("V5", False)]),
        ("record_count", "true"): ("PASS", "FAIL", [("V5", True)], [("V5", False)]),
        ("sha256", "hex+nl"): ("FAIL", "FAIL", [("M5", True)], [("M5", False)]),
        ("version_id", "nl"): ("FAIL", "FAIL", [("F2", True), ("F3", True)], [("F2", False)]),
    }

    def value(self, field, spec, fx, rec1):
        m = fx["m"]
        return {"1.0": lambda: 1.0, "true": lambda: True,
                "hex+nl": lambda: (m[field] or "a" * 64) + "\n",
                "float": lambda: float(m[field]), "nl": lambda: m[field] + "\n"}[spec]()

    def test_gap_pass_fail_changes(self):
        base = _load_base(self.root)
        if base is None:
            self.skipTest("git show %s unavailable" % BASE_SHA[:7])
        for (field, spec), (bstate, nstate, bonly, nonly) in self.CHANGED.items():
            with self.subTest(field=field, spec=spec):
                recs = [{"date": "2020-01-01", "session": "midday", "draw": [1]}] \
                    if (field, spec) == ("record_count", "true") else None
                probe = self.build(records=recs)
                val = self.value(field, spec, probe, recs)
                fx = self.build(records=recs, mutate=lambda m, f=field, v=val: m.__setitem__(f, v))
                b, n = self.verdict(base, fx), self.verdict(NEW, fx)
                self.assertEqual((b[0], n[0]), (bstate, nstate))
                self.assertEqual([x for x in b[1] if x not in n[1]], bonly)
                self.assertEqual([x for x in n[1] if x not in b[1]], nonly)

    def test_gap_coherent_version_name_with_newline_or_unicode_digits(self):
        base = _load_base(self.root)
        if base is None:
            self.skipTest("git show %s unavailable" % BASE_SHA[:7])
        for kind in ("nl", "udigit"):
            fx = self.build(alias="copy")
            vid2 = fx["vid"] + "\n" if kind == "nl" else fx["vid"].replace("2026", "\u0662\u0660\u0662\u0666", 1)
            os.rename(fx["vpath"], os.path.join(fx["dir"], vid2 + ".json"))
            m = dict(fx["m"], version_id=vid2, filename=vid2 + ".json")
            with open(fx["manifest"], "w") as f:
                json.dump(m, f)
            b, n = self.verdict(base, fx), self.verdict(NEW, fx)
            self.assertEqual((b[0], n[0]), ("PASS", "FAIL"), kind)

    def test_gap_empty_version_file_boolean_record_count(self):
        """GAP, stricter than BASE (s537a, Beta R1 Q2): version bytes `[]`, both endpoints
        present. record_count false: BASE PASS (0 == False, endpoints skipped on an empty
        list), NEW FAIL on V5 only. record_count 0: PASS on both. Kept by the owner
        (2026-12-22, 10:55 AM block, item 1) as the third stricter check."""
        base = _load_base(self.root)
        for val, nstate in ((False, "FAIL"), (0, "PASS")):
            with self.subTest(record_count=val):
                fx = self.build(records=[], mutate=lambda m, v=val: m.__setitem__("record_count", v))
                self.assertEqual(fx["m"]["record_count"], val)
                self.assertIs(type(fx["m"]["record_count"]), type(val))
                n = self.verdict(NEW, fx)
                self.assertEqual(n[0], nstate)
                self.assertEqual([c for c, ok in n[1] if not ok], ["V5"] if val is False else [])
                for quiet in (False, True):
                    rc, _o, err = self.child(["--manifest", fx["manifest"], "--alias", fx["alias"]]
                                             + (["--quiet"] if quiet else []), self.root)
                    self.assertEqual((rc, err), (1 if val is False else 0, ""))
                if base is not None:
                    b = self.verdict(base, fx)
                    self.assertEqual(b[0], "PASS")
                    self.assertEqual([x for x in n[1] if x not in b[1]],
                                     [("V5", False)] if val is False else [])

    def test_crash_to_fail_and_unchanged_cases(self):
        base = _load_base(self.root)
        if base is None:
            self.skipTest("git show %s unavailable" % BASE_SHA[:7])
        # BASE raised TypeError on a non-string version_id or filename; NEW returns FAIL
        for field in ("version_id", "filename"):
            for v in (737, None):
                fx = self.build(mutate=lambda m, f=field, v=v: m.__setitem__(f, v))
                self.assertEqual(self.verdict(base, fx)[0], "CRASH:TypeError")
                self.assertEqual(self.verdict(NEW, fx)[0], "FAIL")
        # a sample of inputs where both agree exactly
        same = [("dataset_lineage_id", "ZZ"), ("notes", None), ("first_draw", "x"),
                ("sha256", "A" * 64), ("predecessor_sha256", "A" * 64), ("size_bytes", -1),
                ("record_count", "3"), ("manifest_schema_version", 2), ("filename", "sub/x.json")]
        for field, v in same:
            fx = self.build(mutate=lambda m, f=field, v=v: m.__setitem__(f, v))
            self.assertEqual(self.verdict(base, fx), self.verdict(NEW, fx), field)
        fx = self.build()
        self.assertEqual(self.verdict(base, fx), self.verdict(NEW, fx))
        self.assertEqual(self.verdict(NEW, fx)[0], "PASS")


if __name__ == "__main__":
    unittest.main()
