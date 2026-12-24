"""s587a: attack tests on fix round 5 (g917a) of utils/scraper_fetch_transport.py.

Run from the repository root with the round-5 files in place:
    python docs/drafts/fetch_transport_attack6_20261222/tests_s587a.py
FETCH_TRANSPORT_ROOT may name another tree. No network: the real http.client runs on an
in-memory socket and the main suite's tripwire stays installed. The string compared is always
captured where the real urllib.robotparser hands it to its rule matching.
A test named test_pin_* records what holds today for a finding in ATTACK_s587a.md.
"""
from __future__ import annotations

import ast
import contextlib
import importlib.util
import inspect
import io
import itertools
import os
from pathlib import Path
import re
import sys
import types
import unittest
from unittest import mock
import urllib.parse
import urllib.robotparser

ROOT = Path(os.environ.get("FETCH_TRANSPORT_ROOT") or Path(__file__).resolve().parents[3])
os.environ["FETCH_TRANSPORT_ROOT"] = str(ROOT)


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


A = _load("_s587a_s579a", "docs/drafts/fetch_transport_attack5_20261222/tests_s579a.py")
RUNNER = _load("_s587a_runner", "tests/test_scraper_fetch_transport_mutants.py")
M, T = A.M, A.T
SRC = (ROOT / "utils/scraper_fetch_transport.py").read_text(encoding="utf-8")
quote = urllib.parse.quote
RAW = [chr(c) for c in range(0x21, 0x7F)]
ESC = sorted({f % b for b in range(256) for f in ("%%%02X", "%%%02x")})
CHECK = "    if step1_path != path:"
PROP = "test_r5_r52_property_5000_random_paths_against_real_reader_and_wire"


def compile_module(name, src):
    mod = types.ModuleType(name)
    sys.modules[name] = mod
    exec(compile(src, name, "exec"), mod.__dict__)
    return mod


class Reader:
    """The real parser; compared(p) returns what its own can_fetch passes to RuleLine.applies_to."""

    def __enter__(self):
        self.seen = []
        orig = urllib.robotparser.RuleLine.applies_to

        def spy(rule, filename):
            self.seen.append(filename)
            return orig(rule, filename)
        self.patch = mock.patch.object(urllib.robotparser.RuleLine, "applies_to", spy)
        self.patch.start()
        self.parser = urllib.robotparser.RobotFileParser()
        self.parser.parse(["User-agent: *", "Allow: /"])
        return self

    def __exit__(self, *_a):
        self.patch.stop()

    def compared(self, path):
        self.seen.clear()
        self.parser.can_fetch("PlainFetcher/1.0", path)
        (one,) = self.seen
        return one


class TestTheRule(unittest.TestCase):
    def test_step_one_makes_the_readers_own_calls_in_the_same_order(self):
        def calls(src):
            tree = ast.parse(inspect.cleandoc("\n" + src) if src.startswith(" ") else src)
            found = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and
                     ast.unparse(n.func).startswith("urllib.parse.")]
            return [ast.unparse(n.func) for n in sorted(found, key=lambda n: (n.end_lineno, n.end_col_offset))]
        ours = calls(inspect.getsource(T._robotparser_step1))
        reader = calls(inspect.getsource(urllib.robotparser.RobotFileParser.can_fetch))
        self.assertEqual(ours, ["urllib.parse.unquote", "urllib.parse.urlparse", "urllib.parse.urlunparse"])
        self.assertEqual(reader, ours + ["urllib.parse.quote"])

    def test_no_character_list_is_left(self):
        for name in ("_FORBIDDEN_ESCAPED_BYTES", "_has_forbidden_percent_escape", "_PERCENT_ESCAPE_RE"):
            self.assertNotIn(name, SRC)
        self.assertEqual(SRC.count("def _robotparser_step1("), 1)
        self.assertEqual(SRC.count("_robotparser_step1(path)"), 1)

    def check(self, paths, seen):
        accepted = 0
        with Reader() as reader:
            for p in paths:
                if T._is_valid_path(p):
                    accepted += 1
                    c = reader.compared(p)
                    if c != quote(p):
                        self.fail(f"compared {c[:80]!r} for {p[:80]!r}")
                    if seen.setdefault(c, p) != p:
                        self.fail(f"collision {seen[c][:80]!r} {p[:80]!r}")
        return accepted

    def test_every_single_escape_is_refused(self):
        forms = ("/%s", "/a%s", "/a%sb", "/a/%s/b", "/a?%s", "/a?k=%sv", "/a;%s", "/a;p=%s", "/a%%zz%s")
        self.assertEqual([f % e for f in forms for e in ESC if T._is_valid_path(f % e)], [])

    def test_every_pair_of_escapes_is_refused(self):
        for f in ("/a%s%sb", "/a?k=%s%sv"):
            self.assertEqual([x + y for x in ESC for y in ESC if T._is_valid_path(f % (x, y))], [])

    def test_raw_characters_and_marks_compare_as_quoted_and_never_collide(self):
        seen = {}
        forms = ("/@@", "/a@@b", "/a/@@/b", "/a?@@", "/a;@@", "/a=@@", "/a?k=@@v", "/a;p=@@/c")
        n = self.check([f.replace("@@", c) for c in RAW for f in forms], seen)
        n += self.check(["/" + "".join(t) + z for t in itertools.product(RAW, repeat=2)
                         for z in ("", "x", "/x", "?x")], seen)
        n += self.check(["/" + "".join(t) for k in range(5)
                         for t in itertools.product("/?;:=%25Fa.@[", repeat=k)], seen)
        n += self.check(["/" + "a" * 1000000, "/" + "%zz" * 100000, "/" + ";b" * 50000], seen)
        self.assertGreater(n, 50000)

    def test_wire_and_compare_direct_and_through_a_listed_redirect(self):
        paths = [f.replace("@@", c) for c in RAW for f in ("/a@@b", "/a?@@", "/a;@@")]
        paths += ["/a??", "/a;b/c;d", "/a;/c", "/a//b", "/a/../b", "/a%", "/a%zz", "/http://x/", "/" + "a" * 60000]
        ok = [p for p in dict.fromkeys(paths) if T._is_valid_path(p)]
        self.assertGreater(len(ok), 250)
        for p in ok:
            out, wire, cmp_ = A.drive([p], b"User-agent: *\nAllow: /\n")
            self.assertEqual((out, wire, cmp_), ("FETCHED", [p], [quote(p)]))
            hop = {"/start": b"HTTP/1.1 302 F\r\nLocation: " + p.encode() + b"\r\nContent-Length: 0\r\n\r\n"}
            out, wire, cmp_ = A.drive(["/start", p], b"User-agent: *\nAllow: /\n", hop)
            self.assertEqual((out, wire, cmp_), ("FETCHED", ["/start", p], ["/start", quote(p)]))

    def test_redirect_to_an_escaped_twin_of_a_listed_page_is_not_listed(self):
        for loc, listed in (("/a%2Fb", "/a/b"), ("/pri%09vate", "/private"), ("/a?", "/a"), ("/a;", "/a")):
            hop = {"/start": b"HTTP/1.1 302 F\r\nLocation: " + loc.encode() + b"\r\nContent-Length: 0\r\n\r\n"}
            out, wire, _ = A.drive(["/start", listed], b"User-agent: *\nAllow: /\n", hop)
            self.assertEqual((out, wire), (T.REDIRECT_NOT_LISTED, ["/start"]))

    def test_pin_the_three_newly_refused_shapes(self):
        for p in ("/a%20b", "/a?", "/a;", "/a;?x=1"):
            self.assertFalse(T._is_valid_path(p), p)
        for p in ("/a??", "/a;b", "/a;/c", "/a%zz", "/a%", "/d?date=12/22/2026&x=1"):
            self.assertTrue(T._is_valid_path(p), p)


class TestRuleSide(unittest.TestCase):
    """B1: the reader decodes and re-parses each robots line too. The new rule covers the listed side only."""

    def test_pin_a_robots_line_in_escaped_form_applies_to_the_plain_listed_page(self):
        for listed, allow, dis in (("/a/b", "/a%2Fb", "/a"), ("/private", "/pri%09vate", "/pri"),
                                   ("/p", "/?", "/"), ("/a;b", "/a;", "/a")):
            with self.subTest(allow=allow):
                out, wire, cmp_ = A.drive([listed], A.robots_for(allow, dis))
                self.assertEqual((out, wire, cmp_[-1]), ("FETCHED", [listed], quote(listed)))
                self.assertEqual(A.drive([listed], A.robots_for(None, dis))[0], T.ROBOTS_DISALLOWED)

    def test_no_disallow_line_that_is_a_literal_prefix_is_ever_lost(self):
        for t in itertools.product("/?;:=%2a.", repeat=4):
            p = "/" + "".join(t)
            if not T._is_valid_path(p):
                continue
            for n in range(1, len(p) + 1):
                parser = urllib.robotparser.RobotFileParser()
                parser.parse(["User-agent: *", "Disallow: " + p[:n]])
                self.assertFalse(parser.can_fetch("PlainFetcher/1.0", p), (p, p[:n]))


class TestPropertyTest(unittest.TestCase):
    def run_property(self, src, floors=True):
        case = M.TestRound5Step1PathRuleAndProperty(PROP)
        if not floors:
            case.assertGreaterEqual = lambda *a, **k: None
        res = unittest.TestResult()
        with mock.patch.object(M, "T", compile_module("_s587a_mut", src)), \
                contextlib.redirect_stdout(io.StringIO()):
            case.run(res)
        self.assertEqual(res.errors, [])
        return res.failures[0][1].strip().splitlines()[-1] if res.failures else None

    def test_goes_red_alone_for_each_wrong_rule(self):
        self.assertEqual(SRC.count(CHECK), 1)
        old = '    if __import__("re").search(r"(?i)%(2f|3f|23|26|3d|3b|25|5c)", path):'
        first = "    parsed_url = urllib.parse.urlparse(urllib.parse.unquote(path))"
        self.assertEqual(SRC.count(first), 1)
        self.assertIsNone(self.run_property(SRC))
        for src in (SRC.replace(CHECK, old),
                    SRC.replace(first, "    return urllib.parse.unquote(path)\n" + first),
                    SRC.replace(CHECK, "    if not path.startswith(step1_path):")):
            self.assertIn("reader mismatch", self.run_property(src))

    def test_pin_check_removed_is_caught_by_the_count_floor_first(self):
        """B3: red for the wrong reason, though the reader comparison would also go red."""
        src = SRC.replace(CHECK, "    if False:")
        self.assertIn("not greater than or equal to 500", self.run_property(src))
        self.assertIn("reader mismatch", self.run_property(src, floors=False))

    def test_pin_shapes_the_generator_never_draws(self):
        """B2: these shapes are covered by this file, not by the shipped property test."""
        drawn = []

        def settings(allowed_pages, **_k):
            drawn.extend(p.path for p in allowed_pages)
            raise T.FetchConfigError(T.INVALID_PATH)
        case = M.TestRound5Step1PathRuleAndProperty(PROP)
        with mock.patch.object(M, "_settings", settings), contextlib.redirect_stdout(io.StringIO()):
            case.run(unittest.TestResult())
        self.assertEqual(len(drawn), 6000)
        e = "%[0-9a-fA-F]{2}"
        self.assertEqual([p for p in drawn if "//" in p[1:] or "??" in p or re.search(e + e, p) or len(p) > 100], [])
        self.assertEqual([c for c in "!\"$'()*,<>@[]^`{|}" if any(c in p for p in drawn)], [])


class TestRunner(unittest.TestCase):
    def test_an_unrelated_error_in_x24_is_an_error_not_a_failure(self):
        case = M.TestRound2FixesAndRules("test_r2_c08_docstring_and_attack_mutant_killers")
        res = unittest.TestResult()
        with mock.patch.object(urllib.robotparser.RobotFileParser, "parse", side_effect=OSError("unrelated")):
            case.run(res)
        self.assertEqual((len(res.errors), len(res.failures)), (1, 0))
        self.assertIn("OSError", res.errors[0][1])

    def test_pinned_main_count_is_what_the_file_holds(self):
        n = unittest.defaultTestLoader.loadTestsFromModule(M).countTestCases()
        self.assertEqual((n, RUNNER._EXPECTED_EXECUTED["main"]), (65, 65))

    def test_pin_row_55_cannot_be_killed(self):
        """B4: with the new rule in place the removed block changes no answer."""
        name, _kind, old, new = RUNNER.MUTANTS[54]
        self.assertIn("malformed listed path '//' accepted", name)
        self.assertEqual(SRC.count(old), 1)
        mutant = compile_module("_s587a_m55", SRC.replace(old, new))
        paths = ["/" + "".join(t) for t in itertools.product("/?;:%2Fa@[]", repeat=5)]
        paths += ["/" + "".join(t) for t in itertools.product(RAW, repeat=2)]
        paths += ["//[x/", "//a/b", "//", "///", "///a/b", "/%2f[x/", "/%2Ffoo", "//x@y:80/", "//[::1]/"]
        self.assertEqual([p for p in paths if T._is_valid_path(p) != mutant._is_valid_path(p)], [])


if __name__ == "__main__":
    unittest.main()
