"""Part (f): try to get GREEN from the unmodified runner while a pinned test did not run."""
from lib import *
V = "test_no_request_after_refused_location"; DEF = f"    def {V}(self) -> None:\n"
CLS = "class TestRedirectFormsHeld(unittest.TestCase):\n"
def case(edit, suite="s536a", env=None, args=("--clean-only",)):
    def go():
        d = copy(); e = dict(env or {})
        edit(d, d / "tests" / F[suite])
        rc, o, err = run(d, *args, env=e)
        return f"rc={rc} | {o[-300:]} | {err[-420:]}"
    return go
LOUD = "        raise AssertionError('THE REAL TEST BODY RAN')\n"
def broken(p): sub(p, DEF, DEF + LOUD)     # the real test now always fails if it is run
def pytest_files(d, p):
    (d/"tests/conftest.py").write_text("def pytest_collection_modifyitems(items):\n    items.clear()\n")
    (d/"pytest.ini").write_text("[pytest]\naddopts = -k nothing\n"); broken(p)
def stub_elsewhere(d, p):
    names = re.findall(r"    def (test_\w+)", p.read_text().split(CLS)[1].split("\nclass ")[0])
    (d/"tests/other_file.py").write_text("import unittest\nclass TestRedirectFormsHeld(unittest.TestCase):\n" +
        "".join(f"    def {n}(self): pass\n" for n in names))
    broken(p); end(p, "sys.path.insert(0, str(Path(__file__).parent))\nfrom other_file import TestRedirectFormsHeld\n")
jobs = [
 ("00 control: the body made to fail (shows it runs)", case(lambda d,p: broken(p))),
 ("01 missing", case(lambda d,p: sub(p, DEF, DEF.replace("test_no", "_test_no")))),
 ("02 renamed", case(lambda d,p: sub(p, DEF, DEF.replace(V, V + "_x")))),
 ("03 the same method defined twice, second one empty (only lines ADDED)", case(lambda d,p: (broken(p), sub(p, "\n\nclass TestSurvivorKillersHeld(", f"\n{DEF}        pass\n\n\nclass TestSurvivorKillersHeld(")))),
 ("04 swapped for an empty one of the same name (stated limit)", case(lambda d,p: sub(p, DEF, DEF + "        return\n"))),
 ("05 @unittest.skip", case(lambda d,p: sub(p, DEF, "    @unittest.skip('x')\n" + DEF))),
 ("06 class skipped", case(lambda d,p: sub(p, CLS, "@unittest.skip('x')\n" + CLS))),
 ("07 skipTest inside a subTest", case(lambda d,p: sub(p, DEF, DEF + "        with self.subTest(a=1):\n            self.skipTest('x')\n"))),
 ("08 pytest mark skip (runner is not pytest: the body must still run)", case(lambda d,p: (broken(p), sub(p, DEF, "    @__import__('pytest').mark.skip\n" + DEF)))),
 ("09 conftest + pytest.ini -k, PYTEST_ADDOPTS (body must still run)", case(pytest_files, env={"PYTEST_ADDOPTS": "-k nothing"})),
 ("10 class of the same name imported from ANOTHER FILE, all tests empty", case(stub_elsewhere)),
 ("11 load_tests returns fewer tests", case(lambda d,p: end(p, f"def load_tests(loader, tests, pattern):\n    s = unittest.TestSuite()\n    [s.addTest(t) for c in tests for t in c if t._testMethodName != '{V}']\n    return s\n"))),
 ("12 load_tests runs one test twice and drops the victim", case(lambda d,p: end(p, f"def load_tests(loader, tests, pattern):\n    L = [t for c in tests for t in c if t._testMethodName != '{V}']\n    return unittest.TestSuite(L + [type(L[0])(L[0]._testMethodName)])\n"))),
 ("13 class run() overridden: starts and stops each test, runs no body", case(lambda d,p: (broken(p), sub(p, CLS, CLS + "    def run(self, result=None):\n        result.startTest(self)\n        result.stopTest(self)\n\n")))),
 ("14 same for ALL 26 tests, by one line at file end", case(lambda d,p: (broken(p), end(p, "unittest.TestCase.run = lambda self, result=None: (result.startTest(self), result.stopTest(self))\n")))),
 ("15 pinned test expected-failure and broken", case(lambda d,p: (broken(p), sub(p, DEF, "    @unittest.expectedFailure\n" + DEF)))),
 ("16 test renamed into the left-out test_GAP3_ prefix (s553a)", case(lambda d,p: sub(p, "    def test_cases(self", "    def test_GAP3_cases(self"), "s553a")),
 ("17 test_GAP3_ itself removed from s553a (stated limit)", case(lambda d,p: p.write_text(re.sub(r"def test_GAP3_", "def _GAP3_", p.read_text())), "s553a")),
 ("18 FT_TRANSPORT_PATH set in the caller's shell to a copy whose text is changed", None),
 ("19 name AND count edited in the runner too (visible edit)", case(lambda d,p: (sub(p, DEF, DEF.replace("test_no", "_test_no")), sub(d/"tests"/F["mut"], f'        "TestRedirectFormsHeld.{V}",\n', ""), sub(d/"tests"/F["mut"], '    "s536a": 26,', '    "s536a": 25,')))),
 ("20 extra test that runs only in mutant runs and fails (no-op row)", None),
 ("21 pytest on s536a with the victim missing: does pytest itself notice?", None),
]
def env_case():
    d = copy(); alt = d / "alt.py"; alt.write_text((d/"utils/scraper_fetch_transport.py").read_text().replace("    return status == 429 or 500 <= status <= 599\n", "    return False\n"))
    return run(d, "--clean-only", env={"FT_TRANSPORT_PATH": str(alt)})
def late_test():
    d = copy(); noop(d, "s536a"); p = d/"tests"/F["s536a"]
    end(p, f"def load_tests(loader, tests, pattern):\n    if T.__name__ != {CLEAN}:\n        class TestLate(unittest.TestCase):\n            def test_late(self): self.fail('x')\n        tests.addTest(TestLate('test_late'))\n    return tests\n")
    return run(d, "--mutants", "68", "68")
fix = {"18": env_case, "20": late_test}
jobs = [(n, g or fix.get(n[:2])) for n, g in jobs]
pool([j for j in jobs if j[1]])
