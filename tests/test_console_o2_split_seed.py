"""Beta X-CONSOLE-O2-TRUST R5 Q2: a split seed is an integer in [0, 2**32), never text.

Text in either split-seed field could carry a seed list into the console; it must make the record
untrusted, and the text must not appear in the problem wording."""
import copy, json, os, sys, unittest

HERE = os.path.dirname(os.path.abspath(__file__))
OC = os.path.join(HERE, "..", "observation_console")
sys.path.insert(0, OC)
import o2_validate as v  # noqa: E402

SAMPLE = os.path.join(OC, "o2_samples", "SYNTHETIC_nn_89_191_147_89_1.json")
BAD = ["1,2,3,4", "abc", " 7 ", -1, 2 ** 32, True, 3.0, [1, 2]]


def load():
    with open(SAMPLE, encoding="utf-8") as f:
        return json.load(f)


class SplitSeedDomain(unittest.TestCase):
    def test_sample_is_clean(self):
        self.assertEqual(v.record_problems(load()), [])

    def test_good_seeds_pass(self):
        for good in (0, 1, 42, 2 ** 32 - 1):
            self.assertEqual(v._c_seed(good, "s"), [], good)

    def test_bad_seeds_fail_rule(self):
        for bad in BAD:
            self.assertTrue(v._c_seed(bad, "s"), bad)

    def test_bad_source_identity_seed_makes_record_untrusted_without_echo(self):
        for bad in BAD:
            rec = load()
            rec["source_identity"]["split_seed"]["value"] = copy.deepcopy(bad)
            probs = v.record_problems(rec)
            self.assertTrue(probs, bad)
            if isinstance(bad, str):
                self.assertFalse(any(bad.strip() and bad.strip() in p for p in probs), probs)

    def test_bad_split_object_seed_makes_record_untrusted_without_echo(self):
        rec = load()
        rec["data_identity"]["split"] = {"status": "recorded", "source": "SYNTHETIC",
                                         "value": {"seed": "1,2,3,4"}}
        probs = v.record_problems(rec)
        self.assertTrue(probs)
        self.assertFalse(any("1,2,3,4" in p for p in probs), probs)


if __name__ == "__main__":
    unittest.main()
