"""s263a: attack on the Console O2 package of s258a. Each test fails on the package and names one break.

Synthetic records in temporary folders only; nothing is sent to any machine.
Run: python3 -m pytest tests/test_s263a_console_o2_attack.py -q
"""
import hashlib
import os
import subprocess
import sys
import unittest

TESTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TESTS)
import test_console_o2_ingest as ti  # noqa: E402
import test_console_o2_serve as ts  # noqa: E402
import test_console_o2_trust as tt  # noqa: E402
import test_console_o2_view as tv  # noqa: E402

SCRIPT = ti.CopyScript.SCRIPT


@unittest.skipUnless(tv.NODE, "node not available in this environment")
class SentencesFromUncheckedText(tt.TrustBase):
    """The real server calls each record trusted. The page then makes a claim no check stands behind."""

    def shown(self, r, section):
        self.write({(r["experiment_id"], r["family"]): r})
        idx, routes = self.server_replies()
        self.assertEqual(idx["excluded"], [])
        res = self.page(routes)
        self.assert_green(res)
        node = tv._by_id(res["fullHtml"], section)
        return tv._visible_text(node), node.all_text()

    def test_a_caution_about_trees_is_not_said_of_a_neural_net(self):
        r = tt.rec_for("SYN_1")                          # neural net; measurement 0 is val_loss
        self.assertEqual(r["measurements"][0]["name"], "val_loss")
        r["measurements"][0]["caution"] = "importance is not a causal performance guarantee"
        visible, _ = self.shown(r, "o2-measurements")
        self.assertNotIn("the trees used these inputs", visible)

    def test_command_line_is_not_claimed_when_the_record_does_not_say_it(self):
        for override in ({}, {"source": "manifest default, not the command line"}):
            with self.subTest(override):
                r = tt.rec_for("SYN_1")
                r["configuration"]["configured"]["overrides"] = {"dropout": override}
                visible, _ = self.shown(r, "o2-config-stages")
                self.assertNotIn("given on the command line", visible)

    def test_a_seed_list_cannot_reach_a_verified_page_as_setting_names(self):
        """Contract rule 5. The server tests each name alone; the page now prints them as one list."""
        r = tt.rec_for("SYN_1")
        r["configuration"]["effective"]["absent_from_artifact"] = {"keys": ["998877", "112233", "445566"], "reason": "r"}
        try:
            _, full = self.shown(r, "o2-config-stages")
        except AssertionError:
            return                                       # refused by the server or not verified: as it should be
        self.assertNotIn("998877, 112233, 445566", full)


class CopyScriptAttack(ti.CopyScript):
    """Only the attacks run here; the inherited tests belong to the other file."""

    def test_live_data_survives_two_copies(self):
        self.assertEqual(self.run_copy().returncode, 0)
        live = os.path.join(self.dest, "live", "proxmox")
        os.makedirs(live)
        with open(os.path.join(live, "day.jsonl"), "w") as fh:
            fh.write("data\n")
        self.run_copy()
        self.run_copy()                                  # a refusal is fine, a deletion is not
        kept = [d for d, _, fs in os.walk(os.path.dirname(self.dest)) if "day.jsonl" in fs]
        self.assertTrue(kept, "the receiver's data was deleted by the second copy")

    def test_a_good_source_is_copied_when_the_script_is_started_through_a_link(self):
        link = os.path.join(self.tmp, "copy_to_ser8.sh")
        os.symlink(SCRIPT, link)
        p = subprocess.run(["bash", link, "--src", self.src, "--local-dest", self.dest],
                           capture_output=True, text=True, timeout=120)
        self.assertEqual(p.returncode, 0, p.stderr)

    def test_a_dry_run_does_not_pass_a_source_the_copy_then_refuses(self):
        rel = "records/SYN_1/notes.txt"
        with open(os.path.join(self.src, rel), "w") as fh:
            fh.write("x")
        with open(os.path.join(self.src, "SHA256SUMS"), "a") as fh:
            fh.write("%s  %s\n" % (hashlib.sha256(b"x").hexdigest(), rel))
        dry, real = self.run_copy("--dry-run").returncode, self.run_copy().returncode
        self.assertEqual(dry, real, "the dry run said yes, the copy said no")


for _name in [n for n in dir(ti.CopyScript) if n.startswith("test_")]:
    setattr(CopyScriptAttack, _name, None)


if __name__ == "__main__":
    unittest.main()
