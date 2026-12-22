#!/usr/bin/env python3
"""Tests for U5a: fixed, grammar-gated output in scripts/verify_dataset_publication.py."""

import contextlib
from datetime import date, timedelta
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from scripts import verify_dataset_publication as vdp  # noqa: E402

_SCRATCH_ROOT = os.path.join(_REPO_ROOT, "u5a_scratch")
_VERIFIER_SCRIPT = os.path.join(_REPO_ROOT, "scripts", "verify_dataset_publication.py")
_MARKER = "ZZMARKZZ"


def _pick_disjoint_three_digit(avoid_texts):
    joined = "\n".join(str(x) for x in avoid_texts)
    for num in range(100, 1000):
        cand = str(num)
        if cand not in joined:
            return cand
    raise AssertionError("could not find disjoint 3-digit token")


def _pick_disjoint_int(avoid_texts, start=71000):
    joined = "\n".join(str(x) for x in avoid_texts)
    for num in range(start, start + 5000):
        if str(num) not in joined:
            return num
    raise AssertionError("could not find disjoint integer")


class TestU5aVerifierFixedOutput(unittest.TestCase):
    def setUp(self):
        os.makedirs(_SCRATCH_ROOT, exist_ok=True)
        self.work_dir = tempfile.mkdtemp(prefix="u5a_", dir=_SCRATCH_ROOT)
        self._chmod_restore = []

    def tearDown(self):
        for path, mode in reversed(self._chmod_restore):
            if os.path.exists(path):
                os.chmod(path, mode)
        shutil.rmtree(self.work_dir, ignore_errors=False)
        try:
            os.rmdir(_SCRATCH_ROOT)
        except OSError:
            pass

    def _build_fixture(
        self,
        *,
        manifest_overrides=None,
        records_override=None,
        lineage_id="daily3-combined-L001",
        alias_symlink=False,
    ):
        if records_override is None:
            base = date(2026, 1, 1)
            records = []
            for i in range(4):
                d = (base + timedelta(days=i // 2)).isoformat()
                s = "midday" if i % 2 == 0 else "evening"
                records.append({"date": d, "session": s, "draw": 100 + i})
        else:
            records = records_override

        body = json.dumps(records).encode("utf-8")
        sha = hashlib.sha256(body).hexdigest()
        version_id = f"daily3-20260102T120000000000Z-{sha[:12]}"
        filename = f"{version_id}.json"

        version_path = os.path.join(self.work_dir, filename)
        with open(version_path, "wb") as fh:
            fh.write(body)

        alias_path = os.path.join(self.work_dir, "daily3.json")
        if os.path.lexists(alias_path):
            os.unlink(alias_path)
        if alias_symlink:
            os.symlink(filename, alias_path)
        else:
            with open(alias_path, "wb") as fh:
                fh.write(body)

        first = (
            {"date": records[0]["date"], "session": records[0]["session"]}
            if records and isinstance(records[0], dict)
            else {"date": "2026-01-01", "session": "midday"}
        )
        last = (
            {"date": records[-1]["date"], "session": records[-1]["session"]}
            if records and isinstance(records[-1], dict)
            else {"date": "2026-01-02", "session": "evening"}
        )

        manifest = {
            "manifest_schema_version": 1,
            "version_id": version_id,
            "filename": filename,
            "sha256": sha,
            "size_bytes": len(body),
            "record_count": len(records),
            "first_draw": first,
            "last_draw": last,
            "published_utc": "2026-01-02T12:00:00.000000Z",
            "dataset_lineage_id": lineage_id,
            "predecessor_sha256": None,
            "notes": {"synthetic": True},
        }
        if manifest_overrides:
            manifest.update(manifest_overrides)

        manifest_path = os.path.join(self.work_dir, "daily3_current.json")
        with open(manifest_path, "w", encoding="utf-8") as fh:
            json.dump(manifest, fh)

        avoid = [
            manifest_path,
            alias_path,
            version_path,
            sha,
            version_id,
            len(body),
            len(records),
            lineage_id,
            "2026-01-01",
            "2026-01-02",
        ] + [
            str(r["draw"]) for r in records if isinstance(r, dict) and "draw" in r
        ]
        return {
            "manifest_path": manifest_path,
            "alias_path": alias_path,
            "version_path": version_path,
            "manifest": manifest,
            "records": records,
            "sha": sha,
            "version_id": version_id,
            "size": len(body),
            "count": len(records),
            "avoid": avoid,
        }

    def _run_in_process(self, argv):
        out = io.StringIO()
        err = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = vdp.main(argv)
        return rc, out.getvalue(), err.getvalue()

    def _run_subprocess(self, argv):
        proc = subprocess.run(
            [sys.executable, _VERIFIER_SCRIPT] + list(argv),
            cwd=_REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        return proc.returncode, proc.stdout, proc.stderr

    def _run_both_modes(self, manifest_path, alias_path):
        results = {}
        for quiet in (False, True):
            argv = ["--manifest", manifest_path, "--alias", alias_path]
            if quiet:
                argv.append("--quiet")
            rc_in, out_in, err_in = self._run_in_process(argv)
            rc_sub, out_sub, err_sub = self._run_subprocess(argv)
            self.assertEqual(rc_in, rc_sub)
            self.assertEqual(out_in, out_sub)
            results[quiet] = (rc_in, out_in, err_in, rc_sub, out_sub, err_sub)
        return results

    def test_positive_controls_and_capture_works(self):
        # Prove stdout and stderr capture really observe output in both modes.
        out_cap = io.StringIO()
        err_cap = io.StringIO()
        with contextlib.redirect_stdout(out_cap), contextlib.redirect_stderr(err_cap):
            print("CAPTURE_OUT_OK", file=sys.stdout)
            print("CAPTURE_ERR_OK", file=sys.stderr)
        self.assertIn("CAPTURE_OUT_OK", out_cap.getvalue())
        self.assertIn("CAPTURE_ERR_OK", err_cap.getvalue())

        err_probe = io.StringIO()
        out_probe = io.StringIO()
        with contextlib.redirect_stdout(out_probe), contextlib.redirect_stderr(err_probe):
            with self.assertRaises(SystemExit) as ctx:
                vdp.main(["--unknown-u5a-flag"])
        self.assertEqual(ctx.exception.code, 2)
        self.assertIn("unrecognized arguments", err_probe.getvalue())

        sub_probe = subprocess.run(
            [sys.executable, _VERIFIER_SCRIPT, "--unknown-u5a-flag"],
            cwd=_REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(sub_probe.returncode, 2)
        self.assertIn("unrecognized arguments", sub_probe.stderr)

        for lineage in ("daily3-combined-L001", "practice-stream_a1-L002"):
            fx = self._build_fixture(lineage_id=lineage, alias_symlink=True)
            res = self._run_both_modes(fx["manifest_path"], fx["alias_path"])

            rc, out, err, _rc_s, _out_s, err_s = res[False]
            self.assertEqual(rc, 0)
            self.assertEqual(err, "")
            self.assertEqual(err_s, "")
            self.assertIn(fx["sha"], out)
            self.assertIn("2026-01-01", out)
            self.assertIn("2026-01-02", out)
            self.assertIn("midday", out)
            self.assertIn("evening", out)
            self.assertIn(fx["version_id"], out)
            self.assertIn(lineage, out)
            self.assertIn("TERMINAL STATE: PASS", out)

            rc_q, out_q, err_q, _rc_sq, _out_sq, err_sq = res[True]
            self.assertEqual(rc_q, 0)
            self.assertEqual(err_q, "")
            self.assertEqual(err_sq, "")
            self.assertIn("TERMINAL STATE: PASS", out_q)
            self.assertNotIn("[M0]", out_q)
            self.assertNotIn("[V6]", out_q)

    def test_required_fields_never_leak_marker_or_three_digit(self):
        base_fx = self._build_fixture()
        three = _pick_disjoint_three_digit(base_fx["avoid"])

        for field in vdp.REQUIRED_FIELDS:
            for token in (_MARKER, three):
                with self.subTest(field=field, token=token):
                    fx = self._build_fixture(manifest_overrides={field: token})
                    res = self._run_both_modes(fx["manifest_path"], fx["alias_path"])
                    for quiet in (False, True):
                        _rc, out, err, _rcs, outs, errs = res[quiet]
                        self.assertNotIn(token, out)
                        self.assertNotIn(token, err)
                        self.assertNotIn(token, outs)
                        self.assertNotIn(token, errs)
                    if field in (
                        "manifest_schema_version",
                        "version_id",
                        "filename",
                        "sha256",
                        "size_bytes",
                        "record_count",
                        "first_draw",
                        "last_draw",
                        "dataset_lineage_id",
                        "predecessor_sha256",
                    ):
                        self.assertIn(f"MALFORMED:{field}", res[False][1])

        # Special cases: endpoint dict with bad date/session, and existing file with bad filename.
        for field in ("first_draw", "last_draw"):
            for bad_ep in (
                {"date": three, "session": "midday"},
                {"date": "2026-01-01", "session": three},
                {"date": _MARKER, "session": _MARKER},
            ):
                fx = self._build_fixture(manifest_overrides={field: bad_ep})
                res = self._run_both_modes(fx["manifest_path"], fx["alias_path"])
                for quiet in (False, True):
                    _rc, out, err, _rcs, outs, errs = res[quiet]
                    self.assertNotIn(_MARKER, out)
                    self.assertNotIn(_MARKER, err)
                    self.assertNotIn(three, out)
                    self.assertNotIn(three, err)
                    self.assertNotIn(_MARKER, outs)
                    self.assertNotIn(three, outs)

        for bad_name in (_MARKER, three):
            fx = self._build_fixture(manifest_overrides={"filename": bad_name})
            dummy_path = os.path.join(self.work_dir, bad_name)
            with open(dummy_path, "wb") as fh:
                fh.write(b"[]")
            res = self._run_both_modes(fx["manifest_path"], fx["alias_path"])
            for quiet in (False, True):
                _rc, out, err, _rcs, outs, errs = res[quiet]
                self.assertNotIn(bad_name, out)
                self.assertNotIn(bad_name, err)
                self.assertNotIn(bad_name, outs)
                self.assertNotIn(bad_name, errs)
            self.assertIn("MALFORMED:filename", res[False][1])

    def test_extra_endpoint_field_on_passing_fixture(self):
        base_fx = self._build_fixture()
        three = _pick_disjoint_three_digit(base_fx["avoid"])

        for extra_val in (_MARKER, three):
            extra_key = "extra_key_u5a"
            fx = self._build_fixture(
                manifest_overrides={
                    "first_draw": {
                        "date": "2026-01-01",
                        "session": "midday",
                        extra_key: extra_val,
                    },
                    "last_draw": {
                        "date": "2026-01-02",
                        "session": "evening",
                        extra_key: extra_val,
                    },
                }
            )
            res = self._run_both_modes(fx["manifest_path"], fx["alias_path"])
            for quiet in (False, True):
                rc, out, err, rcs, outs, errs = res[quiet]
                self.assertEqual(rc, 0)
                self.assertEqual(rcs, 0)
                self.assertIn("TERMINAL STATE: PASS", out)
                self.assertNotIn(extra_key, out)
                self.assertNotIn(extra_val, out)
                self.assertNotIn(extra_key, err)
                self.assertNotIn(extra_val, err)
                self.assertNotIn(extra_key, outs)
                self.assertNotIn(extra_val, outs)
            self.assertIn("EXTRA_FIELD", res[False][1])

    def test_grammar_rejects_length_limit_and_invalid_tokens(self):
        base_fx = self._build_fixture()
        three = _pick_disjoint_three_digit(base_fx["avoid"])

        # Same length as valid date ("YYYY-MM-DD"), but not a real calendar date.
        fx = self._build_fixture(
            manifest_overrides={
                "first_draw": {"date": "2026-02-29", "session": "midday"},
                "last_draw": {"date": "2026-01-02\n", "session": "morning"},
            }
        )
        res = self._run_both_modes(fx["manifest_path"], fx["alias_path"])
        out = res[False][1]
        self.assertNotIn("2026-02-29", out)
        self.assertNotIn("morning", out)
        self.assertIn("MALFORMED:date", out)
        self.assertIn("MALFORMED:session", out)

        # Short 3-char token and newline/non-ASCII variants across other grammar fields.
        cases = [
            ("sha256", "A" * 64, "MALFORMED:sha256"),
            ("sha256", ("0" * 64) + "\n", "MALFORMED:sha256"),
            ("predecessor_sha256", "g" * 64, "MALFORMED:predecessor_sha256"),
            ("version_id", base_fx["version_id"] + "\n", "MALFORMED:version_id"),
            (
                "version_id",
                "daily3-٢٠٢٦٠١٠٢T120000000000Z-" + base_fx["sha"][:12],
                "MALFORMED:version_id",
            ),
            ("dataset_lineage_id", "daily3-combined-L001\n", "MALFORMED:dataset_lineage_id"),
            ("dataset_lineage_id", "practice-UPPER-L001", "MALFORMED:dataset_lineage_id"),
            ("dataset_lineage_id", three, "MALFORMED:dataset_lineage_id"),
        ]
        for field, bad_val, expected_tag in cases:
            with self.subTest(field=field, bad_val=bad_val):
                fx_c = self._build_fixture(manifest_overrides={field: bad_val})
                res_c = self._run_both_modes(fx_c["manifest_path"], fx_c["alias_path"])
                self.assertIn(expected_tag, res_c[False][1])
                if field == "version_id":
                    self.assertIn("version_id=MALFORMED:version_id", res_c[False][1])
                    self.assertIn("got MALFORMED:version_id", res_c[False][1])
                else:
                    self.assertNotIn(bad_val.strip("\n"), res_c[False][1])

    def test_broken_json_never_leaks_and_prints_exception_type_only(self):
        fx = self._build_fixture()
        three = _pick_disjoint_three_digit(fx["avoid"])

        broken_payload = f'{{"broken": "{_MARKER}", "num": {three}, bad'
        # Broken version file JSON first (check V3).
        with open(fx["version_path"], "w", encoding="utf-8") as fh:
            fh.write(broken_payload)
        res_v = self._run_both_modes(fx["manifest_path"], fx["alias_path"])
        for quiet in (False, True):
            rc, out, err, rcs, outs, errs = res_v[quiet]
            self.assertEqual(rc, 1)
            self.assertEqual(rcs, 1)
            self.assertNotIn(_MARKER, out)
            self.assertNotIn(three, out)
            self.assertNotIn(_MARKER, err)
            self.assertNotIn(three, err)
            self.assertNotIn(_MARKER, outs)
            self.assertNotIn(three, outs)
        self.assertIn("           JSONDecodeError\n", res_v[False][1])
        self.assertNotIn("JSONDecodeError:", res_v[False][1])
        self.assertNotIn("Expecting", res_v[False][1])

        # Broken manifest JSON (check M1).
        with open(fx["manifest_path"], "w", encoding="utf-8") as fh:
            fh.write(broken_payload)
        res_m = self._run_both_modes(fx["manifest_path"], fx["alias_path"])
        for quiet in (False, True):
            rc, out, err, rcs, outs, errs = res_m[quiet]
            self.assertEqual(rc, 1)
            self.assertEqual(rcs, 1)
            self.assertNotIn(_MARKER, out)
            self.assertNotIn(three, out)
            self.assertNotIn(_MARKER, err)
            self.assertNotIn(three, err)
            self.assertNotIn(_MARKER, outs)
            self.assertNotIn(three, outs)
        self.assertIn("           JSONDecodeError\n", res_m[False][1])
        self.assertNotIn("JSONDecodeError:", res_m[False][1])
        self.assertNotIn("Expecting", res_m[False][1])
        self.assertNotIn("line 1", res_m[False][1])
        self.assertNotIn("column ", res_m[False][1])

    def test_numeric_fields_print_counted_and_declared_differs(self):
        base_fx = self._build_fixture()
        bad_size = _pick_disjoint_int(base_fx["avoid"], start=71000)
        bad_count = _pick_disjoint_int(base_fx["avoid"] + [bad_size], start=78000)
        bad_schema = _pick_disjoint_int(base_fx["avoid"] + [bad_size, bad_count], start=85000)

        fx = self._build_fixture(
            manifest_overrides={
                "size_bytes": bad_size,
                "record_count": bad_count,
                "manifest_schema_version": bad_schema,
            }
        )
        res = self._run_both_modes(fx["manifest_path"], fx["alias_path"])
        for quiet in (False, True):
            rc, out, err, rcs, outs, errs = res[quiet]
            self.assertEqual(rc, 1)
            self.assertEqual(rcs, 1)
            for forbidden in (str(bad_size), str(bad_count), str(bad_schema)):
                self.assertNotIn(forbidden, out)
                self.assertNotIn(forbidden, err)
                self.assertNotIn(forbidden, outs)
                self.assertNotIn(forbidden, errs)

        out_full = res[False][1]
        self.assertIn("supported [1], DECLARED_DIFFERS", out_full)
        self.assertIn(f"on disk {fx['size']}, DECLARED_DIFFERS", out_full)
        self.assertIn(f"counted {fx['count']}, DECLARED_DIFFERS", out_full)

        # bool/float values must fail as MALFORMED, never masquerade as 1.
        fx_bool = self._build_fixture(
            manifest_overrides={
                "manifest_schema_version": True,
                "size_bytes": float(fx["size"]),
                "record_count": float(fx["count"]),
            }
        )
        res_b = self._run_both_modes(fx_bool["manifest_path"], fx_bool["alias_path"])
        out_b = res_b[False][1]
        self.assertEqual(res_b[False][0], 1)
        self.assertIn("MALFORMED:manifest_schema_version", out_b)
        self.assertIn("MALFORMED:size_bytes", out_b)
        self.assertIn("MALFORMED:record_count", out_b)

    def test_file_and_json_errors_print_exception_type_only(self):
        # 1. Invalid UTF-8 bytes in manifest -> UnicodeDecodeError only.
        fx_utf = self._build_fixture()
        with open(fx_utf["manifest_path"], "wb") as fh:
            fh.write(b"\xff\xfe\xfd")
        res_utf = self._run_both_modes(fx_utf["manifest_path"], fx_utf["alias_path"])
        out_utf = res_utf[False][1]
        self.assertEqual(res_utf[False][0], 1)
        self.assertIn("           UnicodeDecodeError\n", out_utf)
        self.assertNotIn("UnicodeDecodeError:", out_utf)
        self.assertNotIn("codec", out_utf)

        # 2. Unreadable manifest / version / alias files -> PermissionError only.
        if os.geteuid() != 0:
            fx_perm_m = self._build_fixture()
            os.chmod(fx_perm_m["manifest_path"], 0o000)
            self._chmod_restore.append((fx_perm_m["manifest_path"], 0o600))
            res_pm = self._run_both_modes(fx_perm_m["manifest_path"], fx_perm_m["alias_path"])
            os.chmod(fx_perm_m["manifest_path"], 0o600)
            out_pm = res_pm[False][1]
            self.assertEqual(res_pm[False][0], 1)
            self.assertIn("           PermissionError\n", out_pm)
            self.assertNotIn("PermissionError:", out_pm)
            self.assertNotIn("Permission denied", out_pm)
            self.assertNotIn("Errno", out_pm)

            fx_perm_v = self._build_fixture()
            os.chmod(fx_perm_v["version_path"], 0o000)
            self._chmod_restore.append((fx_perm_v["version_path"], 0o600))
            res_pv = self._run_both_modes(fx_perm_v["manifest_path"], fx_perm_v["alias_path"])
            os.chmod(fx_perm_v["version_path"], 0o600)
            out_pv = res_pv[False][1]
            self.assertEqual(res_pv[False][0], 1)
            self.assertIn("           PermissionError\n", out_pv)
            self.assertNotIn("Permission denied", out_pv)

            fx_perm_a = self._build_fixture()
            os.chmod(fx_perm_a["alias_path"], 0o000)
            self._chmod_restore.append((fx_perm_a["alias_path"], 0o600))
            res_pa = self._run_both_modes(fx_perm_a["manifest_path"], fx_perm_a["alias_path"])
            os.chmod(fx_perm_a["alias_path"], 0o600)
            out_pa = res_pa[False][1]
            self.assertEqual(res_pa[False][0], 1)
            self.assertIn("           PermissionError\n", out_pa)
            self.assertNotIn("Permission denied", out_pa)

        # 3. Missing manifest -> UNAVAILABLE (exit code 2).
        missing_manifest = os.path.join(self.work_dir, "missing_manifest.json")
        alias_unused = os.path.join(self.work_dir, "unused_alias.json")
        res_u = self._run_both_modes(missing_manifest, alias_unused)
        self.assertEqual(res_u[False][0], 2)
        self.assertIn("TERMINAL STATE: UNAVAILABLE", res_u[False][1])

    def test_non_dict_version_records_and_quiet_rows_sanitized(self):
        base_fx = self._build_fixture()
        three = _pick_disjoint_three_digit(base_fx["avoid"])

        fx_nondict = self._build_fixture(records_override=[_MARKER, three])
        res_nd = self._run_both_modes(fx_nondict["manifest_path"], fx_nondict["alias_path"])
        for quiet in (False, True):
            _rc, out, err, _rcs, outs, errs = res_nd[quiet]
            self.assertNotIn(_MARKER, out)
            self.assertNotIn(three, out)
            self.assertNotIn(_MARKER, err)
            self.assertNotIn(three, err)
            self.assertNotIn(_MARKER, outs)
            self.assertNotIn(three, outs)
        self.assertIn("MALFORMED:first_draw", res_nd[False][1])
        self.assertIn("MALFORMED:last_draw", res_nd[False][1])

        fx_q = self._build_fixture(
            manifest_overrides={
                "dataset_lineage_id": _MARKER,
                "first_draw": {
                    "date": "2026-01-01",
                    "session": "midday",
                    "extra_q": three,
                },
            }
        )
        state, rep = vdp.verify(fx_q["manifest_path"], fx_q["alias_path"], quiet=True)
        self.assertEqual(state, "PASS")
        for cid, desc, _ok, detail in rep.rows:
            self.assertNotIn(_MARKER, cid + desc + detail)
            self.assertNotIn(three, cid + desc + detail)
            self.assertNotIn("extra_q", detail)


# ---- s522a (U5a fix round 1, item 1 / attack A2): the formatter is the wall ------

_THREE = "737"


def _misuse_tail():
    return "\n".join(vdp._MISUSE_LINES) + "\n"

# One call site per variant, changed to hand the formatter file content.  Each
# (old, new) must match the verifier source exactly once.
_CALL_SITE_MUTANTS = {
    # S16 (attack s520a): M2 hands the manifest's top-level value, as bare text.
    "S16_bare": ("_Code(type(manifest).__name__)", "repr(manifest)[:40]"),
    # S16 again, but the content is wrapped as if it were a fixed code.
    "S16_as_code": ("_Code(type(manifest).__name__)", "_Code(repr(manifest)[:40])"),
    # M5 hands the declared sha256 as bare text in place of a grammar-checked field.
    "M5_bare": ('"M5", _is_valid_sha256(declared_sha), "got", _Field(_FIELD_SHA256, declared_sha)',
                '"M5", _is_valid_sha256(declared_sha), "got", declared_sha'),
}


class TestFormatterWall(unittest.TestCase):
    """REV9 5.3 item 1, owner fix round 2026-12-21: _format_diagnostic itself refuses
    anything but a fixed code, a grammar-checked field, an exception type or a
    computed integer.  A refusal is a programming error with a fixed message, and
    the verifier then ends in a fixed FAIL, never a traceback with content."""

    def setUp(self):
        os.makedirs(_SCRATCH_ROOT, exist_ok=True)
        self.work_dir = tempfile.mkdtemp(prefix="u5aw_", dir=_SCRATCH_ROOT)

    def tearDown(self):
        shutil.rmtree(self.work_dir, ignore_errors=False)
        try:
            os.rmdir(_SCRATCH_ROOT)
        except OSError:
            pass

    def _clean(self, text):
        return text.replace(self.work_dir, "<WORK>")

    def _assert_refused(self, call):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            with self.assertRaises(vdp._FormatterMisuse) as ctx:
                call()
        exc = ctx.exception
        self.assertEqual(str(exc), vdp._FormatterMisuse.MESSAGE)
        self.assertEqual(exc.args, (vdp._FormatterMisuse.MESSAGE,))
        self.assertIsNone(exc.__cause__)
        self.assertTrue(exc.__suppress_context__)
        self.assertEqual(out.getvalue(), "")
        self.assertEqual(err.getvalue(), "")
        for tok in (_MARKER, _THREE):
            self.assertNotIn(tok, vdp._FormatterMisuse.MESSAGE)

    def test_direct_call_refuses_free_text_marker_and_three_digit(self):
        f = vdp._format_diagnostic
        raw_values = (_MARKER, _THREE, 737, "", b"737", {_MARKER: _THREE}, [_THREE], None, True)
        for kind in sorted(vdp._LAYOUTS):
            slots = vdp._LAYOUTS[kind].count("{")
            for raw in raw_values:
                with self.subTest(kind=kind, raw=raw):
                    parts = [raw] + [vdp._Code("PASS")] * max(0, slots - 1)
                    self._assert_refused(lambda: f(kind, *parts))
        bad_tokens = (
            vdp._Code(_MARKER), vdp._Code(_THREE), vdp._Code(737), vdp._Code(None),
            vdp._Field(_MARKER, "2020-01-01"), vdp._Field(_THREE, "2020-01-01"),
            vdp._Field(None, "x"), vdp._ExcType(_MARKER), vdp._ExcType(_THREE),
            vdp._Count(_THREE), vdp._Count(True), vdp._Count(-1), vdp._Count(7.0),
            vdp._Sub(_MARKER, ()), vdp._Sub("exc_type", (_MARKER,)),
        )
        for tok in bad_tokens:
            with self.subTest(token=type(tok).__name__):
                self._assert_refused(lambda: f("exc_type", tok))
        for kind in (_MARKER, _THREE, None, 737):
            with self.subTest(kind=kind):
                self._assert_refused(lambda: f(kind))
        # wrong number of parts for the layout
        self._assert_refused(lambda: f("got"))
        self._assert_refused(lambda: f("got", vdp._Code("PASS"), vdp._Code("PASS")))

    def test_every_field_grammar_is_checked_by_the_formatter(self):
        f = vdp._format_diagnostic
        for field in sorted(vdp._FIELDS):
            for raw in (_MARKER, _THREE, _MARKER + "\n", 737, [_THREE], {_MARKER: _THREE},
                        (_MARKER, _THREE), (_THREE, 737), ("a" * 64 + _MARKER, 737)):
                with self.subTest(field=field, raw=raw):
                    text = f("got", vdp._Field(field, raw))
                    self.assertNotIn(_MARKER, text)
                    self.assertNotIn(_THREE, text)
        # positive controls: content that passes the field's grammar is printed
        good_sha = "a" * 64
        self.assertEqual(f("got", vdp._Field("sha256", good_sha)), "got " + good_sha)
        self.assertEqual(f("got", vdp._Field("sha256", _MARKER)), "got MALFORMED:sha256")
        self.assertEqual(f("got", vdp._Field("session", "midday")), "got midday")
        self.assertEqual(f("got", vdp._Field("date", "2020-01-01")), "got 2020-01-01")
        self.assertEqual(f("got", vdp._Field("date", "2020-02-30")), "got MALFORMED:date")
        self.assertEqual(f("got", vdp._Count(5)), "got 5")
        self.assertEqual(f("got", vdp._ExcType(ValueError("ZZ" + _MARKER))), "got ValueError")
        self.assertEqual(f("got", vdp._ExcType(KeyError)), "got KeyError")
        self.assertEqual(f("got", vdp._Code("FAIL")), "got FAIL")

    def test_codes_are_closed_and_hold_no_bare_number(self):
        for code in vdp._CODES:
            self.assertIsInstance(code, str)
            self.assertFalse(code.strip().isdigit(), code)
        self.assertNotIn(_MARKER, vdp._CODES)
        self.assertNotIn(_THREE, vdp._CODES)

    def _mutant_copy(self, name):
        old, new = _CALL_SITE_MUTANTS[name]
        with open(_VERIFIER_SCRIPT, encoding="utf-8") as fh:
            src = fh.read()
        self.assertEqual(src.count(old), 1, "anchor for %s must match once" % name)
        path = os.path.join(self.work_dir, "mutant_%s.py" % name)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(src.replace(old, new))
        return path

    def _fixture_dir(self, manifest_obj):
        d = tempfile.mkdtemp(prefix="fx_", dir=self.work_dir)
        mp = os.path.join(d, "daily3_current.json")
        with open(mp, "w", encoding="utf-8") as fh:
            json.dump(manifest_obj, fh)
        return mp, os.path.join(d, "daily3.json")

    def _assert_fixed_fail(self, path, mp, ap):
        import importlib.util
        spec = importlib.util.spec_from_file_location("_u5a_mut_%d" % id(path), path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        for quiet in (False, True):
            argv = ["--manifest", mp, "--alias", ap] + (["--quiet"] if quiet else [])
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                rc = mod.main(argv)
            proc = subprocess.run([sys.executable, path] + argv, cwd=self.work_dir,
                                  capture_output=True, text=True, check=False)
            for label, (r, o, e) in (("in-process", (rc, out.getvalue(), err.getvalue())),
                                     ("child", (proc.returncode, proc.stdout, proc.stderr))):
                with self.subTest(path=os.path.basename(path), quiet=quiet, run=label):
                    self.assertEqual(r, 1)
                    self.assertEqual(e, "")
                    self.assertNotIn("Traceback", o + e)
                    self.assertTrue(o.endswith(_misuse_tail()), o)
                    for tok in (_MARKER, _THREE):
                        self.assertNotIn(tok, self._clean(o))
                        self.assertNotIn(tok, self._clean(e))

    def test_call_site_handing_content_ends_in_fixed_fail(self):
        # S16 (attack s520a): M2 changed to pass the manifest's top-level value.
        for name in ("S16_bare", "S16_as_code"):
            path = self._mutant_copy(name)
            for top in ([_MARKER], _THREE, _MARKER + _THREE):
                mp, ap = self._fixture_dir(top)
                self._assert_fixed_fail(path, mp, ap)
        # M5 changed to pass the declared sha256 as bare text.
        path = self._mutant_copy("M5_bare")
        for val in (_MARKER, _THREE, "a" * 64):
            m = {k: 1 for k in vdp.REQUIRED_FIELDS}
            m.update(sha256=val, dataset_lineage_id="daily3-combined-L001",
                     manifest_schema_version=1)
            mp, ap = self._fixture_dir(m)
            self._assert_fixed_fail(path, mp, ap)

    def test_unchanged_verifier_never_reaches_the_misuse_ending(self):
        # Control: the same inputs through the real verifier end in the normal sentinel.
        for top in ([_MARKER], _THREE):
            mp, ap = self._fixture_dir(top)
            out = io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
                rc = vdp.main(["--manifest", mp, "--alias", ap])
            self.assertEqual(rc, 1)
            self.assertNotIn(vdp._FormatterMisuse.MESSAGE, out.getvalue())
            self.assertIn("top level is", out.getvalue())
            self.assertIn("TERMINAL STATE: FAIL", out.getvalue())


if __name__ == "__main__":
    unittest.main()
