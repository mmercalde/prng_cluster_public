#!/usr/bin/env python3
"""s141a red-then-green proof. For each fix: copy observation_console/ and the test file into a
throwaway folder, remove the fix from serve.py (one exact string, must match once), run that
fix's test -> must be RED; run it on the unmodified copy -> must be GREEN.

Run from the worktree root: python3 docs/drafts/console_v1/s141a_red_green.py
"""
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# (finding, test, string in serve.py, replacement that removes the fix)
MUTATIONS = [
    ("F-3", "test_f3_unreadable_fixture",
     "    except OSError as exc:\n        raise Unreadable(", "    except OverflowError as exc:\n        raise Unreadable("),
    ("F-4", "test_f4_unreadable_manifest",
     "    except Unreadable as exc:\n        return unreadable(\"copy manifest unreadable",
     "    except OverflowError as exc:\n        return unreadable(\"copy manifest unreadable"),
    ("F-5 KeyError", "test_f5_malformed_content_keyerror",
     "except (KeyError, TypeError, AttributeError, ValueError, ZeroDivisionError)", "except (OverflowError,)"),
    ("F-5 date", "test_f5_bad_manifest_date",
     "    except ValueError:\n        raise Unreadable(\"copy_time is not an ISO",
     "    except OverflowError:\n        raise Unreadable(\"copy_time is not an ISO"),
    ("F-5 symlink", "test_f5_symlink_escape_refused",
     "    if not _inside(path, root):", "    if False:"),
    ("F-6", "test_f6_no_copy_record_not_ok",
     "    if entry is None:\n        env[\"states\"] = [NO_COPY_RECORD]\n        return env\n", ""),
    ("F-8 copy", "test_f8_stale_copy_against_clock",
     "    if copy_age > stale_after:", "    if False:"),
    ("F-8 sample", "test_f8_stale_sample_against_clock",
     "elif age > stale_after_s or age_now > stale_after_s:", "elif age > stale_after_s:"),
    ("F-8 negative", "test_f8_sample_after_copy_unreadable",
     "        if age < 0:", "        if False:"),
    ("F-9", "test_f9_label_exact_field",
     "r.get(\"label\") == SYNTHETIC for r in rows)", "SYNTHETIC in json.dumps(r) for r in rows)"),
    ("F-12", "test_f12_q1_allow_list",
     "parsed, env[\"withheld_fields\"] = _allow_q1(parsed)", "env[\"withheld_fields\"] = []"),
    ("F-14", "test_f14_changed_since_copy",
     "        env[\"states\"].append(CHANGED)", "        pass"),
    ("F-15", "test_f15_unlabelled_refused",
     "    if not _labelled(parsed, spec[\"kind\"]):", "    if False:"),
]


def run(test, old=None, new=None):
    tmp = tempfile.mkdtemp(prefix="s141a_rg_")
    try:
        shutil.copytree(os.path.join(ROOT, "observation_console"), os.path.join(tmp, "observation_console"),
                        symlinks=True, ignore=shutil.ignore_patterns("__pycache__"))
        os.makedirs(os.path.join(tmp, "tests"))
        shutil.copy(os.path.join(ROOT, "tests", "test_observation_console_o1.py"), os.path.join(tmp, "tests"))
        if old is not None:
            p = os.path.join(tmp, "observation_console", "serve.py")
            src = open(p, encoding="utf-8").read()
            if src.count(old) != 1:
                return "MUTATION-NOT-FOUND"
            open(p, "w", encoding="utf-8").write(src.replace(old, new))
        r = subprocess.run([sys.executable, "tests/test_observation_console_o1.py", "Fixes141a." + test],
                           cwd=tmp, capture_output=True, text=True, timeout=120)
        last = [ln for ln in r.stderr.splitlines() if ln.strip()][-1]
        return ("GREEN " if r.returncode == 0 else "RED ") + last
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    bad = 0
    for finding, test, old, new in MUTATIONS:
        red, green = run(test, old, new), run(test)
        ok = red.startswith("RED") and green.startswith("GREEN")
        bad += not ok
        print("%-13s %-38s fix removed: %-28s fix present: %-12s %s"
              % (finding, test, red, green, "PASS" if ok else "PROOF FAILED"), flush=True)
    print("red-then-green: %d of %d proven" % (len(MUTATIONS) - bad, len(MUTATIONS)))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
