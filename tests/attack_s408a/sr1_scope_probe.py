"""s408a: SR-1 probe for tests/test_s172_admission_stall.py G-SCOPE (u34_sr1.diff).

G-SCOPE raises at its FIRST failed `ok_`; on this tree the `added` check fails
first on main's own `validate_skip_delivery` (a known red), so the `changed`
check is never reached. This probe evaluates every condition of G-SCOPE
separately, using the suite's own `_def_digests`, BASE_COMMIT and the declared
sets, for:
  TREE                      the coordinator as it is
  MAIN                      the coordinator at 5250961 (no U-34)
  REVERT:<name>             the tree with one U-34 definition replaced by its
                            5250961 text (or removed, for the added one)
For each it prints the three sets G-SCOPE compares and the message the gate's
first failing `ok_` gives, and what the later checks would say if reached.
Read-only: works on strings; writes nothing.
usage: python sr1_scope_probe.py
"""
import ast
import os
import subprocess
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_ROOT, "tests"))
sys.argv = [sys.argv[0]]
import test_s172_admission_stall as S  # noqa: E402

MAIN = "5250961"
C = "miner/range_miner_coordinator.py"


def show(rev):
    return subprocess.check_output(["git", "-C", _ROOT, "show", f"{rev}:{C}"]).decode()


def _span(src, qual):
    tree = ast.parse(src)
    parts = qual.split(".")
    nodes = tree.body
    node = None
    for p in parts:
        node = next(n for n in nodes if getattr(n, "name", None) == p)
        nodes = getattr(node, "body", [])
    start = (node.decorator_list[0].lineno if node.decorator_list else node.lineno) - 1
    return start, node.end_lineno


def replace_def(tree_src, main_src, qual):
    lines = tree_src.splitlines(keepends=True)
    s, e = _span(tree_src, qual)
    if main_src is None:
        return "".join(lines[:s] + lines[e:])
    m = main_src.splitlines(keepends=True)
    ms, me = _span(main_src, qual)
    return "".join(lines[:s] + m[ms:me] + lines[e:])


def evaluate(label, src, base_d):
    l = S._def_digests(src)
    b = base_d
    pinned_bad = [k for k in S.PINNED_SAME if not (k in b and k in l and b[k] == l[k])]
    changed = {k for k in b if k in l and b[k] != l[k]}
    added, removed = set(l) - set(b), set(b) - set(l)
    c_added = added == S.DECLARED_ADDED_VS_BASE and not removed
    c_changed = changed == S.DECLARED_CHANGED_VS_BASE
    msg_added = (f"added {sorted(added - S.DECLARED_ADDED_VS_BASE)} removed {sorted(removed)}; "
                 f"declared added but absent {sorted(S.DECLARED_ADDED_VS_BASE - added)}")
    msg_changed = (f"undeclared {sorted(changed - S.DECLARED_CHANGED_VS_BASE)}; "
                   f"declared but unchanged {sorted(S.DECLARED_CHANGED_VS_BASE - changed)}")
    first = ("PINNED " + str(pinned_bad) if pinned_bad else
             ("Fail: " + msg_added) if not c_added else
             ("Fail: " + msg_changed) if not c_changed else "PASS")
    print(f"--- {label}")
    print(f"  gate's message (first failing ok_): {first}")
    print(f"  added-check   : {'ok' if c_added else 'FAIL'}: {msg_added}")
    print(f"  changed-check : {'ok' if c_changed else 'FAIL'}: {msg_changed}")
    return changed, added


def main():
    base_d = S._def_digests(show(S.BASE_COMMIT))
    tree_src = open(os.path.join(_ROOT, C), encoding="utf-8").read()
    main_src = show(MAIN)
    ch_t, ad_t = evaluate("TREE", tree_src, base_d)
    ch_m, ad_m = evaluate("MAIN 5250961 (no U-34)", main_src, base_d)
    dm, dt = S._def_digests(main_src), S._def_digests(tree_src)
    u34_changed = sorted(k for k in dm if k in dt and dm[k] != dt[k])
    u34_added = sorted(set(dt) - set(dm))
    print(f"--- U-34's own definitions (tree vs 5250961): changed {u34_changed}; "
          f"added {u34_added}; removed {sorted(set(dm) - set(dt))}")
    print(f"    of which declared in SR-1: changed "
          f"{sorted(set(u34_changed) & S.DECLARED_CHANGED_VS_BASE)}, added "
          f"{sorted(set(u34_added) & S.DECLARED_ADDED_VS_BASE)}")
    print(f"    U-34-changed but NOT declared (hidden under main's own red): "
          f"{sorted(set(u34_changed) - S.DECLARED_CHANGED_VS_BASE)}")
    for q in u34_changed:
        evaluate(f"REVERT:{q}", replace_def(tree_src, main_src, q), base_d)
    for q in u34_added:
        evaluate(f"REMOVE:{q}", replace_def(tree_src, None, q), base_d)


if __name__ == "__main__":
    main()
