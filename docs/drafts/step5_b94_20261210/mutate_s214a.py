"""s214a: mutants for the winner copy (clear the canonical sidecar first, models next, the winner's sidecar last). Each
runs tests/test_b94_pair_restore.py on the mutant (B94_MPO). KILLED = the suite goes red; the unmutated control must be
green. mutate_s206a.py still applies to this code as it is and is run beside this one. Usage: mutate_s214a.py <scratch dir>"""
import os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
R = Path(__file__).resolve().parents[3]; SRC = (R / "meta_prediction_optimizer_anti_overfit.py").read_text()
OUT = Path(sys.argv[1]).resolve(); OUT.mkdir(parents=True, exist_ok=True)
P12, P16 = " " * 12, " " * 16


def clear(ind):
    return f"{ind}if os.path.lexists(_r19_canon):\n{ind}    os.remove(_r19_canon)\n"


LOOP = 'for fn in [*_b94_model_files, "best_model.meta.json"]:\n'
HEAD = clear(P12) + P12 + LOOP
OLD_LOOP = ('for fn in ["best_model.cbm", "best_model.meta.json", "best_model.pt", "best_model.pth", "best_model.txt", '
            '"best_model.json"]:\n')
WITH = "        with _b94_restoring(out_path, summary, f\"putting the winner's ({winner}) files back\", winner_dir):\n"
COPY = P16 + "_s88_copy_if_exists(src, dst)\n"
PRINT = '        print(f"[S88][COMPARE] Restored winner artifacts'

M = {
 "control (no mutation)": [],
 "whole fix reverted (s206a's code)": [(HEAD, P12 + OLD_LOOP)],
 "last child's sidecar not cleared first": [(HEAD, P12 + LOOP)],
 "sidecar cleared, but put back second as before": [(LOOP, OLD_LOOP)],
 "sidecar cleared, but put back first": [(LOOP, 'for fn in ["best_model.meta.json", *_b94_model_files]:\n')],
 "sidecar cleared after the copy, not before": [(HEAD, P12 + LOOP), (COPY + PRINT, COPY + clear(P12) + PRINT)],
 "winner's sidecar never put back": [(LOOP, "for fn in _b94_model_files:\n")],
 "winner's model files never put back": [(LOOP, 'for fn in ["best_model.meta.json"]:\n')],
 "cleared only with step2_apply on": [(HEAD, P12 + 'if args_dict.get("step2_apply") == "on":\n' + clear(P16) + P12 + LOOP)],
 "cleared only with step2_apply off": [(HEAD, P12 + 'if args_dict.get("step2_apply") != "on":\n' + clear(P16) + P12 + LOOP)],
 "cleared only when the winner is the last child": [(HEAD, P12 + 'if winner == m:\n' + clear(P16) + P12 + LOOP)],
 "cleared with a hash refusal (stops a run that completed before)": [
     (HEAD, P12 + "_r19_clear_canonical_sidecar(_r19_canon, _r19_kept)\n" + P12 + LOOP)],
 "cleared outside the recorded block": [(HEAD, P12 + LOOP), (WITH, clear("        ") + WITH)],
 "cleared only when the copy raises": [(HEAD, P12 + LOOP), (COPY + PRINT, (
     P16 + "try:\n    " + COPY + P16 + "except BaseException:\n    " + P16 + "if os.path.exists(_r19_canon):\n        " + P16
     + "os.remove(_r19_canon)\n" + P16 + "    raise\n" + PRINT))],
}


def one(kv):
    i, (name, subs) = kv; s = SRC
    for a, b in subs:
        assert s.count(a) == 1, (name, s.count(a)); s = s.replace(a, b)
    f = OUT / f"m{i}.py"; f.write_text(s); compile(s, str(f), "exec")
    p = subprocess.run([sys.executable, "-m", "pytest", "-q", "--tb=no", "-p", "no:cacheprovider", f"--basetemp={OUT}/t{i}",
                        "tests/test_b94_pair_restore.py"], cwd=R, env={**os.environ, "B94_MPO": str(f)}, capture_output=True, text=True)
    red = sorted({x.split("::")[1].split("[")[0].split(" ")[0] for x in p.stdout.splitlines() if x.startswith("FAILED")})
    last = next((x for x in reversed(p.stdout.splitlines()) if " in " in x), "")
    v = {0: "GREEN   " if not subs else "SURVIVED", 1: "KILLED  "}.get(p.returncode, "ERROR   ")
    return bool(subs) == (p.returncode == 1), f"{v} {name}: {last}" + "".join(f"\n           {t}" for t in red)


with ThreadPoolExecutor(6) as ex:
    res = list(ex.map(one, enumerate(M.items())))
print("\n".join(r[1] for r in res))
print(f"{sum(r[0] for r in res[1:])}/{len(res) - 1} mutants killed; control {'green' if res[0][0] else 'NOT GREEN'}")
sys.exit(0 if all(r[0] for r in res) else 1)
