"""As delay.py for s553a, with the handshake test emptied (it fails first and hides later ones); then single pauses on the handshake test."""
import runpy
from lib import *
import lib
lib_pool, lib.pool = lib.pool, lambda *a, **k: None
g = runpy.run_path(str(Path(__file__).with_name("delay.py")))
HS = "    def test_GAP1_tls_handshake_is_not_bounded_by_the_deadline(self):\n"
def rest(kind, D):
    def f():
        d = copy(); noop(d, "s553a"); p = d/"tests"/F["s553a"]; sub(p, HS, HS + "        return\n")
        end(p, f"D = {D}\n" + g["HEAD"] + g["KINDS"][kind])
        rc, o, e = run(d, "--mutants", "68", "68"); return f"rc={rc} {o.splitlines()[-1]} {e[-200:]}"
    return f
SPOTS = {
 "ssl.create_default_context slow (reading the certificate store)": "_c = _ssl.create_default_context\ndef _cc(*a, **k):\n    if _on(): _slp(D)\n    return _c(*a, **k)\n_ssl.create_default_context = _cc\n",
 "lookup thread starts late (stated place)": g["KINDS"]["every thread starts late"],
 "handshake begins late (after connect)": g["KINDS"]["TLS handshake starts late, both ends"],
}
def spot(kind, D):
    def f():
        d = copy(); noop(d, "s553a"); end(d/"tests"/F["s553a"], f"D = {D}\n" + g["HEAD"] + SPOTS[kind])
        rc, o, e = run(d, "--mutants", "68", "68"); return f"rc={rc} {o.splitlines()[-1]} {e[-200:]}"
    return f
lib_pool([(f"handshake test emptied | {k} | {D} s", rest(k, D)) for k in g["KINDS"] for D in (0.65, 1.5)] + [(f"nothing emptied | {k} | {D} s", spot(k, D)) for k in SPOTS for D in (0.55, 0.65)], 16)
