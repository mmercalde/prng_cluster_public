"""Q5: a no-op row on the unchanged transport; pauses planted only in mutant runs, at one KIND of place for the whole suite.
SURVIVED or PROBLEM is right; 'killed' is a false kill. Every kill found here is compared by hand with the request's stated limits."""
from lib import *
HEAD = f"""import threading as _th, time as _tm, ssl as _ssl, socket as _so
_slp = _tm.sleep
def _on(): return T.__name__ != {CLEAN}
"""
KINDS = {
 "every thread starts late": "_r = _th.Thread.run\ndef _run(self):\n    if _on(): _slp(D)\n    _r(self)\n_th.Thread.run = _run\n",
 "every finished Event.wait returns late": "_w = _th.Event.wait\ndef _wait(self, timeout=None):\n    r = _w(self, timeout)\n    if _on() and timeout is not None: _slp(D)\n    return r\n_th.Event.wait = _wait\n",
 "every time.sleep is longer": "_tm.sleep = lambda x: _slp(x + (D if _on() else 0))\n",
 "server accept late": "_a = _so.socket.accept\ndef _acc(self):\n    r = _a(self)\n    if _on(): _slp(D)\n    return r\n_so.socket.accept = _acc\n",
 "TLS handshake starts late, both ends": "_ws = _ssl.SSLContext.wrap_socket\ndef _wrap(self, *a, **k):\n    if _on(): _slp(D)\n    return _ws(self, *a, **k)\n_ssl.SSLContext.wrap_socket = _wrap\n",
}
def go(suite, kind, D):
    def f():
        d = copy(); noop(d, suite)
        end(d/"tests"/F[suite], f"D = {D}\n" + HEAD + KINDS[kind])
        rc, o, e = run(d, "--mutants", "68", "68"); return f"rc={rc} {o.splitlines()[-1] if o else ''} {e[-250:]}"
    return f
pool([(f"{s} | {k} | {D} s", go(s, k, D)) for s in ("main", "s553a", "s545a", "s536a") for k in KINDS for D in ((0.65, 1.5) if s in ("main", "s553a") else (1.5,))], 12)
