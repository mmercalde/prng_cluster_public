"""Per-process observer for the item 6 loop tests (lane D). Inert unless LOOPTEST_OBS_DIR is set.

Put this directory first on PYTHONPATH of a test run; every Python process of that run (WATCHER,
Chapter 13, Step 6, stubs) then logs, to $LOOPTEST_OBS_DIR/<pid>.jsonl, line by line, fsynced:
  start    pid, ppid, pgid, sid, argv, cwd, wall time
  popen    every subprocess.Popen (executable, first argv items)
  connect  every socket.connect with an address tuple (AF_UNIX paths are not logged); `loopback`
  pw_open  every open() FOR WRITE of a file named pending_approval.json (write-boundary check,
           not a poll: the audit event fires before the file can exist; Beta R3 Q3)
  pw_move  every os.rename/os.replace whose target is named pending_approval.json
It decides nothing and changes nothing, except two FIXTURE controls and the MUTANTS below, each
active only when its variable is set by a test:
  LOOPTEST_HOLD_C13_S=N        a chapter_13_orchestrator.py process sleeps N s at start (a grade
                               child that is alive while its parent is killed; Beta R3 Q1)
  LOOPTEST_HOLD_ONCE=<file>    ... only the first such process (the file is created in OBS_DIR)
  LOOPTEST_MUTANT=<id>         a weaker code, applied at a public boundary (hits logged):
     M_Q3_PENDING      Chapter 13: request_approval also writes pending_approval.json, status
                       pending (a request function that ignores the audit-only mode)
     M_NOFLOCK         WATCHER: fcntl.flock is a no-op (no exclusive workspace claim)
     M_OPEN_TAIL_DROP  WATCHER: pool_contract.read_ledger drops OPEN_TAIL entries (seal class
                       counted from parsed rows only; Beta R3 finding 2)
     M_E41S_NOCHECK    WATCHER: the loop's Step 1 manifest check is a no-op (attack s26e N-a)
     M_HIDE_PENDING    WATCHER: a pending_approval.json is invisible (exists/isfile False, open
                       raises FileNotFoundError): a start that never looks for a stale request
Synthetic draws only. Nothing here reads or prints a draw value.
"""
import json
import os
import sys
import time

_OBS = os.environ.get("LOOPTEST_OBS_DIR")

try:                                   # keep the system sitecustomize this file shadows (apport)
    import apport_python_hook          # noqa: F401
except ImportError:
    pass
else:
    apport_python_hook.install()


def _script():
    a0 = sys.argv[0] if sys.argv and sys.argv[0] else ""
    return os.path.basename(a0)


if _OBS:
    _PID = os.getpid()
    _PATH = os.path.join(_OBS, f"{_PID}.jsonl")
    _IN_HOOK = [False]

    def _log(ev, **kw):
        rec = dict(ev=ev, pid=_PID, t=time.time(), **kw)
        _IN_HOOK[0] = True
        try:
            fd = os.open(_PATH, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
            try:
                os.write(fd, (json.dumps(rec, default=str) + "\n").encode())
                os.fsync(fd)
            finally:
                os.close(fd)
        except OSError:
            pass
        finally:
            _IN_HOOK[0] = False

    def _is_pa(p):
        try:
            return os.path.basename(os.fsdecode(p)) == "pending_approval.json"
        except Exception:                                    # noqa: BLE001
            return False

    def _hook(event, args):
        if _IN_HOOK[0]:
            return
        try:
            if event == "socket.connect":
                addr = args[1]
                if isinstance(addr, tuple) and addr:
                    host = str(addr[0])
                    lb = host.startswith("127.") or host in ("::1", "localhost", "0.0.0.0")
                    _log("connect", addr=[str(x) for x in addr[:2]], loopback=lb)
            elif event == "subprocess.Popen":
                argv = args[1]
                argv = list(argv) if isinstance(argv, (list, tuple)) else [argv]
                _log("popen", exe=str(args[0]), argv=[str(x) for x in argv[:8]],
                     cwd=str(args[2]) if len(args) > 2 and args[2] else None)
            elif event == "open":
                path, mode, flags = (list(args) + [None, None, None])[:3]
                if path is not None and not isinstance(path, int) and _is_pa(path):
                    w = (isinstance(mode, str) and any(c in mode for c in "wax+")) or \
                        (isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT))
                    if w:
                        _log("pw_open", path=os.path.abspath(os.fsdecode(path)), mode=mode)
            elif event == "os.rename":
                if _is_pa(args[1]):
                    _log("pw_move", src=os.fsdecode(args[0]), dst=os.path.abspath(os.fsdecode(args[1])))
        except Exception:                                    # noqa: BLE001
            pass

    try:
        _pgid, _sid = os.getpgid(0), os.getsid(0)
    except OSError:
        _pgid = _sid = None
    _log("start", ppid=os.getppid(), pgid=_pgid, sid=_sid, script=_script(),
         argv=[str(x) for x in sys.argv[:40]], cwd=os.getcwd())
    sys.addaudithook(_hook)

    # ---------------------------------------------------------------- fixture controls ----
    _hold = os.environ.get("LOOPTEST_HOLD_C13_S")
    # [ITEM6 sync] hold a grade call only (--once); lane A's `--help` interface probe is not a grader
    if _hold and _script() == "chapter_13_orchestrator.py" and "--once" in sys.argv:
        once = os.environ.get("LOOPTEST_HOLD_ONCE")
        flag = os.path.join(_OBS, once) if once else None
        do = True
        if flag:
            try:
                os.close(os.open(flag, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644))
            except FileExistsError:
                do = False
        if do:
            _log("hold", seconds=float(_hold))
            time.sleep(float(_hold))
            _log("hold_end")

    # -------------------------------------------------------------------------- mutants ----
    _MUT = os.environ.get("LOOPTEST_MUTANT") or ""

    def _after_import(modname, patch):
        """Run patch(module) right after `modname` is first executed (meta-path wrapper)."""
        import importlib.abc
        import importlib.util

        class _Finder(importlib.abc.MetaPathFinder):
            def find_spec(self, name, path, target=None):
                if name != modname:
                    return None
                sys.meta_path.remove(self)
                try:
                    spec = importlib.util.find_spec(name)
                finally:
                    sys.meta_path.insert(0, self)
                if spec is None or spec.loader is None:
                    return None
                orig = spec.loader.exec_module

                def exec_module(module, _orig=orig):
                    _orig(module)
                    try:
                        patch(module)
                    except Exception as e:                   # noqa: BLE001
                        _log("mutant_error", mutant=_MUT, error=str(e)[:200])
                spec.loader.exec_module = exec_module
                return spec

        sys.meta_path.insert(0, _Finder())

    if _MUT == "M_Q3_PENDING" and _script() == "chapter_13_orchestrator.py":
        def _p(m):
            # [ITEM6 sync] the real seam is the method Chapter13TriggerManager.request_approval
            # (lane G, chapter_13_triggers.py); a module-level name is patched too if one exists
            cls = getattr(m, "Chapter13TriggerManager", None)
            orig = getattr(cls, "request_approval", None) or m.request_approval

            def request_approval(*a, **k):
                r = orig(*a, **k)
                _log("mutant_hit", mutant=_MUT)
                with open("pending_approval.json", "w") as f:
                    json.dump({"request_id": "mutant", "status": "pending",
                               "steps_to_run": [3, 5, 6]}, f)
                return r
            if cls is not None and getattr(cls, "request_approval", None) is orig:
                cls.request_approval = request_approval
            else:
                m.request_approval = request_approval
            for mod in list(sys.modules.values()):           # names already bound elsewhere
                if getattr(mod, "request_approval", None) is orig:
                    setattr(mod, "request_approval", request_approval)
        _after_import("chapter_13_triggers", _p)

    if _MUT == "M_NOFLOCK" and _script() == "watcher_agent.py":
        import fcntl
        _orig_flock = fcntl.flock

        def flock(fd, op):
            _log("mutant_hit", mutant=_MUT)
            return None
        fcntl.flock = flock

    if _MUT == "M_E43G_NOLIVE" and _script() == "watcher_agent.py":
        # [ITEM6 sync] the loop with no child-liveness check at all (journal and /proc backstop)
        def _p3(m):
            def assert_no_live_children(*a, **k):
                _log("mutant_hit", mutant=_MUT)
                return None
            m.assert_no_live_children = assert_no_live_children
        _after_import("agents.watcher_loop", _p3)

    if _MUT == "M_E41S_NOCHECK" and _script() == "watcher_agent.py":
        # [ITEM6 fix N-a] the loop never checks the Step 1 manifest's execution_set_nodes declaration
        def _p4(m):
            def require_step1_execution_set_declared(*a, **k):
                _log("mutant_hit", mutant=_MUT)
                return True
            m.require_step1_execution_set_declared = require_step1_execution_set_declared
        _after_import("agents.watcher_loop", _p4)

    if _MUT == "M_OPEN_TAIL_DROP" and _script() == "watcher_agent.py":
        def _p2(m):
            orig = m.read_ledger

            def read_ledger(path):
                out = orig(path)
                kept = [e for e in out if e[3] != m.OPEN_TAIL]
                if len(kept) != len(out):
                    _log("mutant_hit", mutant=_MUT)
                return kept
            m.read_ledger = read_ledger
        _after_import("pool_contract", _p2)

    if _MUT == "M_HIDE_PENDING" and _script() == "watcher_agent.py":
        import builtins
        _o_exists, _o_isfile, _o_open = os.path.exists, os.path.isfile, builtins.open

        def _hide(p):
            if _is_pa(p) and _o_exists(p):
                _log("mutant_hit", mutant=_MUT)
                return True
            return False

        os.path.exists = lambda p: False if _hide(p) else _o_exists(p)
        os.path.isfile = lambda p: False if _hide(p) else _o_isfile(p)

        def _open(file, *a, **k):
            if not isinstance(file, int) and _hide(file):
                raise FileNotFoundError(2, "No such file or directory", str(file))
            return _o_open(file, *a, **k)
        builtins.open = _open
        # [ITEM6 sync] lane A reads through pathlib (agents/watcher_loop.py read_json: Path.is_file)
        import pathlib
        _o_pis, _o_pex = pathlib.Path.is_file, pathlib.Path.exists
        pathlib.Path.is_file = lambda self: False if _hide(str(self)) else _o_pis(self)
        pathlib.Path.exists = lambda self, *a, **k: False if _hide(str(self)) else _o_pex(self, *a, **k)
