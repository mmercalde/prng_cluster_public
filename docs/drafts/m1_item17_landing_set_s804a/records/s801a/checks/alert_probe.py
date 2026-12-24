"""Item 45's own alert, reached through the loop's _halted: does it pass the loop's last check?
Usage: python -B alert_probe.py <tree>. Made-up files in a temporary folder; the alert program is not started."""
import logging, os, sys, types
from unittest import mock
sys.path[:0] = [sys.argv[1], sys.argv[1] + "/tests"]
import test_b140_loop_staged_name as T
from agents.safety import kill_switch as KS
s = T.Stream(T.WL); lines, sent, logged = [], [], []
h = logging.Handler(); h.emit = lambda r: logged.append(r.getMessage()); KS.logger.addHandler(h); KS.logger.propagate = False
old = s.root / "old_halt"; old.write_text(f"Escalated at step 3: File validation failed: ['{s.cand['filename']}: File missing']")
r = s.runner(out=lines.append); r.watcher.config = types.SimpleNamespace(halt_file=str(s.root / "halt"))
with mock.patch.dict(os.environ, {KS.HALT_PATH_SETTING: str(s.root / "halt"), "TFM_WATCHER_HALT_LEGACY": "off"}), \
        mock.patch.object(KS, "LEGACY_HALT_PATH", str(old)), mock.patch.object(KS, "VOLATILE_ROOTS", ()), \
        mock.patch.object(KS.subprocess, "Popen", side_effect=lambda a, **k: sent.append(a[1])):
    assert r._halted()
name = s.cand["version_id"]
print("loop's own line shows the staged name:", any(name in x for x in lines))
print("kill switch's log line shows it:", any(name in x for x in logged))
print("text handed to cluster_notify.sh shows it:", any(name in x for x in sent))
s.close()
