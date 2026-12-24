"""F2 taken out at the settings: 1e10 is refused before any fetch. Shows what each test of the pair says, with its message."""
from lib import *
d = copy(); m = d/"utils/scraper_fetch_transport.py"; s = m.read_text()
m.write_text(s + "\n_old_init = FetchRun.__init__\ndef _init(self, settings, *a, **k):\n    if settings.request_deadline_seconds > threading.TIMEOUT_MAX:\n        raise FetchConfigError('INVALID_NUMBER')\n    _old_init(self, settings, *a, **k)\nFetchRun.__init__ = _init\n")
for t in ("still_connects", "pin_three_failed_attempts"):
    rc, o, e = run(d, f"TestG1LookupGuards.test_huge_but_valid_deadline_{t}", file="s565a", env={"FT_TRANSPORT_PATH": str(m)})
    print(t, "rc", rc, "|", " / ".join(e.splitlines()[-9:]))
