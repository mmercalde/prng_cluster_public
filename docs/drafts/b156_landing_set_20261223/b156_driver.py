"""Run one B156 suite using a scratch folder inside run2.sh’s job TMPDIR."""
import os
from pathlib import Path
import sys
import unittest
mode, f = sys.argv[1], Path(sys.argv[2]).resolve()
root = Path(os.environ["TMPDIR"]).resolve() / "b156-scratch"
root.mkdir(parents=True, exist_ok=True)
for key in [k for k in os.environ if k.startswith("B156_")]:
    del os.environ[key]
sys.path.insert(0, str(f.parent))
import test_b156_proof_lane as shipped
shipped.SCRATCH_ROOT = root
shipped.SCRATCH = root / "shipped"
if mode == "unittest":
    suite = unittest.defaultTestLoader.loadTestsFromModule(shipped)
    sys.exit(not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful())
import pytest
ini = root / "pytest.ini"
ini.write_text("[pytest]\n")
sys.exit(pytest.main(["-v", "-rxXfE", "-p", "no:cacheprovider", "-c", str(ini), f"--rootdir={f.parents[1]}",
                      "--tb=short", f"--basetemp={root / 'pt'}", str(f)]))
