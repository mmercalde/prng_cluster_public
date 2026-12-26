"""s871a: every made-up stream repository gets the committed configs/release_wait.json (item 24, shipped ON)."""
import json, shutil, sys
from pathlib import Path
import pytest
TREE = Path.cwd()

@pytest.fixture(autouse=True)
def _i24_on(monkeypatch):
    import test_stage_release_u3 as u3
    old = u3.World.__init__
    def init(self, *a, **k):
        old(self, *a, **k)
        shutil.copyfile(TREE / "configs/release_wait.json", self.repo / "configs/release_wait.json")
        assert json.loads((self.repo / "configs/release_wait.json").read_text())["enabled"] is True
    monkeypatch.setattr(u3.World, "__init__", init)
    yield
