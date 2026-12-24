"""s745a: (1) WATCHER's own check when the scored file is missing; (2) the loop-workspace maker's fragment merge
on a made-up copy of the manifest. argv: <tree> <empty work dir>."""
import json, os, shutil, sys, importlib.util
from pathlib import Path
tree, work = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(); work.mkdir(parents=True)
sys.path.insert(0, str(tree)); sys.dont_write_bytecode = True; os.chdir(work)
import agents.watcher_agent as WA
shutil.copytree(tree/"agent_manifests", work/"agent_manifests"); (work/"models/reinforcement").mkdir(parents=True)
for n in ("models/reinforcement/best_model.meta.json", "forward_survivors.json", "optimal_window_config.json"):
    (work/n).write_text("{}")
WA.REPO_ROOT = str(work)
print("(1) check_output_freshness(6), scored file missing:", WA.check_output_freshness(6))
s = importlib.util.spec_from_file_location("mlw", tree/"scripts/make_loop_workspace.py")
m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
frag = json.loads((tree/"docs/drafts/item6_v1/manifest_fragments/prediction.default_params.json").read_text())
try:
    d = []; m._merge_default_params(str(work), str(work/frag["manifest"]), frag["add_keys_null"], d, "demo")
    print("(2) make_loop_workspace fragment merge: accepted, keys added", [x["keys_added"] for x in d])
except m.Refused as e:
    print("(2) make_loop_workspace fragment merge: REFUSED:", str(e).replace(str(work), "<work>"))
