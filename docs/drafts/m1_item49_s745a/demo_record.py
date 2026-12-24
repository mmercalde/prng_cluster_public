"""s745a: what the applied-values record (N1) lists for Step 6 on the loop route. argv: <tree> <argv.json>."""
import json, sys, types
from pathlib import Path
tree = Path(sys.argv[1]).resolve(); sys.path.insert(0, str(tree)); sys.dont_write_bytecode = True
import agents.watcher_applied_record as R
man = json.loads((tree/"agent_manifests/prediction.json").read_text()); d = man["default_params"]
cmd = json.loads(Path(sys.argv[2]).read_text())["loop_route"]
caller = {"survivor_source": "scored", "survivors_scored": "/made_up/ck/survivors_with_scores.json"}
rec = types.SimpleNamespace(_prev={}, param_sources={k: "loop_context" for k in caller}, param_source_refs={}, _item=R.AppliedRecorder._item) \
    if hasattr(R, "AppliedRecorder") else None
cls = next(c for c in vars(R).values() if isinstance(c, type) and hasattr(c, "_resolve"))
rec = types.SimpleNamespace(_prev={}, param_sources={k: "loop_context" for k in caller}, param_source_refs={}, _item=cls._item)
ctx = types.SimpleNamespace(cycle_id="made-up", step=6, offers=[], llm_incomplete=False)
for i in cls._resolve(rec, ctx, d, {**d, **caller}, caller, cmd, man, {}):
    print("  row:", i["key"], "| source", i["source"], "| value", i["value"], "| default", i["default"], "|", i["disp"])
