"""s745a: builds (never launches) WATCHER's Step 6 command. argv: <tree> <out.json>. Made-up files only."""
import json, os, subprocess, sys, types
from pathlib import Path
tree, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
sys.path.insert(0, str(tree)); sys.dont_write_bytecode = True
work = Path(os.getcwd()).resolve()            # an empty made-up folder
import agents.watcher_agent as WA, agents.watcher_loop as WL
assert Path(WA.__file__).resolve().is_relative_to(tree)
WA._P05_DATASET_PARAM_KEYS = ()               # never read the dataset pointer
def build(params, loop=None):
    w = WA.WatcherAgent.__new__(WA.WatcherAgent)
    w.config = WA.WatcherConfig(manifests_dir=str(tree/"agent_manifests"), use_llm=False, force_steps={6})
    got = {}
    w._ensure_execution_set = lambda p=None: None
    w._run_preflight_check = lambda s: (True, "")
    w._run_post_step_cleanup = lambda s: None
    w._find_results = lambda s: None
    def stream(cmd, step, t):                 # records the command, starts nothing
        got["cmd"] = list(cmd); return subprocess.CompletedProcess(cmd, 0, "", "")
    w._run_step_streaming = stream
    kw = {} if loop is None else {"_loop": loop}
    w.run_step(6, params if params is None else dict(params), **kw)
    return got["cmd"]
ctx = {"training_checkpoint": {"scored": {"path": "/made_up/ck/survivors_with_scores.json"},
                               "sidecar": {"path": "/made_up/ck/models/best_model.meta.json"}},
       "dataset": {"path": "/made_up/hist.json"}, "stream": {"sealed_ledger": "/made_up/led.jsonl"},
       "target_draw": {"date": "2001-01-02", "session": "midday"}, "seal_k": [20],
       "histories": {"mode": "pinned", "train": {"path": "/made_up/train.json"},
                     "holdout": {"path": "/made_up/hold.json"}}}
lp = WL.LoopRunner._params(types.SimpleNamespace(ws=types.SimpleNamespace(marker={})), ctx)
hook = WL.StepHook(WL.ChildJournal(str(work/"children.jsonl")))
res = {"pipeline_route_no_params": build(None),
       "pipeline_route_unrelated_params": build({"trials": 5, "window_size": 8}),
       "loop_route": build(lp, hook),
       "hand_other_scored_file": build({"survivors_scored": "/made_up/other.json"}),
       "hand_intersection_only": build({"survivor_source": "intersection"}),
       "hand_intersection_and_scored_null": build({"survivor_source": "intersection", "survivors_scored": None}),
       "hand_intersection_and_scored_empty": build({"survivor_source": "intersection", "survivors_scored": ""})}
out.write_text(json.dumps(res, indent=1))
