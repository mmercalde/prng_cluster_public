"""s745a: runs prediction_generator.py on made-up rows with the argv demo_argv.py built.
argv: <tree> <argv.json> <empty work dir>. The model is a hand-written one-split tree: nothing is trained."""
import json, os, random, subprocess, sys, hashlib
from pathlib import Path
tree, argvs, work = Path(sys.argv[1]).resolve(), json.loads(Path(sys.argv[2]).read_text()), Path(sys.argv[3])
work.mkdir(parents=True); r = random.Random(745)
names = ["f_a", "f_b"]
rows = [{"seed": s, "score": .1, "features": {"f_a": r.random(), "f_b": r.random(), "skip_min": 0}}
        for s in r.sample(range(1, 2**31), 60)]
(work/"survivors_with_scores.json").write_text(json.dumps(rows))
hist = [{"date": f"2001-{1+i//28:02d}-{1+i%28:02d}", "session": "midday", "draw": r.randrange(1000)} for i in range(100)]
(work/"daily3.json").write_text(json.dumps(hist))          # made up; WATCHER would pass the pointer's file
for n in ("forward", "reverse"):                           # what window_optimizer_integration_final.py:4594-4602 writes
    (work/f"{n}_survivors.json").write_text(json.dumps({"survivor_count": 60, "note": "Full survivors omitted"}))
md = work/"models/reinforcement"; md.mkdir(parents=True)
tree_txt = """Tree=0
num_leaves=2
num_cat=0
split_feature=0
split_gain=1
threshold=0.5
decision_type=2
left_child=-1
right_child=-2
leaf_value=0.1 0.9
leaf_weight=30 30
leaf_count=30 30
internal_value=0.5
internal_weight=60
internal_count=60
is_linear=0
shrinkage=1


"""
(md/"best_model.txt").write_text("tree\nversion=v4\nnum_class=1\nnum_tree_per_iteration=1\nlabel_index=0\n"
  "max_feature_idx=1\nobjective=regression\nfeature_names=f_a f_b\nfeature_infos=[0:1] [0:1]\n"
  f"tree_sizes={len(tree_txt)}\n\n" + tree_txt + "end of trees\n\nfeature_importances:\nf_a=1\n\nparameters:\nend of parameters\n\npandas_categorical:null\n")
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
def side(**dc):
    base = {"holdout_window": {"end_draw": 100}, "training_input": {"schema": SCHEMA, "rows": 60,
            "file_sha256": sha(work/"survivors_with_scores.json")}}
    base.update(dc)
    (md/"best_model.meta.json").write_text(json.dumps({"schema_version": "3.4.0", "model_type": "lightgbm",
      "checkpoint_path": "models/reinforcement/best_model.txt", "checkpoint_format": "txt",
      "feature_schema": {"feature_names": names, "feature_count": 2},
      "signal_quality": {"prediction_allowed": True, "signal_status": "ok"}, "data_context": base,
      "agent_metadata": {"run_id": "made_up"}}))
sys.path.insert(0, str(tree)); sys.dont_write_bytecode = True
from utils.training_input import SCHEMA
side()
def go(tag, cmd):
    pred = work/"predictions/next_draw_prediction.json"
    if pred.exists(): pred.unlink()
    cmd = [sys.executable, str(tree/cmd[1])] + cmd[2:]
    p = subprocess.run(cmd, cwd=work, capture_output=True, text=True, timeout=300,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(tree)))
    n = len(json.loads(pred.read_text()).get("predictions", [])) if pred.exists() else None
    print(f"## {tag}: exit {p.returncode}; prediction file {'written, %s predictions' % n if n is not None else 'NOT written'}")
    lines = [l for l in (p.stderr + p.stdout).splitlines() if any(x in l for x in ("REFUSED", "rror", "Survivor source", "Pool generated"))]
    print("   " + "\n   ".join(l[:330] for l in lines[-4:]))
for k in argvs:
    if k in ("loop_route", "hand_other_scored_file"): continue
    go(k, argvs[k])
p = argvs["pipeline_route_no_params"]
side(training_input={"schema": SCHEMA, "rows": 60, "file_sha256": "0"*64}); go("no_params, model trained on another scored file", p)
side(holdout_window={"end_draw": 101}); go("no_params, model labels end after the history", p)
side(); (work/"survivors_with_scores.json").unlink(); go("no_params, scored file missing", p)
