import sys,os,json,shutil,logging,hashlib; sys.path.insert(0,sys.argv[1]); from pathlib import Path
src=next(Path("/tmp/s272a/real_full/tree/models/reinforcement/compare_models").glob("S88*"))/"xgboost"
import prediction_generator as PG
PG.SurvivorScorer=lambda *a,**k: object(); logging.disable(50)
PG.load_model_from_sidecar=lambda *a,**k:(object(),None)
for case in ("untouched","late file, identity","late file, no identity"):
    d=Path("/tmp/s272a/s6")/case.replace(" ","_").replace(",",""); shutil.rmtree(d,ignore_errors=True); r=d/"models/reinforcement"; r.mkdir(parents=True); os.chdir(d)
    s=json.loads((src/"best_model.meta.json").read_text()); s.setdefault("signal_quality",{})["prediction_allowed"]=True
    shutil.copy(src/"best_model.json", r/"best_model.json")
    if "late" in case: (r/"best_model.json").write_bytes((src/"best_model.json").read_bytes()+b" ")  # another run's bytes
    if "no identity" in case: s.pop("step5_identity")
    (r/"best_model.meta.json").write_text(json.dumps(s))
    try: g=PG.PredictionGenerator(PG.PredictionConfig(models_dir=str(r)),logging.getLogger("x")); out="LOADS "+g.model_meta["model_type"]
    except BaseException as e: out=f"REFUSES {type(e).__name__}: {e}"[:130]
    print(case,"->",out)
