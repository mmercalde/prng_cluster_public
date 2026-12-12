import importlib.util, sys, os
P=os.environ["S272_REPO"]+"/docs/drafts/step5_b94_20261210/mutate_s253a.py"
sp=importlib.util.spec_from_file_location("m253",P); A=importlib.util.module_from_spec(sp); sys.argv=[P,"/tmp/s272a/mut"]; sp.loader.exec_module(A)
s=A.SRC; P12,P16=A.P12,A.P16
RM="    try:\n        os.remove(path)\n        return True\n    except FileNotFoundError:\n"
M={"control (no mutation)":[],
"Y1 _b94_remove swallows every OSError":[(RM,RM.replace("FileNotFoundError","OSError"))],
"Y2 _b94_there: permission error answers no":[(A.THERE,A.THERE.replace("FileNotFoundError","(FileNotFoundError, PermissionError)"))],
"Y3 _b94_there uses lstat":[(A.THERE,A.THERE.replace("os.stat","os.lstat"))],
"Y4 kept copy stays the baseline's":[(P12+"_r19_kept = _b94_side\n","")],
"Y5 pre-child clear removes without the archive check":[(A.FIRST,A.FIRST.replace(A.CLEAR,"_b94_remove(_r19_canon)\n"))],
"Y6 no winner, no baseline: the clear is dropped":[(P12+"else:\n"+P16+A.CLEAR,P12+"else:\n"+P16+"pass\n")],
"Y7 no winner: baseline looked up again with exists":[(P12+'if _b94_base["best_model.meta.json"]:\n',P12+'if os.path.exists(os.path.join(baseline_backup, "best_model.meta.json")):\n')],
"Y8 refusal: baseline looked up again with exists":[("if not _b94_base[fn]:","if not os.path.exists(_b):")],
"Y9 rollback: had looked up again with exists":[("if _b94_had[fn]:","if os.path.exists(_b):")],
"Y10 rollback: canonical look-up with exists":[("if not (_b94_there(_c) and","if not (os.path.exists(_c) and")],
"Y11 failed child's leftovers looked up with exists":[("                    if _b94_there(src):","                    if os.path.exists(src):")],
"Y12 broken-link reason dropped":[('"sidecar is a broken symlink" if os.path.islink(path) else ','')],
"Y13 baseline sha taken from the canonical file at the end":[("_b94_publish_sidecar(os.path.join(baseline_backup, \"best_model.meta.json\"), _r19_canon, _b94_base_sha)","_b94_publish_sidecar(os.path.join(baseline_backup, \"best_model.meta.json\"), _r19_canon, _r19_sha256(os.path.join(baseline_backup, \"best_model.meta.json\")))")],
"Y14 recorded sha is of a second read":[("return raw, hashlib.sha256(raw).hexdigest(), None","return raw, _r19_sha256(path), None")],
"Y15 stray check only when the child succeeded":[(P16+"os.replace(_r19_canon, _b94_stray)\n",P16+"if rc != 0: raise FileNotFoundError\n"+P16+"os.replace(_r19_canon, _b94_stray)\n")],
"Y16 stray check only when the child failed":[(P16+"os.replace(_r19_canon, _b94_stray)\n",P16+"if rc == 0: raise FileNotFoundError\n"+P16+"os.replace(_r19_canon, _b94_stray)\n")],
"Y17 the canonical model file is not archived for a successful child's other formats":[("produced[fn] = _s88_copy_if_exists(src, dst)","produced[fn] = fn == {'neural_net':'best_model.pth','lightgbm':'best_model.txt','xgboost':'best_model.json','catboost':'best_model.cbm'}[m] and _s88_copy_if_exists(src, dst)")],
}
bad=0
for i,kv in enumerate(M.items()):
    for a,b in kv[1]:
        if s.count(a)!=1: print("ANCHOR",kv[0],s.count(a)); break
    else:
        print(A.one((100+i,kv))[1],flush=True)
