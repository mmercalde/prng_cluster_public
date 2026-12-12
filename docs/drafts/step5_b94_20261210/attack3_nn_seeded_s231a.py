"""[s231a attack 3] Compare off, neural_net, with the worker seeded (same line added for both codes): main, package, main, package.
usage: python attack3_nn_seeded_s231a.py <repo> <new out dir>; the main code file is read from /tmp/s231a/mpo_main.py (git show HEAD:...)."""
import sys,hashlib,json,re,os
sys.path[:0]=[sys.argv[1], sys.argv[1]+'/tests']
from pathlib import Path
import test_ch14_diag_land_defaults as L
R=Path(sys.argv[1]); out=Path(sys.argv[2]); out.mkdir(parents=True)
s5,lot=L.make_fixture(out); SRC={f:(R/f).read_bytes() for f in L.CODE_FILES}
w=SRC['train_single_trial.py'].decode()
m=re.search(r'^import ', w, re.M).start()
SRC['train_single_trial.py']=(w[:m]+'import torch as _t, random as _r, numpy as _n; _t.manual_seed(7); _t.set_num_threads(1); _r.seed(7); _n.random.seed(7)\n'+w[m:]).encode()
K='meta_prediction_optimizer_anti_overfit.py'
for i,(t,c) in enumerate([('main','/tmp/s231a/mpo_main.py'),('package',str(R/K))]*2):
    run=L.run_step5({**SRC,K:Path(c).read_bytes()}, out/f'n{i}_{t}', s5, lot, 'neural_net', [])
    d=run['dir']; import torch
    ck=torch.load(d/'models/reinforcement/best_model.pth',map_location='cpu',weights_only=False)
    sd=ck.get('state_dict') or ck.get('model_state_dict') or ck
    h=hashlib.sha256(b''.join(v.numpy().tobytes() for k,v in sorted(sd.items()) if hasattr(v,'numpy'))).hexdigest()[:10]
    s=json.loads((d/'models/reinforcement/best_model.meta.json').read_text())
    print(i,t,run['rc'],'weights',h,'r2',s.get('training_metrics',{}).get('r2'),flush=True)
