import json,math,glob,os
b=os.path.expanduser('~/tfm_offzeus_20261226/')
K='residue_1000_match_rate lane_agreement_8 lane_agreement_125 lane_consistency residue_1000_coherence residue_8_coherence residue_125_coherence temporal_stability_mean'.split()
for p in sorted(glob.glob(b+'practice_*/**/survivors_with_scores.json',recursive=True)):
  r=json.load(open(p)); h=[x.get('holdout_features') or {} for x in r]
  print(p[len(b):][-95:],len(r),'holdout draws',sorted({f.get('total_predictions') for f in h},key=str),'no dict',sum(not f for f in h),'missing',{k:sum(k not in f for f in h) for k in K if any(k not in f for f in h)},'nonfinite',sum(not math.isfinite(f[k]) for f in h for k in K if k in f),'q',min(x['holdout_quality'] for x in r),max(x['holdout_quality'] for x in r),'temporal 0:',sum(f.get('temporal_stability_mean')==0 for f in h))
for p in sorted(glob.glob(b+'practice_second/**/loop_workspace.json',recursive=True)+glob.glob(b+'practice_second/**/spec*.json',recursive=True))[:8]:
  d=json.load(open(p)); print(p[len(b):], d.get('practice') or d.get('calendar'))
for p in sorted(glob.glob(b+'practice_second/**/watcher_policies.json',recursive=True))[:3]: print(p[len(b):],json.load(open(p)).get('retrain_swap'))
