"""Independent arithmetic/window audit of saved predictions and maintenance scores.
Does not call the evaluator's mask, confusion, event or point-adjust functions.
"""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,pandas as pd
from sklearn.metrics import confusion_matrix,precision_score,recall_score,f1_score
import generate_dataset

def verify(data_dir,result_dir):
 d=pd.read_csv(data_dir/'dcpower_test.csv');meta=json.load(open(data_dir/'dcpower_meta.json'));t=d.timestamp.to_numpy();y=d.label.to_numpy();pfile=np.load(result_dir/'predictions.npz');m=pd.read_csv(result_dir/'metrics.csv');stored=pd.read_csv(result_dir/'evaluation_masks.csv')
 included=d.attack_scenario.ne('FALSE_HEALTHY_SUBSYSTEM').to_numpy();rec=np.zeros(len(d),bool)
 for e in meta['test_attack_log']:
  end=e['start_s']+e['duration_s'];positions=np.flatnonzero((t>=end)&(t<end+60))
  rec[positions[y[positions]==0]]=True
 variants={'all_scenarios':np.ones(len(d),bool),'primary_observable':included,'all_recovery_masked':~rec,'primary_recovery_masked':included&~rec}
 for k,v in variants.items():assert np.array_equal(stored[k].to_numpy().astype(bool),v)
 # Independently derive contiguous positive events from raw rows, then check metadata.
 starts=np.flatnonzero((y==1)&np.r_[True,y[:-1]==0]);ends=np.flatnonzero((y==1)&np.r_[y[1:]==0,True])+1
 assert len(starts)==len(meta['test_attack_log'])
 for a,b,e in zip(starts,ends,meta['test_attack_log']):assert t[a]==e['start_s'] and b-a==e['duration_s']
 count=0
 for _,r in m.iterrows():
  p=pfile[r.model].astype(int);keep=variants[r.variant];tn,fp,fn,tp=confusion_matrix(y[keep],p[keep],labels=[0,1]).ravel()
  for k,v in [('tn',tn),('fp',fp),('fn',fn),('tp',tp)]:assert r[k]==v
  for k,fnc in [('precision',precision_score),('recall',recall_score),('f1',f1_score)]:assert abs(r[k]-fnc(y[keep],p[keep],zero_division=0))<1e-12
  adj=p.copy();total=detected=0
  for a,b in zip(starts,ends):
   idx=np.arange(a,b)[keep[a:b]]
   if len(idx):
    total+=1
    if p[idx].any():detected+=1;adj[idx]=1
  assert (r.windows_total,r.windows_detected)==(total,detected)
  assert abs(r.segment_recall-detected/total)<1e-12
  for k,fnc in [('pa_precision',precision_score),('pa_recall',recall_score),('pa_f1',f1_score)]:assert abs(r[k]-fnc(y[keep],adj[keep],zero_division=0))<1e-12
  assert r.rows==keep.sum() and r.positive_rows==y[keep].sum() and r.negative_rows==(y[keep]==0).sum()
  count+=1
 ma=result_dir/'maintenance';far=pd.read_csv(ma/'maintenance_ablation.csv');scores=np.load(ma/'maintenance_scores.npz');seed_logs=json.load(open(ma/'seed_event_logs.json'));farchecks=0
 for seed in [42,123,777]:
  if seed==42:tr=pd.read_csv(data_dir/'dcpower_train.csv');events=meta['train_maintenance_log']
  else:rows,events=generate_dataset.generate_train(24,1.,seed,verbose=False);tr=pd.DataFrame(rows)
  assert events==seed_logs[str(seed)];groups={}
  for kind in ['generator_test','ups_bypass','brief_utility_outage']:
   indices=set()
   for e in events:
    if e['type']==kind:indices.update(range(int(e['start_s']),min(len(tr),int(e['start_s']+e['duration_s']))))
   groups[kind]=np.array([i in indices for i in range(len(tr))])
  groups['maintenance']=np.logical_or.reduce(list(groups.values()))
  g=(tr.utility_available.eq(1)&tr.utility_degraded.eq(0)&tr.GEN1_cmd.eq(0)&tr.GEN2_cmd.eq(0)&tr.GEN1_P.lt(5)&tr.GEN2_P.lt(5)&tr.UPS_bypass.eq(0)&tr.load_shed_stage.eq(0)&tr.maintenance_bypass.eq(0)).to_numpy()&~groups['maintenance'];groups['grid']=g
  for _,r in far[far.data_seed.eq(seed)].iterrows():
   s=scores[f'{seed}__{r.features}__{r.detector}'];cal=g if r.calibration=='grid' else np.ones(len(tr),bool);threshold=np.quantile(s[cal],.95);subset=groups[r.condition]
   flagged=int(np.count_nonzero(s[subset]>threshold));assert flagged==r.flagged and subset.sum()==r.rows
   assert abs(100*flagged/r.rows-r.far_pct)<1e-10;assert np.isclose(threshold,r.threshold,rtol=1e-12,atol=1e-14);farchecks+=1
 report={'aggregate_variants_independently_checked':count,'maintenance_rows_independently_checked':farchecks,'normal_recovery_rows':int(rec.sum()),'excluded_unobservable_rows':int((~included).sum()),'fault_windows':len(starts),'status':'PASS'}
 (result_dir/'independent_verification.json').write_text(json.dumps(report,indent=2));return report
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--data-dir',type=Path,required=True);p.add_argument('--result-dir',type=Path,required=True);a=p.parse_args();print(json.dumps(verify(a.data_dir,a.result_dir),indent=2))
