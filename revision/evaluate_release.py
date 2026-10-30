"""Reproduce five fitted baselines and transparent rule/envelope references."""
import argparse,json,sys,warnings
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,pandas as pd
from threadpoolctl import threadpool_limits
import evaluate_baselines as base
from revision.revision_analysis import STATUS_COMMAND,masks as maintenance_masks
from revision.evaluation_protocol import write_masks,evaluate_events,interval_rows
from scenario_library import MECHANISM_CLASS,UNOBSERVABLE_SCENARIOS

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--data-dir',type=Path,required=True);ap.add_argument('--out-dir',type=Path,required=True);a=ap.parse_args();a.out_dir.mkdir(parents=True,exist_ok=True)
 train=pd.read_csv(a.data_dir/'dcpower_train.csv');test=pd.read_csv(a.data_dir/'dcpower_test.csv');meta=json.loads((a.data_dir/'dcpower_meta.json').read_text())
 ev=meta['test_attack_log'];mm=maintenance_masks(train,meta['train_maintenance_log']);features=meta['columns']['sensors'];measure=[c for c in features if c not in STATUS_COMMAND]
 masks=write_masks(test,ev,a.out_dir/'evaluation_masks.csv')
 pd.DataFrame([dict(raw_scenario=k,mechanism_class=v,primary_included=int(k not in UNOBSERVABLE_SCENARIOS)) for k,v in MECHANISM_CLASS.items()]).to_csv(a.out_dir/'scenario_mapping.csv',index=False)
 original_eval=base.evaluate;original_thr=base.threshold_from_train;predictions={};scores={};thresholds={};last_threshold=[]
 def capture(y,p,sc,name):
  predictions[name]=p.astype(bool);thresholds[name]=last_threshold[-1];return original_eval(y,p,sc,name)
 def threshold(s,contamination=.05):
  q=original_thr(s,contamination);last_threshold.append(float(q));return q
 base.evaluate=capture;base.threshold_from_train=threshold
 X,_,Z,y,sc,_=base.load_data(str(a.data_dir))
 for f in [base.run_isolation_forest,base.run_ocsvm,base.run_lof,base.run_pca,base.run_autoencoder]:
  with warnings.catch_warnings(record=True) as ws:
   warnings.simplefilter('always');r,s=f(X,Z,y,sc)
  scores[r['model']]=s
  print(r['model'],r['f1'],[str(w.message) for w in ws],flush=True)
 predictions['Three-flag rule']=np.asarray((test.utility_degraded==1)|(test.utility_available==0)|(test.maintenance_bypass==1))
 envelopes={}
 for name,cols in [('Grid envelope (40)',features),('Grid envelope (22)',measure)]:
  lo=train.loc[mm['grid'],cols].min();hi=train.loc[mm['grid'],cols].max()
  predictions[name]=np.asarray(((test[cols]<lo)|(test[cols]>hi)).any(axis=1))
  envelopes[name]={'columns':cols,'minimum':lo.to_dict(),'maximum':hi.to_dict()}
 rows=[];per=[]
 for model,p in predictions.items():
  for variant,keep in masks.items():rows.append(dict(model=model,variant=variant,**evaluate_events(test,p,ev,keep)))
  for scenario in sorted(test.loc[test.label.eq(1),'attack_scenario'].unique()):
   events=[e for e in ev if e['scenario']==scenario];positive=test.attack_scenario.eq(scenario).to_numpy();keep=positive|test.label.eq(0).to_numpy()
   per.append(dict(model=model,scenario=scenario,primary_included=scenario not in UNOBSERVABLE_SCENARIOS,mechanism_class=MECHANISM_CLASS[scenario],**evaluate_events(test,p,events,keep)))
 pd.DataFrame(rows).to_csv(a.out_dir/'metrics.csv',index=False);pd.DataFrame(per).to_csv(a.out_dir/'per_scenario.csv',index=False)
 np.savez_compressed(a.out_dir/'predictions.npz',**predictions);np.savez_compressed(a.out_dir/'scores.npz',**scores)
 config={'thresholds':thresholds,'grid_calibration_rows':int(mm['grid'].sum()),'float_dtype':'float32 (fitted models); CSV float64 (envelopes)','envelope_boundary':'strictly below minimum or above maximum in any selected channel','envelopes':envelopes,'fitting':'StandardScaler fits full normal training. IForest/PCA/MLP fit all training; SVM/LOF deterministic RandomState(42) subsamples 10000/20000. Model thresholds are 95th-percentile fitting scores; strict >.','threads':2,'detector_seed':42,'point_adjustment':'Credit only positive rows inside a metadata event if at least one included positive row is flagged; never use the first subsequent normal row.'}
 (a.out_dir/'evaluation_configuration.json').write_text(json.dumps(config,indent=2))
 print('COMPLETE',flush=True)
if __name__=='__main__':
 with threadpool_limits(limits=2):main()
