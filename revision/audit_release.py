"""Integrity, provenance and old/new numerical comparison for a generated release."""
import argparse,json,hashlib,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,pandas as pd
from revision.revision_analysis import audit,masks
from revision.evaluation_protocol import interval_rows

def main():
 p=argparse.ArgumentParser();p.add_argument('--data-dir',type=Path,required=True);p.add_argument('--out-dir',type=Path,required=True);p.add_argument('--baseline-dir',type=Path);a=p.parse_args();a.out_dir.mkdir(parents=True,exist_ok=True)
 meta=json.loads((a.data_dir/'dcpower_meta.json').read_text());ds={k:pd.read_csv(a.data_dir/f'dcpower_{k}.csv') for k in ['train','test']};cols=meta['columns']['sensors'];checks=[]
 for split,d in ds.items():
  assert len(d)==86400 and len(cols)==40 and len(d.columns)==43
  assert not d.isna().any().any() and np.isfinite(d.select_dtypes('number')).all().all()
  assert np.array_equal(d.timestamp.to_numpy(),np.arange(len(d)))
  assert set(d.label.unique())<= {0,1}
  checks.append(split+': dimensions, finite values, regular timestamps, binary labels')
 test=ds['test'];coverage=np.zeros(len(test),int)
 for e in meta['test_attack_log']:
  m=interval_rows(test.timestamp.to_numpy(),e);coverage+=m
  assert m.sum()==e['duration_s'];assert test.loc[m,'label'].eq(1).all();assert test.loc[m,'attack_scenario'].eq(e['scenario']).all()
 assert np.array_equal(coverage,test.label.to_numpy());assert ds['train'].label.eq(0).all()
 for name,h in meta['source_sha256'].items():assert hashlib.sha256((Path(__file__).resolve().parents[1]/name).read_bytes()).hexdigest()==h
 tr=ds['train'];mm=masks(tr,meta['train_maintenance_log']);transfers=[]
 for e in meta['train_maintenance_log']:
  if e['type'] not in ['generator_test','brief_utility_outage']:continue
  start=int(e['start_s']);end=min(int(start+e['duration_s']),len(tr));x=tr.iloc[start:end]
  assert x.iloc[:8].PCC_breaker.eq(1).all();assert x.iloc[8:].PCC_breaker.eq(0).all()
  assert x.iloc[8:].PCC_breaker_cmd.eq(0).all();assert x.iloc[8:].GEN1_breaker.eq(1).all();assert x.iloc[8:].GEN2_breaker.eq(1).all()
  if end<len(tr):assert tr.iloc[end].PCC_breaker==1
  transfers.append(dict(type=e['type'],start_s=start,duration_s=e['duration_s'],first_open_offset_s=8,completed_transfer_rows=len(x)-8))
 report=audit(tr,test,meta);report['checks']=checks+['event-label agreement','source SHA-256 agreement','all completed maintenance transfer states'];report['grid_rows']=int(mm['grid'].sum());report['shed_rows']=int((tr.load_shed_stage>0).sum());report['transfer_events']=transfers
 report['catalogue_groups']=pd.Series([v['group'] for v in meta['scenario_catalogue'].values()]).value_counts().to_dict()
 report['mean_shift_over_2sigma']=[c for c in cols if abs((test.loc[test.label.eq(0),c].mean()-tr[c].mean())/max(tr[c].std(),1e-12))>2]
 if a.baseline_dir:
  oldmeta=json.loads((a.baseline_dir/'dcpower_meta.json').read_text());assert oldmeta['test_attack_log']==meta['test_attack_log']
  converted=[{**e,'type':'brief_utility_outage' if e['type']=='load_shed_test' else e['type']} for e in oldmeta['train_maintenance_log']];assert converted==meta['train_maintenance_log']
  diffs={};bits={}
  for split,d in ds.items():
   old=pd.read_csv(a.baseline_dir/f'dcpower_{split}.csv');assert list(old.columns)==list(d.columns)
   changed=old[cols].to_numpy()!=d[cols].to_numpy();bits[split]=changed;summary={}
   for j,c in enumerate(cols):
    idx=np.flatnonzero(changed[:,j]);summary[c]={'changed_rows':len(idx),'max_absolute_change':float((old[c]-d[c]).abs().max()),'first_changed_row':int(idx[0]) if len(idx) else None,'last_changed_row':int(idx[-1]) if len(idx) else None}
   assert old[['timestamp','label','attack_scenario']].equals(d[['timestamp','label','attack_scenario']])
   diffs[split]={'rows_with_any_change':int(changed.any(axis=1).sum()),'columns':summary,'csv_byte_identical':(a.baseline_dir/f'dcpower_{split}.csv').read_bytes()==(a.data_dir/f'dcpower_{split}.csv').read_bytes()}
  assert diffs['test']['csv_byte_identical']
  report['old_new']=diffs;np.savez_compressed(a.out_dir/'changed_numeric_cells.npz',**bits)
 (a.out_dir/'dataset_audit.json').write_text(json.dumps(report,indent=2))
 print('Integrity gate passed; grid rows',report['grid_rows'],'completed maintenance transfers',len(transfers),flush=True)
if __name__=='__main__':main()
