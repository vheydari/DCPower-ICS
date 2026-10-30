"""Explicit timestamp-based evaluation subsets; raw rows and labels are never changed."""
import numpy as np
import pandas as pd
from scenario_library import MECHANISM_CLASS,UNOBSERVABLE_SCENARIOS

VARIANTS=('all_scenarios','primary_observable','all_recovery_masked','primary_recovery_masked')

def interval_rows(t,event):
 return (t>=event['start_s']) & (t<event['start_s']+event['duration_s'])

def evaluation_masks(test,events,recovery_seconds=60):
 t=test.timestamp.to_numpy();y=test.label.to_numpy();observable=np.ones(len(test),dtype=bool)
 recovery=np.zeros(len(test),dtype=bool)
 for event in events:
  em=interval_rows(t,event)
  if event['scenario'] in UNOBSERVABLE_SCENARIOS:observable[em & (y==1)]=False
  end=event['start_s']+event['duration_s']
  recovery |= (t>=end)&(t<end+recovery_seconds)&(y==0)
 return {'all_scenarios':np.ones(len(test),bool),'primary_observable':observable,
         'all_recovery_masked':~recovery,'primary_recovery_masked':observable&~recovery}

def confusion(y,p):
 y=np.asarray(y,bool);p=np.asarray(p,bool)
 tp=int((y&p).sum());fp=int((~y&p).sum());fn=int((y&~p).sum());tn=int((~y&~p).sum())
 return dict(tp=tp,fp=fp,fn=fn,tn=tn,precision=tp/(tp+fp) if tp+fp else 0.,recall=tp/(tp+fn) if tp+fn else 0.,f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.)

def evaluate_events(test,pred,events,keep):
 t=test.timestamp.to_numpy();y=test.label.to_numpy().astype(bool);pred=np.asarray(pred,bool);keep=np.asarray(keep,bool)
 adjusted=pred.copy();detected=total=0
 for e in events:
  em=interval_rows(t,e)&y&keep
  if em.any():
   total+=1
   if pred[em].any():detected+=1;adjusted[em]=True
 point=confusion(y[keep],pred[keep]);pa=confusion(y[keep],adjusted[keep])
 return {**point,'pa_precision':pa['precision'],'pa_recall':pa['recall'],'pa_f1':pa['f1'],
         'pa_tp':pa['tp'],'pa_fp':pa['fp'],'pa_fn':pa['fn'],'pa_tn':pa['tn'],
         'windows_detected':detected,'windows_total':total,'segment_recall':detected/total if total else 0.,
         'rows':int(keep.sum()),'positive_rows':int(y[keep].sum()),'negative_rows':int((~y[keep]).sum()),
         'positive_fraction':float(y[keep].mean()),'excluded_rows':int((~keep).sum())}

def write_masks(test,events,path):
 masks=evaluation_masks(test,events)
 d=pd.DataFrame({'source_row':np.arange(len(test)),'timestamp':test.timestamp,'label':test.label,
                 'attack_scenario':test.attack_scenario,'mechanism_class':test.attack_scenario.map(MECHANISM_CLASS).fillna('Normal')})
 for k,v in masks.items():d[k]=v.astype(int)
 d['recovery_60s_normal']=(~masks['all_recovery_masked']).astype(int);d.to_csv(path,index=False)
 return masks
