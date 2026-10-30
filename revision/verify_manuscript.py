"""Check manuscript result tables and dynamic numeric statements against artifacts."""
import argparse,json,re
from pathlib import Path
import numpy as np,pandas as pd

def bare(x):return x.replace('\\rev','').replace('{','').replace('}','').replace('\\allowbreak','').replace('\\,','').replace('\\%','%')
def table(s,label):
 i=s.index('\\label{'+label+'}');a=s.rfind('\\begin{table}',0,i);b=s.index('\\end{table}',i);t=s[a:b];body=t[t.index('\\midrule')+8:t.index('\\bottomrule')]
 return [[bare(c).strip() for c in line.split('&')] for line in body.splitlines() if '&' in line and not line.startswith('\\multicolumn')]
def number(x):return [float(z) for z in re.findall(r'(?<![A-Za-z])[-+]?\d+(?:\.\d+)?',x)]
def main():
 p=argparse.ArgumentParser();p.add_argument('--tex',type=Path,required=True);p.add_argument('--results',type=Path,required=True);p.add_argument('--data-dir',type=Path,required=True);p.add_argument('--audit',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 s=a.tex.read_text();m=pd.read_csv(a.results/'metrics.csv');ma=pd.read_csv(a.results/'maintenance/maintenance_ablation.csv');d=json.load(open(a.audit));models=list(dict.fromkeys(m.model));checks=[]
 def compare(label,actual,expected):
  assert len(actual)==len(expected),(label,len(actual),len(expected))
  assert np.allclose(actual,expected,rtol=0,atol=1e-12),(label,actual,expected)
  checks.append(dict(check=label,numbers=len(actual),passed=True))
 rows=table(s,'tab:maint_fa');ix=0
 for model in ['IForest','PCA','AE']:
  for feat in ['all40','measurement22']:
   vals=[round(ma[(ma.data_seed==42)&(ma.detector==model)&(ma.features==feat)&(ma.calibration=='grid')&(ma.condition==kind)].far_pct.item(),2) for kind in ['generator_test','ups_bypass','brief_utility_outage']]
   compare(f'Table9/{model}/{feat}',[number(c)[0] for c in rows[ix][2:]],vals);ix+=1
 rows=table(s,'tab:multiseed');ix=0
 for model in ['IForest','PCA','AE']:
  for kind in ['generator_test','ups_bypass','brief_utility_outage']:
   vals=[round(ma[(ma.data_seed==seed)&(ma.detector==model)&(ma.features=='measurement22')&(ma.calibration=='grid')&(ma.condition==kind)].far_pct.item(),2) for seed in [42,123,777]]
   compare(f'Table10/{model}/{kind}',[number(c)[0] for c in rows[ix][2:]],vals);ix+=1
 rows=table(s,'tab:global_results');ix=0
 for variant in ['primary_observable','all_scenarios']:
  for model in models:
   r=m[(m.model==model)&(m.variant==variant)].iloc[0];compare(f'Table11/{model}/{variant}',[number(c)[0] for c in rows[ix][1:]],[round(r[k],4) for k in ['precision','recall','f1','pa_f1','pa_precision','pa_recall']]);ix+=1
 rows=table(s,'tab:fault_observability')
 for cells,model in zip(rows,models):
  p=m[(m.model==model)&(m.variant=='primary_observable')].iloc[0];q=m[(m.model==model)&(m.variant=='all_scenarios')].iloc[0]
  compare('Table12/'+model,sum([number(c) for c in cells[1:]],[]),[p.windows_detected,p.windows_total,round(p.segment_recall,3),q.windows_detected,q.windows_total,round(q.segment_recall,3)])
 rows=table(s,'tab:recovery')
 for cells,model in zip(rows,models):
  q=m[(m.model==model)&(m.variant=='all_scenarios')].iloc[0];z=m[(m.model==model)&(m.variant=='all_recovery_masked')].iloc[0];p=m[(m.model==model)&(m.variant=='primary_recovery_masked')].iloc[0]
  compare('Table13/'+model,[number(c)[0] for c in cells[1:]],[q.fp,z.fp,round(z.f1,4),round(p.f1,4)])
 text=bare(s);scalar={
 'primary rows':f"{int(m[m.variant.eq('primary_observable')].iloc[0].rows):,}",
 'primary prevalence':f"{100*m[m.variant.eq('primary_observable')].iloc[0].positive_fraction:.4f}%",
 'train residual mean':f"{d['train']['power_residual_kw']['mean']:.3f}",
 'train residual negative percent':f"{100*d['train']['power_residual_kw']['negative_fraction']:.2f}%",
 'test residual mean':f"{d['test']['power_residual_kw']['mean']:.3f}",
 'train UPS max':f"{d['train']['ups_ratio']['max']:.3f}",
 'test UPS max':f"{d['test']['ups_ratio']['max']:.3f}",
 'grid calibration rows':f"{d['grid_rows']:,}",
 'generator tests':f"{d['events']['generator_test']['rows']:,}",
 'bypass rows':f"{d['events']['ups_bypass']['rows']:,}",
 'brief outage rows':f"{d['events']['brief_utility_outage']['rows']:,}"}
 for field in ['bus_voltage','bus_frequency','BESS_SOC','GEN1_P','GEN2_P','PCC_P','ambient_c']:
  for j,fn in [(0,min),(1,max)]:scalar[f'{field}/{j}']=f"{fn(d[k]['ranges'][field][j] for k in ['train','test']):.3f}"
 for split in ['train','test']:
  scalar[f'{split} bytes MB']=f"{(a.data_dir/f'dcpower_{split}.csv').stat().st_size/1e6:.1f}"
  for unit in ['GEN1_P','GEN2_P']:scalar[split+unit+' maxstep']=f"{d[split]['generator_abs_step_max_kw'][unit]:.3f}"
 for k,v in scalar.items():assert v in text,(k,v);checks.append(dict(check=k,expected=v,passed=True))
 for forbidden in ['20358618','20358594','resets each step without an active fault','64,368','Maintenance False-Alarm Validation']:
  assert forbidden not in s,forbidden
 abstract=s.split('\\begin{abstract}',1)[1].split('\\end{abstract}',1)[0];assert '\\textbf' not in abstract
 inventory=[]
 for lineno,line in enumerate(s.splitlines(),1):
  if line.lstrip().startswith('%'):continue
  for hit in re.finditer(r'(?<![A-Za-z])\d+(?:[.,]\d+)*',line):inventory.append(dict(line=lineno,token=hit.group(),context=line[:240]))
 pd.DataFrame(inventory).to_csv(a.output.with_name('manuscript_number_inventory.csv'),index=False)
 report={'status':'PASS','table_and_scalar_checks':checks,'numeric_tokens_inventory':len(inventory),'note':'Dynamic result tables/scalars are checked above. Bibliographic years/DOIs, section indices and model constants are separately reviewed against preserved references and source code; the inventory includes formatting dimensions and repeated occurrences.'}
 a.output.write_text(json.dumps(report,indent=2));print('PASS',len(checks),'table/scalar checks;',len(inventory),'numeric tokens inventoried')
if __name__=='__main__':main()
