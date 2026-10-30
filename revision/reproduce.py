"""One-command local reproduction from the corrected source release."""
import argparse,os,subprocess,sys
from pathlib import Path

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=Path('reproduced'));a=p.parse_args();a.output=a.output.resolve();a.output.mkdir(parents=True,exist_ok=True)
 root=Path(__file__).resolve().parents[1];env=os.environ.copy();env.setdefault('MPLCONFIGDIR',str(a.output/'matplotlib'));env.setdefault('LOKY_MAX_CPU_COUNT','2')
 data=a.output/'dataset';results=a.output/'evaluation'
 commands=[['-m','unittest','discover','-s','tests','-v'],['generate_dataset.py','--out-dir',str(data),'--quiet'],['revision/audit_release.py','--data-dir',str(data),'--out-dir',str(a.output/'audit')],['revision/evaluate_release.py','--data-dir',str(data),'--out-dir',str(results)],['revision/revision_analysis.py','--data-dir',str(data),'--code-dir',str(root),'--out-dir',str(results/'maintenance')],['revision/verify_metrics.py','--data-dir',str(data),'--result-dir',str(results)]]
 for target in ['.01','.05']:commands.append(['revision/low_prevalence.py','--data-dir',str(data),'--target',target,'--seed','42','--output',str(results/f'subset_{target}.csv')])
 for cmd in commands:subprocess.run([sys.executable,*cmd],cwd=root,env=env,check=True)
 print('Reproduction complete:',a.output)
if __name__=='__main__':main()
