"""One entry point; sequential sweep, frozen selection, holdout, stress report."""
import argparse, json, subprocess, sys, shutil
from pathlib import Path
import torch
from sweep import atomic
from train import Env, STEPS, SUB, scenario_bank, csvout, ROOT
from select_best import load, metrics
import numpy as np

def main():
 p=argparse.ArgumentParser();p.add_argument('--profile',choices=['smoke','full'],default='smoke');p.add_argument('--device',choices=['cpu','cuda'],default='cuda');p.add_argument('--output',required=True);p.add_argument('--resume',action='store_true');a=p.parse_args();out=Path(a.output).resolve();out.mkdir(parents=True,exist_ok=True);d=torch.device(a.device);torch.set_num_threads(1)
 if a.device=='cuda' and not torch.cuda.is_available():raise SystemExit('CUDA unavailable: install CUDA PyTorch and check driver')
 print('Device:',torch.cuda.get_device_name(0) if a.device=='cuda' else 'CPU',flush=True)
 def run(script,*args):subprocess.run([sys.executable,str(Path(__file__).with_name(script)),*map(str,args)],check=True)
 sweep=out/'sweep';ev=out/'evaluation';run('sweep.py','--profile',a.profile,'--device',a.device,'--output',sweep,*(['--resume'] if a.resume else []))
 run('select_best.py','--sweep',sweep,'--output',ev,'--device',a.device,*([] if (ev/'holdout.json').exists() else ['--holdout']))
 wp=ROOT/'verification'/'batch_results'/'full'/'policy.csv';wp=wp if wp.exists() else ROOT/'verification'/'results'/'policy.csv';shutil.copyfile(wp,ev/'cem_policy.csv')
 net=load(ev/'actor.json',d);W=torch.tensor(np.loadtxt(wp,delimiter=','),dtype=torch.float32,device=d);bank=scenario_bank(8 if a.profile=='smoke' else 128,a.profile,'test');rows=[]
 with torch.no_grad():
  for name,mass,wind in [('mass_low',1.08,[0,0,0]),('mass_high',1.32,[0,0,0]),('wind',1.2,[.6,-.4,0]),('combined',1.32,[.6,-.4,0])]:
   for mode in ['fixed','cem','td3']:
    e=Env(len(bank),d);e.mass=mass;e.wind=e.tensor(wind);o=e.reset(bank)
    for _ in range(STEPS//SUB):o,_,_=e.step(net(o),mode,W)
    rows.append(dict(condition=name,controller=mode,**metrics(e.metrics(),bank)))
 atomic(out/'stress.json',rows);h=json.loads((ev/'holdout.json').read_text()); lines=['# Experiment report','',f'Profile: {a.profile}; device: {a.device}; winner: {h["winner"]}; CEM: {h["cem_source"]}.','','## Nominal holdout','', '| Controller | Fault RMSE (m) | Failures |','|---|---:|---:|']
 for k,v in h['metrics'].items():lines.append(f'| {k} | {v["fault_rmse"]:.6f} | {v["failures"]} |')
 lines+=['','## Stress tests (same holdout cases, changed plant; not independent samples)','','| Condition | Controller | Fault RMSE (m) | Failures |','|---|---|---:|---:|']
 for r in rows:lines.append(f'| {r["condition"]} | {r["controller"]} | {r["fault_rmse"]:.6f} | {r["failures"]} |')
 lines+=['','Simulation only. Constant external force and mass changes; idealized estimator; no real-flight or Simulink validation. Failed runs penalized at 1e6. Smoke results are not scientific evidence.'];(out/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
if __name__=='__main__':main()
