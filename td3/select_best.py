"""Freeze selection on validation, then evaluate only the winner and baselines."""
import argparse, json, hashlib, math
from pathlib import Path
import numpy as np
import torch
from train import actor, evaluate, scenario_bank, bank_digest, csvout, ROOT
from sweep import atomic

def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def metrics(m, bank):
    fault=np.array([c[1]>0 for c in bank]); failed=m[:,5]>0
    rm=np.where(failed | ~np.isfinite(m[:,1]), 1e6, m[:,1]); f=rm[fault]; tail=np.sort(f)[-max(1,math.ceil(len(f)*.2)):]
    return dict(failures=int(failed.sum()),fault_rmse=float(f.mean()),tail20_rmse=float(tail.mean()),peak=float(np.nan_to_num(m[:,2],nan=1e6,posinf=1e6).max()),saturation=float(m[:,4].mean()),healthy_rmse=float(rm[~fault].mean()))
def rank(x):
    return tuple(x[k] for k in ('failures','fault_rmse','tail20_rmse','peak','saturation','healthy_rmse'))
def load(p,d):
    j=json.loads(p.read_text()); net=actor(len(j['layers'][0]['bias'])).to(d)
    with torch.no_grad():
        for layer,src in zip([x for x in net if isinstance(x,torch.nn.Linear)],j['layers'],strict=True):
            layer.weight.copy_(torch.tensor(src['weight'],device=d));layer.bias.copy_(torch.tensor(src['bias'],device=d))
    if not all(torch.isfinite(p).all() for p in net.parameters()): raise ValueError('Nonfinite actor')
    return net.eval()
def main():
    p=argparse.ArgumentParser();p.add_argument('--sweep',required=True);p.add_argument('--output',required=True);p.add_argument('--device',default='cpu');p.add_argument('--holdout',action='store_true');a=p.parse_args();torch.set_num_threads(1);d=torch.device(a.device);root=Path(a.sweep);out=Path(a.output);out.mkdir(parents=True,exist_ok=True);spec=json.loads((root/'manifest.json').read_text());profile=spec['profile'];val=scenario_bank(4 if profile=='smoke' else 32,profile,'validation'); rows=[]
    for job in spec['jobs']:
        folder=root/job['name']; s=json.loads((folder/'selection_summary.json').read_text()); path=folder/'actor.json'
        if not (folder/'completed.json').exists() or s['holdout_evaluated'] or s['validation_sha256']!=bank_digest(val) or s['run_seed']!=job['seed'] or s['transitions']<spec['steps']: raise ValueError('Incomplete or incompatible sweep')
        rows.append(dict(name=job['name'],sha256=digest(path),**metrics(evaluate(load(path,d),val,d),val)))
    rows.sort(key=lambda x:(rank(x),x['name'])); frozen=dict(profile=profile,validation_sha256=bank_digest(val),manifest_sha256=digest(root/'manifest.json'),ranking=rows,winner=rows[0]['name']); lock=out/'selection.json'
    if lock.exists() and json.loads(lock.read_text())!=frozen: raise ValueError('Frozen selection differs; refusing holdout')
    if not lock.exists(): atomic(lock,frozen)
    winner=root/frozen['winner']/'actor.json'; (out/'actor.json').write_bytes(winner.read_bytes()); print('Winner:',frozen['winner'],rows[0],flush=True)
    if not a.holdout:return
    if (out/'holdout.json').exists(): raise ValueError('Holdout already evaluated')
    test=scenario_bank(8 if profile=='smoke' else 128,profile,'test');net=load(winner,d);results={}; raw=[]; modes=[('fixed',None),('td3',None)];wp=ROOT/'verification'/'batch_results'/'full'/'policy.csv';source='full CEM'
    if not wp.exists():wp=ROOT/'verification'/'results'/'policy.csv';source='prototype CEM'
    if wp.exists():modes.append(('cem',torch.tensor(np.loadtxt(wp,delimiter=','),dtype=torch.float32,device=d)))
    for mode,W in modes:
        m=evaluate(net,test,d,mode,W);results[mode]=metrics(m,test);raw.extend([[i+1,mode,test[i][1],*row] for i,row in enumerate(m)])
    csvout(out/'test_metrics.csv',['case','controller','loss','reward','rmse','peak','eta_mae','saturation','failed'],raw);csvout(out/'test_scenarios.csv',['rotor','loss','faultTime','trajectory','seed'],[(r+1,l,t,k,s) for r,l,t,k,s in test]);atomic(out/'holdout.json',dict(winner=frozen['winner'],test_sha256=bank_digest(test),cem_source=source if 'cem' in results else None,metrics=results));print(results,flush=True)
if __name__=='__main__':main()
