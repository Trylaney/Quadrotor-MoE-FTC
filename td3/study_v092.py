"""Frozen dual-policy candidate selection and independent test. No training."""
import argparse,json,math,tempfile,shutil
from pathlib import Path
import numpy as np
import torch
from train import ROOT, ACT, STEPS, SUB, actor, save_actor, csvout
from run_v084 import read_actor,tensors,sha,rank,write_json
from env_v084 import EnvV084
LEVELS=(0.,.25,.4,.5,.55,.57,.6,.65,.75,.85,.9,.95,1.)
BASE=[{'name':n,'kind':n} for n in ('fixed','v05','v084')]
HARD={'name':'hard','kind':'hard','mid':.57,'high':.88,'hyst':.025}
SOFT=[dict(name=f'blend_{lo:.2f}_{hi:.2f}_{end:.2f}_{risk:.2f}',kind='blend',lo=lo,hi=hi,start=end-.1,end=end,risk=risk,rate=.35) for lo,hi in ((.45,.60),(.50,.65),(.55,.70)) for end in (.90,.99) for risk in (0.,.45)]
HEADER=['rotor_zero_based','loss','fault_time','trajectory','mass','wind_x','wind_y','wind_z']
def bank(n,seed):
    r=np.random.default_rng(seed)
    return [[i%4,loss,float(r.uniform(3,6)),1+(i//4)%2,float(r.uniform(1.08,1.32)),*map(float,r.uniform(-1,1,3)*[.35,.35,.12])] for loss in LEVELS for i in range(n)]
def smooth(x,a,b):
    t=((x-a)/(b-a)).clamp(0,1);return t*t*(3-2*t)
class Supervisor:
    def __init__(self,c,n,d):
        self.c=c;self.mode=torch.zeros(n,device=d,dtype=torch.long);self.w=torch.zeros((n,3),device=d);self.w[:,0]=1
    def step(self,e,o,old,new):
        c=self.c;d=(1-e.eta.min(1).values).clamp(0,1);k=c['kind']
        if k=='fixed':return torch.zeros((len(d),ACT),device=d.device)
        if k=='v05':return old(o)
        if k=='v084':return new(o)
        if k=='hard':
            m=self.mode;h=c['hyst'];mid=c['mid'];high=c['high'];m=torch.where((m==2)&(d<high-h),1,m);m=torch.where((m==0)&(d>mid+h),1,m);m=torch.where((m==1)&(d<mid-h),0,m);m=torch.where(d>high+h,2,m);self.mode=m
            return torch.where((m==0)[:,None],old(o),torch.where((m==1)[:,None],new(o),0.))
        a=smooth(d,c['lo'],c['hi']);b=smooth(d,c['start'],c['end'])
        if c['risk']>0:b=torch.maximum(b,smooth(e.x[:,6:8].abs().max(1).values,c['risk'],.95)*smooth(d,.45,.65))
        target=torch.stack([(1-b)*(1-a),(1-b)*a,b],1);self.w=self.w+c['rate']*(target-self.w)
        # Mix actual gain multipliers, then invert the existing action-to-gain map.
        scale=.72*((d-.045)/.28).clamp(0,1)[:,None];w=self.w;g=w[:,0:1]*torch.exp(scale*old(o).clamp(-1,1))+w[:,1:2]*torch.exp(scale*new(o).clamp(-1,1))+w[:,2:3]
        return torch.where(scale>1e-7,torch.log(g.clamp_min(1e-8))/scale.clamp_min(1e-7),0.).clamp(-1,1)
@torch.no_grad()
def evaluate(c,rows,seed,d,old,new):
    e=EnvV084(len(rows),d,fast=False);o=e.reset_domain(seed,bank=tensors(rows,d));s=Supervisor(c,len(rows),d)
    for _ in range(STEPS//SUB):
        act=s.step(e,o,old,new);o,_,_=e.step(act);o=torch.nan_to_num(o)
    m=e.metrics();g=e.ground.cpu().numpy();bad=e.failed.cpu().numpy();z=e.min_z.cpu().numpy();rr=[]
    for i,r in enumerate(rows):
        rm=float(m[i,1]);alt=float(z[i]);rr.append(dict(case=i+1,loss=r[1],numerical_failure=bool(bad[i]),ground=bool(g[i]),strict_failure=bool(g[i] or bad[i] or not math.isfinite(rm)),rmse_m=rm if math.isfinite(rm) else None,min_z_m=alt if math.isfinite(alt) else None))
    return rr
def save_rows(path,rr):csvout(path,list(rr[0]),[list(r.values()) for r in rr])
def main():
    p=argparse.ArgumentParser();p.add_argument('--device',default='cuda');p.add_argument('--profile',choices=['full','smoke'],default='full');p.add_argument('--run',default=str(ROOT/'runs/v084_full'));p.add_argument('--old',default=str(ROOT/'runs/full/evaluation/actor.json'));p.add_argument('--output');p.add_argument('--synthetic',action='store_true');a=p.parse_args();sm=a.profile=='smoke';assert not a.synthetic or sm
    d=torch.device(a.device);torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;assert d.type!='cuda' or torch.cuda.is_available()
    dest=Path(a.output or ROOT/'runs'/('v092_smoke' if sm else 'v092_fusion'));assert not dest.exists(),f'Output exists: {dest}';dest.parent.mkdir(parents=True,exist_ok=True);out=Path(tempfile.mkdtemp(prefix='v092_',dir=dest.parent))
    if a.synthetic:
        torch.manual_seed(23592);old=actor().to(d);new=actor().to(d);save_actor(old,out/'actor_v05.json');save_actor(new,out/'actor_v084.json')
    else:
        run=Path(a.run);pold=Path(a.old);pnew=run/'evaluation/actor.json';m=json.loads((run/'manifest.json').read_text());lock=json.loads((run/'selection_lock.json').read_text());assert (run/'REPORT.md').is_file() and sha(pnew)==lock['sha'] and sha(pold)==m['old_sha'],'Model hash mismatch';assert sm or m['profile']=='full';shutil.copyfile(pold,out/'actor_v05.json');shutil.copyfile(pnew,out/'actor_v084.json');old=read_actor(pold,d);new=read_actor(pnew,d)
    old.eval().requires_grad_(False);new.eval().requires_grad_(False)
    vs=23592022+int(sm)*100;ts=23592033+int(sm)*100;val=bank(4 if sm else 32,vs);csvout(out/'validation_bank.csv',HEADER,val);cand=[HARD]+(SOFT[:2] if sm else SOFT);results=[]
    write_json(out/'manifest.json',dict(version='v092-r1',profile=a.profile,synthetic=a.synthetic,device=str(d),val_seed=vs,test_seed=ts,old_sha=sha(out/'actor_v05.json'),new_sha=sha(out/'actor_v084.json'),candidates=cand,baselines=BASE))
    print('Working directory:',out,flush=True)
    for c in BASE+cand:
        rr=evaluate(c,val,vs,d,old,new);r=rank(rr);results.append(dict(config=c,rank=r));save_rows(out/('val_'+c['name']+'.csv'),rr);print('VALIDATION',c['name'],r,flush=True)
    win=min((r for r in results if r['config']['kind']=='blend'),key=lambda r:(r['rank'],r['config']['name']));write_json(out/'selection_lock.json',dict(selected=win,validation=results,manifest_sha=sha(out/'manifest.json')))
    test=bank(4 if sm else 64,ts);csvout(out/'test_bank.csv',HEADER,test);allrows={};report=['# v0.9.2 frozen dual-policy study','',f'Profile: {a.profile}; synthetic: {a.synthetic}; selected blend: {win["config"]}',f'Validation: {len(val)} cases per policy; independent test: {len(test)} cases per policy; zero gradient updates.','','| Controller | Strict pass | Cases | Fault failure-penalized cost |','|---|---:|---:|---:|']
    for c in BASE+[HARD,win['config']]:
        rr=evaluate(c,test,ts,d,old,new);name=c['name'];allrows[name]=rr;save_rows(out/('test_'+name+'.csv'),rr);r=rank(rr);report.append(f'| {name} | {len(rr)-r[0]} | {len(rr)} | {r[1]:.6f} |');print('TEST',name,r,flush=True)
    report+=['','| Loss | Controller | Strict pass/cases | Ground | Numerical | Pass-only RMSE (m) |','|---:|---|---:|---:|---:|---:|']
    for name,rr in allrows.items():
        for loss in LEVELS:
            q=[r for r in rr if r['loss']==loss];good=[r['rmse_m'] for r in q if not r['strict_failure']];rm=f'{np.mean(good):.6f}' if good else 'NA';report.append(f'| {loss:.0%} | {name} | {len(good)}/{len(q)} | {sum(r["ground"] for r in q)} | {sum(r["numerical_failure"] for r in q)} | {rm} |')
    report+=['','| Baseline | Blend-only pass | Baseline-only pass | Both pass | Blend minus baseline RMSE on common passes (m) |','|---|---:|---:|---:|---:|'];blend=allrows[win['config']['name']]
    for c in BASE+[HARD]:
        rr=allrows[c['name']];both=[x['rmse_m']-y['rmse_m'] for x,y in zip(blend,rr) if not x['strict_failure'] and not y['strict_failure']];bo=sum(not x['strict_failure'] and y['strict_failure'] for x,y in zip(blend,rr));oo=sum(x['strict_failure'] and not y['strict_failure'] for x,y in zip(blend,rr));delta=f'{np.mean(both):.6f}' if both else 'NA';report.append(f'| {c["name"]} | {bo} | {oo} | {len(both)} | {delta} |')
    report+=['','Strict pass = no numerical failure and no sampled ground crossing. Failure-penalized cost is not physical RMSE. Common-pass comparisons condition on survival. Fixed PID fallback is not a certified safety filter. Weight smoothing is not a proof of stability. Full rotor failure recovery, real flight and MATLAB/Simulink fusion parity are unverified. Synthetic/smoke runs are functional evidence only. Do not retune on holdout.'];(out/'REPORT.md').write_text('\n'.join(report)+'\n',encoding='utf-8');out.rename(dest);print('Saved',dest,flush=True)
if __name__=='__main__':main()
