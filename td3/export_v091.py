"""Replay locked v084 holdout on the original device and export exact test inputs.
No training, model selection or mutation of old runs. Requires torch and numpy only.
Binary arrays are little-endian float32, C order; MATLAB reads feature-first.
"""
import argparse, csv, json, shutil, tempfile
from pathlib import Path
import numpy as np
import torch
from run_v084 import ROOT, read_actor, make_bank, tensors, sha
from env_v084 import EnvV084
from train import STEPS, SUB, ACT

MODES = [('fixed_advanced','fixed'), ('td3_v084','td3'), ('td3_v05_advanced','td3'), ('cem_existing_advanced','cem')]

def binary(path,x):
    if torch.is_tensor(x): x=x.detach().cpu().numpy()
    np.asarray(x,dtype='<f4').tofile(path)

def rows(path):
    with path.open(newline='') as f: return list(csv.DictReader(f))

@torch.no_grad()
def export(a):
    run=Path(a.run); ev=run/'evaluation'; old=Path(a.old); out=Path(a.output)
    manifest=json.loads((run/'manifest.json').read_text()); lock=json.loads((run/'selection_lock.json').read_text())
    assert (run/'REPORT.md').is_file(),'training report missing'
    assert sha(ev/'actor.json')==lock['sha'],'winner hash mismatch'
    assert manifest['old_sha'] and sha(old/'actor.json')==manifest['old_sha'],'first-generation hash mismatch'
    assert manifest['allocator']=='strict' and manifest['precision']=='fp32','this parity exporter expects the completed strict FP32 run'
    d=torch.device(a.device); assert str(d)==manifest['device'],'use original evaluation device to reproduce the same noise stream'
    assert d.type!='cuda' or torch.cuda.is_available(),'CUDA unavailable'
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    bank=make_bank(4 if manifest['profile']=='smoke' else 64,manifest['test_seed'])
    saved=np.loadtxt(ev/'test_bank.csv',delimiter=',',skiprows=1)
    assert saved.shape==np.asarray(bank).shape and np.array_equal(saved,np.asarray(bank)),'holdout bank differs'
    assert not out.exists(),f'output already exists: {out}; choose another --output'
    out.parent.mkdir(parents=True,exist_ok=True)
    tmp=Path(tempfile.mkdtemp(prefix='v091_',dir=out.parent))
    try:
        net=read_actor(ev/'actor.json',d); netold=read_actor(old/'actor.json',d)
        W=torch.tensor(np.loadtxt(old/'cem_policy.csv',delimiter=','),dtype=torch.float32,device=d)
        shutil.copyfile(ev/'actor.json',tmp/'actor_v084.json');shutil.copyfile(old/'actor.json',tmp/'actor_v05.json');shutil.copyfile(old/'cem_policy.csv',tmp/'cem_policy.csv')
        shutil.copyfile(ev/'test_bank.csv',tmp/'test_bank.csv')
        e=EnvV084(len(bank),d,fast=False); b=tensors(bank,d); seed=manifest['test_seed']
        o=e.reset_domain(seed,bank=b); noise=e.noise.clone()
        binary(tmp/'noise.f32',noise);binary(tmp/'ref.f32',e.small_refs);binary(tmp/'velref.f32',e.small_velrefs)
        binary(tmp/'time.f32',e.truth.t)
        check=[]
        for name,mode in MODES:
            o=e.reset_domain(seed,bank=b);assert torch.equal(e.noise,noise),'noise stream changed'
            traces=[];inputs=[]
            def state():
                return torch.cat([e.x,e.f,e.eta,e.gain,e.latched[:,None],e.failed[:,None],e.ground[:,None]],1).cpu().numpy()
            traces.append(state())
            for j in range(STEPS//SUB):
                action=(netold if name=='td3_v05_advanced' else net)(o) if mode=='td3' else torch.zeros((len(bank),ACT),device=d)
                inputs.append(torch.cat([o,action],1).cpu().numpy())
                o,_,_=e.step(action,mode,W if mode=='cem' else None);o=torch.nan_to_num(o)
                traces.append(state())
            binary(tmp/(name+'_trace.f32'),np.stack(traces,axis=1));binary(tmp/(name+'_actor.f32'),np.stack(inputs,axis=1))
            m=e.metrics(); ground=e.ground.cpu().numpy();bad=e.failed.cpu().numpy();z=e.min_z.cpu().numpy()
            original=rows(ev/(name+'.csv'));assert len(original)==len(bank)
            with (tmp/(name+'_metrics.csv')).open('w',newline='') as f:
                w=csv.writer(f);w.writerow(['case','loss','numerical_failure','ground','strict_failure','rmse_m','min_z_m'])
                flagdiff=0;delta=0.; common=0
                for i,r in enumerate(original):
                    assert int(r['case'])==i+1 and float(r['loss'])==bank[i][1]
                    rm=float(m[i,1]);strict=bool(ground[i] or bad[i] or not np.isfinite(rm))
                    flagdiff+=int(any([str(bool(bad[i])).lower()!=r['numerical_failure'].lower(),str(bool(ground[i])).lower()!=r['ground'].lower(),str(strict).lower()!=r['strict_failure'].lower()]))
                    if not strict and r['strict_failure'].lower()=='false':
                        delta=max(delta,abs(rm-float(r['rmse_m'])));common+=1
                    w.writerow([i+1,bank[i][1],int(bad[i]),int(ground[i]),int(strict),rm if np.isfinite(rm) else 'NaN',float(z[i])])
                check.append([name,flagdiff,common,delta]);print(name,'report flag disagreements',flagdiff,'common-pass RMSE max delta',delta,flush=True)
        with (tmp/'replay_check.csv').open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['controller','flag_disagreements','common_pass_cases','max_rmse_delta_m']);w.writerows(check)
        meta=dict(version='v091-fixture1',n=len(bank),steps=STEPS,sub=SUB,trace_features=29,actor_features=39,device=str(d),winner=lock['winner'],winner_sha=lock['sha'],old_sha=manifest['old_sha'],seed=seed,controllers=[x[0] for x in MODES],replay_matches=all(r[1]==0 and r[3]<=.001 for r in check))
        (tmp/'fixture.json').write_text(json.dumps(meta,indent=2),encoding='utf-8');tmp.rename(out)
        print('Exported',out,'original replay matches:',meta['replay_matches'],flush=True)
    except BaseException:
        shutil.rmtree(tmp,ignore_errors=True);raise

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',default='cuda');p.add_argument('--run',default=str(ROOT/'runs/v084_full'));p.add_argument('--old',default=str(ROOT/'runs/full/evaluation'));p.add_argument('--output',default=str(ROOT/'runs/diagnostics/v091_parity'));export(p.parse_args())
