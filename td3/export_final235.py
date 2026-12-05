"""Export frozen v092 winner and replay its original holdout, no training."""
import argparse,csv,json,math,shutil,tempfile
from pathlib import Path
import numpy as np
import torch
from train import ROOT,STEPS,SUB
from run_v084 import read_actor,tensors,sha
from env_v084 import EnvV084
from optimize_v092 import Mixer,noise_bank,FEATURES
from study_v092 import bank,BASE,HARD
from export_v091 import binary

@torch.no_grad()
def main():
    p=argparse.ArgumentParser();p.add_argument('--run',default=str(ROOT/'runs/v092_optimized'));p.add_argument('--output',default=str(ROOT/'runs/diagnostics/final235'));p.add_argument('--device',default='cuda');p.add_argument('--allow-smoke',action='store_true');a=p.parse_args()
    src=Path(a.run);out=Path(a.output);assert not out.exists(),f'Output already exists: {out}; choose another --output'
    m=json.loads((src/'manifest.json').read_text());lock=json.loads((src/'selection_lock.json').read_text());cfg=lock['selected']['config']
    assert sha(src/'manifest.json')==lock['manifest_sha']
    assert cfg==lock['best_fusion']['config'] and cfg['kind']=='dynamic','Expected validation-locked dynamic fusion'
    if not a.allow_smoke:assert m['profile']=='full' and not m['synthetic'] and cfg['name']=='combined4_01560'
    for name,key in [('actor_v05.json','old_sha'),('actor_v084.json','new_sha')]:assert sha(src/name)==m[key]
    d=torch.device(a.device);assert str(d)==m['device'],'Replay using original device';torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    rows=bank(64 if m['profile']=='full' else 2,m['seeds'][2]);n=len(rows);assert np.array_equal(np.asarray(rows),np.loadtxt(src/'test_bank.csv',delimiter=',',skiprows=1))
    old=read_actor(src/'actor_v05.json',d).eval();new=read_actor(src/'actor_v084.json',d).eval()
    # Replay the original candidate-major batch shape and ordering, including
    # the other policies, so CUDA matmul and allocator dispatch remain comparable.
    if 'family_winners' in lock:
        cs=list({c['name']:c for c in BASE+[HARD]+[r['config'] for r in lock['family_winners'].values()]}.values())
        j=next(i for i,c in enumerate(cs) if c==cfg);chunk=max(1,m['max_envs']//n);start=j//chunk*chunk;cs=cs[start:start+chunk];j-=start
    else:
        assert a.allow_smoke;cs=[cfg];j=0
    sl=slice(j*n,(j+1)*n);B=len(cs);e=EnvV084(B*n,d,fast=False);o=e.reset_domain(0,bank=tensors(rows*B,d));noise=noise_bank(n,m['seeds'][2],d);e.noise=noise.repeat(B,1,1);mix=Mixer(cs,n,d)
    out.parent.mkdir(parents=True,exist_ok=True);tmp=Path(tempfile.mkdtemp(prefix='final235_',dir=out.parent))
    try:
        for f in ['actor_v05.json','actor_v084.json','test_bank.csv','manifest.json','selection_lock.json']:
            shutil.copyfile(src/f,tmp/f)
        (tmp/'fusion.json').write_text(json.dumps(cfg),encoding='utf8');binary(tmp/'noise.f32',noise);binary(tmp/'ref.f32',e.small_refs);binary(tmp/'velref.f32',e.small_velrefs);binary(tmp/'time.f32',e.truth.t)
        def state():return torch.cat([e.x,e.f,e.eta,e.gain,e.latched[:,None],e.failed[:,None],e.ground[:,None] ],1)[sl].cpu().numpy()
        tr=[state()];ws=[]
        for k in range(STEPS//SUB):
            action=mix.step(e,o,old,new);ws.append(mix.w[j].cpu().numpy().reshape(n,18));o,_,_=e.step(action);o=torch.nan_to_num(o);tr.append(state())
        binary(tmp/'fusion_trace.f32',np.stack(tr,axis=1));binary(tmp/'fusion_weights.f32',np.stack(ws,axis=1));met=e.metrics()[sl];bad=e.failed[sl].cpu().numpy();ground=e.ground[sl].cpu().numpy();z=e.min_z[sl].cpu().numpy()
        with (src/('test_'+cfg['name']+'.csv')).open(newline='') as f:original=list(csv.DictReader(f))
        assert len(original)==n;diff=0;delta=0.
        with (tmp/'metrics.csv').open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['case','loss','numerical_failure','ground','strict_failure','rmse_m','min_z_m'])
            for i,r in enumerate(original):
                rm=float(met[i,1]);strict=bool(bad[i] or ground[i] or not math.isfinite(rm));assert int(r['case'])==i+1 and float(r['loss'])==rows[i][1]
                diff+=int(any(str(bool(v)).lower()!=r[k].lower() for v,k in [(bad[i],'numerical_failure'),(ground[i],'ground'),(strict,'strict_failure')]))
                if not strict and r['strict_failure'].lower()=='false':delta=max(delta,abs(rm-float(r['rmse_m'])))
                w.writerow([i+1,rows[i][1],int(bad[i]),int(ground[i]),int(strict),rm if math.isfinite(rm) else 'NaN',float(z[i])])
        info=dict(version='final235-fixture1',n=n,steps=STEPS,sub=SUB,trace_features=29,weight_features=18,winner=cfg['name'],profile=m['profile'],synthetic=m['synthetic'],device=str(d),original_batch_policies=B,flag_disagreements=diff,max_common_pass_rmse_delta=delta,replay_matches=diff==0 and delta<=1e-5)
        (tmp/'fixture.json').write_text(json.dumps(info,indent=2));tmp.rename(out);print(json.dumps(info,indent=2));assert info['replay_matches'],'Original replay differs; inspect fixture before MATLAB testing'
    except BaseException:
        if tmp.exists():shutil.rmtree(tmp)
        raise
if __name__=='__main__':main()
