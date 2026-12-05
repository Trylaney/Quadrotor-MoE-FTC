"""Bounded two-expert transfer learning. One invocation; wave-level restart.
Default: 2*25*32768*180 = 294,912,000 scheduled policy decisions.
Actual valid transitions and optimizer updates are counted separately.
No assertion that a trained policy beats fixed PID or that surrogate equals Simscape."""
import argparse, copy, csv, hashlib, json, math, os, time
from pathlib import Path
import numpy as np
import torch
from env_v13 import Env, DECISIONS
from engine_v083 import FastTD3, PackedReplay
from run_v084 import read_actor, save_actor, gpu_status, save_ck, write_json
ROOT=Path(__file__).resolve().parents[1]
CAL=ROOT/'td3/v13_calibration.json'

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def bank(n,seed):
    rng=np.random.default_rng(seed); rows=[]
    for frac in (0.,.5,1.):
        for loss in (0.,.1,.25,.5,.75,1.):
            for j in range(n):
                rows.append([j%4,loss,rng.uniform(9.6,12.5),frac,*(rng.uniform(-1,1,3)*[.75,.75,.20]+[0,0,.08])])
    return np.asarray(rows,dtype=np.float32)

def base_candidates(c):
    keys=('positionKp','positionKi','positionKd','attitudeKp','attitudeKi','attitudeKd')
    b={k:list(c[k]) for k in keys}; b['tiltLimit']=c['tiltLimit']
    out=[]
    for i,(p,d,ap,ad,yp,yd,tilt) in enumerate(((1,1,1,1,1,1,.15),(1.5,1.4,1.2,1.15,1.5,1.5,.25),(2.2,1.7,1.35,1.2,2,1.6,.30),(1.8,1.5,.8,.85,2.5,1.8,.25))):
        a=copy.deepcopy(b);a['positionKp']=(np.array(b['positionKp'])*[p,p,1]).tolist();a['positionKd']=(np.array(b['positionKd'])*[d,d,1]).tolist()
        a['attitudeKp']=(np.array(b['attitudeKp'])*[ap,ap,yp]).tolist();a['attitudeKd']=(np.array(b['attitudeKd'])*[ad,ad,yd]).tolist();a['tiltLimit']=tilt;a['gainSet']=100+i;out.append(a)
    return out

def mix_action(o,a,b,m):
    # Six-channel convex mixture of two actor actions and fixed action zero.
    # Fault severity comes only from the estimated efficiency (obs columns 19:22).
    loss=(-o[:,18:22].amin(1,keepdim=True)).clamp(0,1)
    w=(loss-.3).div(.4).clamp(0,1)
    lo=torch.as_tensor(m['low'],device=o.device);hi=torch.as_tensor(m['high'],device=o.device)
    wb=lo+(hi-lo)*w
    rho=torch.as_tensor(m['rho'],device=o.device)
    return rho*((1-wb)*a+wb*b)

@torch.no_grad()
def evaluate(c,base,rows,d,seed,net=None,other=None,mix=None):
    env=Env(len(rows),d,c,base);o=env.reset(seed,bank=rows)
    for _ in range(DECISIONS):
        a=torch.zeros((len(rows),6),device=d) if net is None else net(o)
        if other is not None:a=mix_action(o,a,other(o),mix)
        o,_,_=env.step(a)
    good,land,bad,rm,track,tail=[v.cpu().numpy() for v in env.metrics()]
    # Separate tracking and landing. No credit for an uncontrolled crash.
    cost=np.where(bad,15,np.minimum(rm,15));cost=np.where(land,np.minimum(cost,3),cost)
    healthy=rows[:,1]==0;fault=~healthy
    rank=[int((~good[healthy]).sum()),int((~(good|land)[fault]).sum()),int((~good[fault]).sum()),float(cost[fault].mean()),float(np.mean(np.sort(cost[fault])[-max(1,int(fault.sum()*.2)):]))]
    return dict(rank=rank,cases=len(rows),tracking=int(good.sum()),landing=int(land.sum()),failure=int(bad.sum()),mean_fault_penalty=float(cost[fault].mean()),
        by_loss=[dict(loss=float(l),cases=int((rows[:,1]==l).sum()),tracking=int(good[rows[:,1]==l].sum()),landing=int(land[rows[:,1]==l].sum()),bad=int(bad[rows[:,1]==l].sum())) for l in np.unique(rows[:,1])])

def train(a,d,c,base,dev,which):
    out=a.out/f'expert{which}';out.mkdir(exist_ok=True)
    old=ROOT/'runs/diagnostics/final235'/('actor_v05.json' if which==0 else 'actor_v084.json')
    spec=dict(version='v13-r1',seed=2351300+which,envs=a.envs,waves=a.waves,capacity=a.capacity,ratio=a.ratio,batch=a.batch,device=str(d),cal_sha=digest(CAL),old_sha=digest(old),base=base)
    final=out/'completed.json'; ck=out/'checkpoint.pt'; actorfile=out/'actor.json'
    if final.exists():
        r=json.loads(final.read_text());assert r['spec']==spec and r['actor_sha']==digest(actorfile);return r
    torch.manual_seed(spec['seed'])
    agent=FastTD3(d,precision='tf32' if d.type=='cuda' else 'fp32')
    for g in agent.oa.param_groups:g['lr']=8e-5
    for g in agent.oq.param_groups:g['lr']=3e-4
    initial=read_actor(old,d);agent.a.load_state_dict(initial.state_dict());agent.at.load_state_dict(initial.state_dict());del initial
    rb=PackedReplay(a.capacity,d);env=Env(a.envs,d,c,base);start=scheduled=valid=credit=0;history=[]
    best=evaluate(c,base,dev,d,23513201,agent.a);beststate={k:v.detach().cpu().clone() for k,v in agent.a.state_dict().items()};bestwave=0
    if ck.exists():
        saved=torch.load(ck,map_location='cpu',weights_only=False)
        assert saved['spec']==spec,'Resume configuration mismatch'
        agent.load(saved['agent']);rb.load(saved['replay'])
        start= saved['wave'];scheduled=saved['scheduled'];valid=saved['valid'];credit=saved['credit'];history=saved['history'];best=saved['best'];beststate=saved['beststate'];bestwave=saved['bestwave']
        torch.set_rng_state(saved['rng'])
        if d.type=='cuda':torch.cuda.set_rng_state_all(saved['cuda_rng'])
        del saved
    t0=time.monotonic();s0=scheduled
    for wave in range(start,a.waves):
        stage=min(2,3*wave//a.waves);o=env.reset(spec['seed']*1000+wave,stage,which);loss=None
        for j in range(DECISIONS):
            with torch.no_grad():
                live=~env.done;ids=live.nonzero(as_tuple=True)[0]
                noise=.20-.10*wave/max(1,a.waves-1)
                act=(agent.forward(agent.a,o)+noise*torch.randn((a.envs,6),device=d)).clamp(-1,1)
                nxt,r,done=env.step(act)
                rb.add(o[ids],act[ids],r[ids],nxt[ids],done[ids]);o=nxt
                scheduled+=a.envs;valid+=ids.numel();credit+=ids.numel()
            if rb.size>=a.batch:
                while credit>=a.ratio:
                    loss=agent.update(rb.sample(a.batch));credit-=a.ratio
            if (j+1)%10==0 or j==0:
                if d.type=='cuda':torch.cuda.synchronize(d)
                if loss is not None and not math.isfinite(float(loss.cpu())):raise RuntimeError('Non-finite critic loss; prior checkpoint retained')
                total=2*a.envs*a.waves*DECISIONS;overall=which*a.envs*a.waves*DECISIONS+scheduled
                print(f'Expert {which+1}/2 | wave {wave+1}/{a.waves} | step {j+1}/{DECISIONS} | {overall:,}/{total:,} ({100*overall/total:.2f}%) | active={valid:,} | updates={agent.updates:,} | {(scheduled-s0)/max(.01,time.monotonic()-t0):.0f}/s',flush=True)
                write_json(a.out/'progress.json',dict(stage='train',expert=which+1,wave=wave+1,decision=j+1,scheduled_total=overall,scheduled_budget=total,expert_active=valid,updates=agent.updates))
                gpu_status(d,80)
        r=evaluate(c,base,dev,d,23513201,agent.a)
        if tuple(r['rank'])<tuple(best['rank']):
            best=r;bestwave=wave+1;beststate={k:v.detach().cpu().clone() for k,v in agent.a.state_dict().items()}
        history.append(dict(wave=wave+1,scheduled=scheduled,valid=valid,updates=agent.updates,validation=r,best_wave=bestwave))
        save_ck(ck,dict(spec=spec,agent=agent.state(),replay=rb.state(),wave=wave+1,scheduled=scheduled,valid=valid,credit=credit,history=history,best=best,beststate=beststate,bestwave=bestwave,rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if d.type=='cuda' else None))
        write_json(out/'history.json',history);print('VALIDATION',r['rank'],'BEST',best['rank'],flush=True)
    agent.a.load_state_dict(beststate);save_actor(agent.a,actorfile)
    r=dict(spec=spec,scheduled=scheduled,valid=valid,updates=agent.updates,selected_wave=bestwave,actor_sha=digest(actorfile),validation=best)
    write_json(final,r);return r

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--smoke',action='store_true');p.add_argument('--device',default='cuda');a=p.parse_args()
    a.out=Path(a.output).resolve();a.out.mkdir(parents=True,exist_ok=True);d=torch.device(a.device);assert d.type!='cuda' or torch.cuda.is_available(),'CUDA PyTorch required'
    a.envs=8 if a.smoke else 32768;a.waves=1 if a.smoke else 25;a.capacity=1024 if a.smoke else 1000000;a.ratio=32 if a.smoke else 512;a.batch=32 if a.smoke else 1024
    torch.set_num_threads(2);torch.manual_seed(2351300)
    if d.type=='cuda':
        free,total=torch.cuda.mem_get_info(d);assert free>=5*2**30,'Need at least 5 GiB free CUDA VRAM'
    c=json.loads(CAL.read_text());dev=bank(1 if a.smoke else 12,2351301);hold=bank(1 if a.smoke else 16,2351302)
    lock=a.out/'training_lock.json';spec=dict(version='v13-r1',smoke=a.smoke,device=str(d),cal_sha=digest(CAL),code_sha=digest(Path(__file__))+digest(Path(__file__).with_name('env_v13.py')),budget=2*a.envs*a.waves*DECISIONS)
    if lock.exists():assert json.loads(lock.read_text())==spec,'Existing output belongs to a different run'
    else:write_json(lock,spec)
    if (a.out/'TRAIN_COMPLETE.json').exists():
        q=json.loads((a.out/'TRAIN_COMPLETE.json').read_text())
        assert q['spec']==spec and (a.out/'matlab_inference_probe.json').is_file()
        for i in range(2):assert digest(a.out/f'expert{i}/actor.json')==q['experts'][i]['actor_sha']
        print('Training already completed; reusing verified actors.',flush=True);return
    bp=a.out/'base_selection.json'
    if bp.exists():base=json.loads(bp.read_text())['base']
    else:
        choices=[]
        for b in base_candidates(c):
            r=evaluate(c,b,dev,d,23513201);choices.append(dict(base=b,result=r));print('BASE',b['gainSet'],r['rank'],flush=True)
        chosen=min(choices,key=lambda x:tuple(x['result']['rank']));base=chosen['base'];write_json(bp,dict(base=base,candidates=choices))
    results=[train(a,d,c,base,dev,i) for i in range(2)]
    nets=[read_actor(a.out/f'expert{i}/actor.json',d).eval() for i in range(2)]
    mixtures=[]
    for lo,hi,rp,ra in [(0.,1.,1.,1.),(.15,.85,.8,.8),(.25,.75,1.,.65),(.15,.85,.65,1.),(.5,.5,1.,1.),(.1,.9,.5,.5)]:
        m=dict(low=[lo]*6,high=[hi]*6,rho=[rp]*3+[ra]*3)
        mixtures.append(dict(mix=m,validation=evaluate(c,base,dev,d,23513201,nets[0],nets[1],m)))
    mix=min(mixtures,key=lambda x:tuple(x['validation']['rank']))['mix']
    write_json(a.out/'fusion_selection.json',dict(mix=mix,candidates=mixtures))
    # Independent inference fixture for the MATLAB deployment loader.
    gen=np.random.default_rng(23513220); zz=gen.uniform(-1,1,(24,33)).astype(np.float32)
    zz[:,18:22]=-gen.uniform(0,1,(24,4)).astype(np.float32);zz[0,18:22]=0
    with torch.no_grad():
        oz=torch.tensor(zz,device=d); aa=nets[0](oz);bb=nets[1](oz);ab=mix_action(oz,aa,bb,mix)
        sc=c['gainAmplitude']*(((-oz[:,18:22].amin(1,keepdim=True))-c['gateStart'])/c['gateWidth']).clamp(0,1)
        gains=[(sc*x.clamp(-1,1)).exp().cpu().tolist() for x in (aa,bb,ab)]
    write_json(a.out/'matlab_inference_probe.json',dict(obs=zz.tolist(),gain2=gains[0],gain3=gains[1],gain4=gains[2],tolerance=3e-5))
    # Final surrogate holdout is used for reporting, not selection.
    h=dict(fixed=evaluate(c,base,hold,d,23513202),expert0=evaluate(c,base,hold,d,23513202,nets[0]),expert1=evaluate(c,base,hold,d,23513202,nets[1]),fusion=evaluate(c,base,hold,d,23513202,nets[0],nets[1],mix))
    write_json(a.out/'TRAIN_COMPLETE.json',dict(spec=spec,base=base,mix=mix,experts=results,holdout=h,scheduled=sum(r['scheduled'] for r in results),valid=sum(r['valid'] for r in results),updates=sum(r['updates'] for r in results)))
    print('TRAIN COMPLETE',flush=True)
if __name__=='__main__':main()
