"""Production training candidate, with fixed validation/locked new holdout.
No real-flight interface. Run from anywhere; outputs default under repository root.
"""
import argparse, csv, hashlib, json, math, os, time, subprocess
from pathlib import Path
import numpy as np
import torch
from train import ROOT, OBS, ACT, STEPS, SUB, actor, save_actor, csvout
from env_v084 import EnvV084
from engine_v083 import FastTD3, PackedReplay

LEVELS=(0.,.4,.55,.6,.75,.9,1.)
SEEDS=(2358401,2358402,2358403)
VERSION='v084-r1'
def write_json(p,v):
    t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(v,indent=2,allow_nan=False),encoding='utf-8');os.replace(t,p)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def sync(d):
    if d.type=='cuda':torch.cuda.synchronize(d)
def read_actor(path,d):
    data=json.loads(path.read_text()); layers=data['layers']; net=actor(len(layers[0]['bias'])).to(d)
    with torch.no_grad():
        for m,l in zip((m for m in net if isinstance(m,torch.nn.Linear)),layers):
            m.weight.copy_(torch.tensor(l['weight'],device=d));m.bias.copy_(torch.tensor(l['bias'],device=d))
    return net

def make_bank(nper,seed):
    r=np.random.default_rng(seed); rows=[]
    for loss in LEVELS:
        for i in range(nper):
            rows.append([i%4,loss,float(r.uniform(3,6)),1+(i//4)%2,float(r.uniform(1.08,1.32)),*map(float,r.uniform(-1,1,3)*[.35,.35,.12])])
    return rows

def tensors(rows,d):
    x=torch.tensor(rows,dtype=torch.float32,device=d)
    return x[:,0].long(),x[:,1],x[:,2],x[:,3].long(),x[:,4:5],x[:,5:8]

@torch.no_grad()
def evaluate(net,rows,seed,d,mode='td3',W=None):
    # strict allocator, full FP32, same plant/noise for all compared controllers.
    e=EnvV084(len(rows),d,fast=False);o=e.reset_domain(seed,bank=tensors(rows,d))
    for _ in range(STEPS//SUB):
        act=net(o) if mode=='td3' else torch.zeros((len(rows),ACT),device=d)
        o,_,_=e.step(act,mode,W);o=torch.nan_to_num(o)
    m=e.metrics();g=e.ground.cpu().numpy();bad=e.failed.cpu().numpy();z=e.min_z.cpu().numpy()
    out=[]
    for i,r in enumerate(rows):
        rm=float(m[i,1]);strict=bool(g[i] or bad[i] or not math.isfinite(rm))
        out.append(dict(case=i+1,loss=r[1],numerical_failure=bool(bad[i]),ground=bool(g[i]),strict_failure=strict,rmse_m=rm if math.isfinite(rm) else None,min_z_m=float(z[i]) if math.isfinite(float(z[i])) else None))
    return out

def rank(rows):
    fault=[r for r in rows if r['loss']>0]; healthy=[r for r in rows if r['loss']==0]
    # Predeclared lexicographic safety-first rule. Failure penalty only for ranking.
    def cost(r):return 10. if r['strict_failure'] or r['rmse_m'] is None else min(r['rmse_m'],10.)
    v=sorted([cost(r) for r in fault],reverse=True)
    return (sum(r['strict_failure'] for r in rows),float(np.mean(v)),float(np.mean(v[:max(1,math.ceil(.2*len(v)))])),float(np.mean([cost(r) for r in healthy])))

def summary(rows):
    out=[]
    for loss in LEVELS:
        rr=[r for r in rows if r['loss']==loss];good=[r['rmse_m'] for r in rr if not r['strict_failure'] and r['rmse_m'] is not None]
        out.append(dict(loss=loss,cases=len(rr),strict_pass=len(good),ground=sum(r['ground'] for r in rr),numerical_failures=sum(r['numerical_failure'] for r in rr),success_rmse_m=float(np.mean(good)) if good else None))
    return out

def save_ck(p,z):
    t=p.with_suffix('.tmp');torch.save(z,t);os.replace(t,p)

def preflight(a,d,old):
    # Device-specific check before expensive allocations/training. Does not use holdout.
    torch.manual_seed(23584000);e=EnvV084(8,d,fast=a.allocator=='fast');o=e.reset_domain(23584000,2)
    assert o.shape==(8,OBS) and bool(torch.isfinite(o).all()),'invalid observations'
    ag=FastTD3(d,precision=a.precision)
    if old:
        ag.a.load_state_dict(read_actor(old,d).state_dict());ag.at.load_state_dict(ag.a.state_dict())
    rb=PackedReplay(128,d)
    for _ in range(8):
        with torch.no_grad():
            act=ag.forward(ag.a,o);x=e.x.clone();k=e.k;bn,br,bd=e.branch(act)
            assert e.k==k and torch.equal(e.x,x),'counterfactual state restoration failed'
            nxt,r,done=e.step(act);assert bool(torch.isfinite(r).all()) and bool(torch.isfinite(nxt).all()),'nonfinite smoke rollout'
            rb.add(o,act,r,nxt,done);o=nxt
    for _ in range(2):assert math.isfinite(float(ag.update(rb.sample(32)).cpu())),'nonfinite preflight gradient'
    if d.type=='cuda':
        sync(d);free,total=torch.cuda.mem_get_info(d);print(f'CUDA free {free/2**30:.2f} / {total/2**30:.2f} GiB',flush=True)
        if a.envs>=131072 and free<5*2**30:raise RuntimeError('Less than 5 GiB free CUDA memory; close other GPU applications before starting.')
    print('Preflight: actor, rollout, branch, replay and 2 gradient updates passed.',flush=True)

def gpu_status(d,limit):
    if d.type!='cuda':return
    def query():
        try:
            x=subprocess.check_output(['nvidia-smi','-i',str(d.index or 0),'--query-gpu=temperature.gpu,power.draw,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=4).strip().split(',')
            return tuple(float(v.strip()) for v in x)
        except (OSError,ValueError,subprocess.SubprocessError):return None
    q=query()
    if q is None:return
    print(f'GPU {q[0]:.0f} C, {q[1]:.1f} W, activity {q[2]:.0f}%',flush=True)
    if limit>0 and q[0]>=limit:
        print('GPU temperature threshold reached; cooling pause. Ctrl+C stops the run at the last saved wave.',flush=True)
        while q is not None and q[0]>limit-5:
            time.sleep(10);q=query()

def train_one(a,d,out,seed,val,old):
    out.mkdir(parents=True,exist_ok=True);ck=out/'checkpoint.pt';donefile=out/'completed.json'
    spec=dict(version=VERSION,profile=a.profile,seed=seed,envs=a.envs,waves=a.waves,capacity=a.capacity,batch_size=a.batch_size,ratio=a.ratio,precision=a.precision,allocator=a.allocator,branch_every=a.branch_every,device=str(d),validation_seed=a.val_seed,old_sha=sha(old) if old else None)
    if donefile.exists():
        z=json.loads(donefile.read_text());assert z['spec']==spec,'completed config mismatch';assert sha(out/'actor.json')==z['actor_sha'],'actor checksum mismatch';return z
    torch.manual_seed(seed);ag=FastTD3(d,precision=a.precision);rb=PackedReplay(a.capacity,d);e=EnvV084(a.envs,d,fast=a.allocator=='fast');best=None;beststate=None;bestwave=0;start=0;credit=0;scheduled=valid=synthetic=0;history=[]
    if old:
        pretrained=read_actor(old,d);ag.a.load_state_dict(pretrained.state_dict());ag.at.load_state_dict(ag.a.state_dict());del pretrained
    if ck.exists():
        z=torch.load(ck,map_location='cpu',weights_only=False);assert z['spec']==spec,'checkpoint config mismatch';ag.load(z['agent']);rb.load(z['replay']);best=z['best'];beststate=z['beststate'];bestwave=z.get('bestwave',0);start=z['wave'];credit=z['credit'];scheduled=z['scheduled'];valid=z['valid'];synthetic=z['synthetic'];history=z['history'];torch.set_rng_state(z['rng']);
        if d.type=='cuda':torch.cuda.set_rng_state_all(z['cuda_rng'])
        del z
    # Initial actor is a valid candidate on validation only, never on holdout.
    if best is None:
        best=rank(evaluate(ag.a,val,a.val_seed,d));beststate={k:v.detach().cpu().clone() for k,v in ag.a.state_dict().items()};save_actor(ag.a,out/'actor.json')
    t0=time.perf_counter();s0=scheduled;v0=valid;u0=ag.updates
    for wave in range(start,a.waves):
        stage=min(2,3*wave//a.waves);o=e.reset_domain(seed*1000+wave,stage);loss=None
        for j in range(STEPS//SUB):
            with torch.no_grad():
                live=~e.strict_failed(); idx=live.nonzero(as_tuple=True)[0]
                noise=.20-.08*wave/max(a.waves-1,1)
                act=(ag.forward(ag.a,o)+noise*torch.randn((a.envs,ACT),device=d)).clamp(-1,1)
                if a.branch_every and j%a.branch_every==0 and idx.numel():
                    alt=(act+.35*torch.randn_like(act)).clamp(-1,1);bn,br,bd=e.branch(alt)
                    rb.add(o[idx],alt[idx],br[idx],torch.nan_to_num(bn[idx]),bd[idx]);synthetic+=idx.numel()
                nxt,r,end=e.step(act)
                rb.add(o[idx],act[idx],r[idx],torch.nan_to_num(nxt[idx]),end[idx]);o=torch.nan_to_num(nxt);scheduled+=a.envs;valid+=idx.numel();credit+=idx.numel()
            # Keep fixed update ratio based on valid MAIN experiences, not failed padding.
            if rb.size>=a.batch_size:
                while credit>=a.ratio:
                    loss=ag.update(rb.sample(a.batch_size));credit-=a.ratio
            if j==0 or (j+1)%10==0:
                sync(d);secs=max(time.perf_counter()-t0,1e-6)
                if loss is not None and not math.isfinite(float(loss.cpu())):raise RuntimeError('nonfinite loss; checkpoint not advanced')
                print(f'seed={seed} wave={wave+1}/{a.waves} decision={j+1}/120 scheduled={scheduled} valid={valid} updates={ag.updates} speed={(scheduled-s0)/secs:.0f}/s',flush=True)
                write_json(out/'progress.json',dict(wave=wave+1,decision=j+1,scheduled=scheduled,valid=valid,updates=ag.updates,scheduled_per_s=(scheduled-s0)/secs,valid_per_s=(valid-v0)/secs,updates_per_s=(ag.updates-u0)/secs));gpu_status(d,a.gpu_temp_limit)
        # Evaluate with canonical allocator; not the faster approximate reward implementation.
        r=rank(evaluate(ag.a,val,a.val_seed,d)); improved=r<tuple(best)
        if improved:best=r;bestwave=wave+1;beststate={k:v.detach().cpu().clone() for k,v in ag.a.state_dict().items()};save_actor(ag.a,out/'actor.json')
        history.append([wave+1,stage,scheduled,valid,synthetic,ag.updates,*r,*best,float(loss.cpu()) if loss is not None else None]);csvout(out/'history.csv',['wave','stage','scheduled','valid','counterfactual','updates','failures','penalty_rmse','tail20','healthy','best_failures','best_penalty_rmse','best_tail20','best_healthy','critic_loss'],history)
        save_ck(ck,dict(spec=spec,agent=ag.state(),replay=rb.state(),wave=wave+1,credit=credit,scheduled=scheduled,valid=valid,synthetic=synthetic,history=history,best=best,beststate=beststate,bestwave=bestwave,rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if d.type=='cuda' else None));print('VALIDATION',seed,wave+1,r,'BEST',best,flush=True)
    ag.a.load_state_dict(beststate);save_actor(ag.a,out/'actor.json');vr=evaluate(ag.a,val,a.val_seed,d)
    result=dict(spec=spec,rank=rank(vr),selected_wave=bestwave,actor_sha=sha(out/'actor.json'),scheduled=scheduled,valid=valid,counterfactual=synthetic,updates=ag.updates,validation=summary(vr));write_json(donefile,result);return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--profile',choices=['smoke','full'],default='full');p.add_argument('--device',default='cuda');p.add_argument('--envs',type=int);p.add_argument('--waves',type=int);p.add_argument('--seeds',type=int,nargs='+');p.add_argument('--capacity',type=int);p.add_argument('--batch-size',type=int);p.add_argument('--ratio',type=int);p.add_argument('--precision',choices=['fp32','tf32'],default='fp32');p.add_argument('--allocator',choices=['strict','fast'],default='strict');p.add_argument('--branch-every',type=int,default=4);p.add_argument('--output');p.add_argument('--old-actor',default=str(ROOT/'runs/full/evaluation/actor.json'));p.add_argument('--scratch',action='store_true');p.add_argument('--gpu-temp-limit',type=float,default=80);a=p.parse_args();sm=a.profile=='smoke';a.envs=a.envs or (8 if sm else 131072);a.waves=a.waves or (3 if sm else 6);a.seeds=a.seeds or ([SEEDS[0]] if sm else list(SEEDS));a.capacity=a.capacity or (4096 if sm else 2000000);a.batch_size=a.batch_size or (64 if sm else 1024);a.ratio=a.ratio or (128 if sm else 128);a.val_seed=23584022+int(sm)*100;assert a.waves>=3 and min(a.envs,a.capacity,a.batch_size,a.ratio)>0 and a.capacity>=max(a.envs,a.batch_size) and a.branch_every>=0 and len(set(a.seeds))==len(a.seeds)
    d=torch.device(a.device);assert d.type!='cuda' or torch.cuda.is_available(),'CUDA unavailable';torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    old=None if a.scratch else Path(a.old_actor);assert old is None or old.is_file(),f'old actor missing: {old}; use --scratch explicitly if desired'
    out=Path(a.output or ROOT/'runs'/('v084_smoke' if sm else 'v084_full'));out.mkdir(parents=True,exist_ok=True);val=make_bank(4 if sm else 32,a.val_seed);test_seed=23584033+int(sm)*100
    manifest=dict(version=VERSION,profile=a.profile,envs=a.envs,waves=a.waves,seeds=a.seeds,capacity=a.capacity,batch_size=a.batch_size,ratio=a.ratio,precision=a.precision,allocator=a.allocator,branch_every=a.branch_every,device=str(d),old_sha=sha(old) if old else None,val_seed=a.val_seed,test_seed=test_seed)
    mf=out/'manifest.json'
    if mf.exists():assert json.loads(mf.read_text())==manifest,'output config changed; choose a new output'
    else:write_json(mf,manifest)
    csvout(out/'validation_bank.csv',['rotor_zero_based','loss','fault_time','trajectory','mass','wind_x','wind_y','wind_z'],val)
    print('CONFIG',manifest,flush=True)
    preflight(a,d,old)
    results=[]
    for seed in a.seeds:results.append(train_one(a,d,out/f'seed_{seed}',seed,val,old))
    ordered=sorted(results,key=lambda r:(tuple(r['rank']),r['spec']['seed']));win=ordered[0];winner=out/f"seed_{win['spec']['seed']}"/'actor.json';lock=dict(winner=win['spec']['seed'],sha=sha(winner),rank=win['rank'],candidates=[dict(seed=r['spec']['seed'],rank=r['rank'],sha=r['actor_sha']) for r in ordered]);lf=out/'selection_lock.json'
    if lf.exists():assert json.loads(lf.read_text())==lock,'selection lock mismatch'
    else:write_json(lf,lock)
    if (out/'REPORT.md').exists():print('Already evaluated; existing REPORT.md retained.',flush=True);return
    ev=out/'evaluation';ev.mkdir(exist_ok=True);(ev/'actor.json').write_bytes(winner.read_bytes());test=make_bank(4 if sm else 64,test_seed);csvout(ev/'test_bank.csv',['rotor_zero_based','loss','fault_time','trajectory','mass','wind_x','wind_y','wind_z'],test)
    net=read_actor(winner,d);policies=[('fixed_advanced',net,'fixed',None),('td3_v084',net,'td3',None)]
    if old:policies.append(('td3_v05_advanced',read_actor(old,d),'td3',None))
    wp=ROOT/'runs/full/evaluation/cem_policy.csv'
    if wp.exists():policies.append(('cem_existing_advanced',net,'cem',torch.tensor(np.loadtxt(wp,delimiter=','),dtype=torch.float32,device=d)))
    allresults={};report=['# v0.8 second-generation experiment','',f'Profile: {a.profile}; winner: {lock["winner"]}; selected wave: {win.get("selected_wave",0)} (0 = initial actor); all controllers use identical v0.7.4 advanced architecture, same fresh holdout and strict allocator.','',f'Scheduled main decisions: {sum(r["scheduled"] for r in results)}; valid main: {sum(r["valid"] for r in results)}; counterfactual: {sum(r["counterfactual"] for r in results)}; gradient updates: {sum(r["updates"] for r in results)}.','', '| Loss | Controller | Strict pass / cases | Ground crossings | Numerical failures | Success-only RMSE (m) |','|---:|---|---:|---:|---:|---:|']
    for name,net,mode,W in policies:
        rr=evaluate(net,test,test_seed,d,mode,W);allresults[name]=summary(rr);csvout(ev/(name+'.csv'),list(rr[0]),[list(r.values()) for r in rr]);
        for z in allresults[name]:
            rm='NA' if z['success_rmse_m'] is None else f"{z['success_rmse_m']:.6f}"
            report.append(f"| {z['loss']:.0%} | {name} | {z['strict_pass']}/{z['cases']} | {z['ground']} | {z['numerical_failures']} | {rm} |")
    write_json(ev/'summary.json',allresults);report+=['','If selected wave is 0, the initial policy won validation; this does not establish an improvement from retraining. Strict pass = no original numerical failure and no sampled ground crossing. RMSE is conditional on pass and not comparable across different surviving sets. No real-flight or new MATLAB/Simulink validation. Idealized wrench sensor. Full failure may be physically infeasible with this controller. Smoke is functional evidence only.']
    tmp=out/'REPORT.tmp';tmp.write_text('\n'.join(report)+'\n',encoding='utf-8');os.replace(tmp,out/'REPORT.md');print('\n'.join(report),flush=True)
if __name__=='__main__':main()
