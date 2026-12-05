"""Frozen actor optimization, candidate-major batches and independent banks."""
import argparse,itertools,json,math,shutil,time,csv
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from train import ROOT,ACT,STEPS,SUB,actor,save_actor,csvout
from run_v084 import read_actor,tensors,sha,rank,write_json
from env_v084 import EnvV084
from study_v092 import bank,LEVELS,HEADER,BASE,HARD,SOFT,Supervisor
FEATURES=('loss_est','loss_rate','position_error','velocity_error','tilt','body_rate','motor_load','thrust_reserve_risk','actor_disagreement')
def static(name,w):
    w=np.broadcast_to(np.asarray(w,float),(ACT,3)).copy();assert np.all(w>=0) and np.allclose(w.sum(1),1)
    return dict(name=name,kind='static',weights=w.tolist())
def logits(w):
    w=np.maximum(np.array(w),.005);return np.clip(np.log(w[:,:2]/w[:,2:]),-6,6).ravel()
def config(name,v,mask):
    z=np.array(v[:2*ACT]).reshape(ACT,2)
    if mask:return dict(name=name,kind='dynamic',bias=z.tolist(),features=list(mask),coef=np.array(v[2*ACT:]).reshape(len(mask),2).tolist(),rate=.35)
    z=np.c_[z,np.zeros(ACT)];w=np.exp(z-z.max(1,keepdims=True));return static(name,w/w.sum(1,keepdims=True))
class Mixer:
    def __init__(self,cs,n,d):
        B=len(cs);self.n=n;self.B=B;self.prev=torch.zeros((B,n),device=d);self.bias=torch.zeros((B,ACT,2),device=d);self.coef=torch.zeros((B,len(FEATURES),2),device=d);self.w=torch.zeros((B,n,ACT,3),device=d);self.dyn=[];self.legacy=[]
        for i,c in enumerate(cs):
            if c['kind']=='static':self.w[i]=torch.tensor(c['weights'],device=d)
            elif c['kind']=='dynamic':
                self.dyn.append(i);self.bias[i]=torch.tensor(c['bias'],device=d);self.w[i]=torch.cat([self.bias[i],torch.zeros((ACT,1),device=d)],1).softmax(1)
                for f,v in zip(c['features'],c['coef']):self.coef[i,FEATURES.index(f)]=torch.tensor(v,device=d)
            else:self.legacy.append((i,Supervisor(c,n,d)))
        self.pure=[(i,int(np.argmax(c['weights'][0]))) for i,c in enumerate(cs) if c['kind']=='static' and np.all(np.array(c['weights'])==np.array(c['weights'][0])) and max(c['weights'][0])==1.];self.idx=torch.tensor(self.dyn,device=d,dtype=torch.long);self.ws=torch.zeros_like(self.w);self.wc=torch.zeros((B,n,1,1),device=d)
    def step(self,e,o,old,new):
        B,n=self.B,self.n;a=old(o).reshape(B,n,ACT).clamp(-1,1);b=new(o).reshape(B,n,ACT).clamp(-1,1);loss=(1-e.eta.min(1).values).clamp(0,1).reshape(B,n)
        if self.dyn:
            r,rv=e.ref();x=e.x;f=e.f;eta=e.eta
            feat=torch.stack([loss.flatten(),((loss-self.prev).abs()/.2).clamp(0,1).flatten(),(r-x[:,:3]).norm(dim=1).div(2).clamp(0,1),(rv-x[:,3:6]).norm(dim=1).div(3).clamp(0,1),x[:,6:8].abs().max(1).values.div(1.15).clamp(0,1),x[:,9:11].norm(dim=1).div(5).clamp(0,1),f.max(1).values.div(7).clamp(0,1),(1-(((eta*7).sum(1)*x[:,6].cos().clamp_min(0)*x[:,7].cos().clamp_min(0)/(1.2*9.81)-1)/(28/(1.2*9.81)-1))).clamp(0,1),(a-b).abs().mean(-1).mul(.5).flatten()],1).reshape(B,n,-1)
            feat=torch.nan_to_num(feat,nan=0.,posinf=1.,neginf=0.);i=self.idx;z=self.bias[i,None,:,:]+torch.einsum('bnf,bfj->bnj',feat[i],self.coef[i])[:,:,None,:];target=torch.cat([z,torch.zeros_like(z[...,:1])],-1).softmax(-1);self.w[i]=.65*self.w[i]+.35*target
        self.prev=loss.clone();sc=.72*((loss-.045)/.28).clamp(0,1)[...,None];g=self.w[...,0]*(sc*a).exp()+self.w[...,1]*(sc*b).exp()+self.w[...,2]
        act=torch.where(sc>1e-7,g.clamp_min(1e-8).log()/sc.clamp_min(1e-7),0.).clamp(-1,1)
        for i,j in self.pure:act[i]=a[i] if j==0 else b[i] if j==1 else 0.
        for i,s in self.legacy:
            sl=slice(i*n,(i+1)*n);act[i]=s.step(SimpleNamespace(eta=e.eta[sl],x=e.x[sl]),o[sl],lambda _:a[i],lambda _:b[i])
        active=((sc[...,0]>0)&~e.strict_failed().reshape(B,n))[:,:,None,None];self.ws+=self.w*active;self.wc+=active
        return act.reshape(B*n,ACT)
@torch.no_grad()
def evaluate(cs,rows,noise,d,old,new):
    B,n=len(cs),len(rows);e=EnvV084(B*n,d,fast=False);o=e.reset_domain(0,bank=tensors(rows*B,d));e.noise=noise.repeat(B,1,1);mix=Mixer(cs,n,d);slew=torch.zeros(B*n,device=d);last=e.gain.clone()
    for _ in range(STEPS//SUB):
        act=mix.step(e,o,old,new);active=~e.strict_failed();o,_,_=e.step(act);o=torch.nan_to_num(o);slew+=(e.gain-last).abs().mean(1)*active;last=e.gain.clone()
    m=e.metrics();g=e.ground.cpu().numpy();bad=e.failed.cpu().numpy();z=e.min_z.cpu().numpy();sv=(slew/(STEPS//SUB)).cpu().numpy();ws=mix.ws.sum(1)/mix.wc.sum(1).clamp_min(1);out=[]
    for j,c in enumerate(cs):
        rr=[]
        for i,r in enumerate(rows):
            k=j*n+i;rm=float(m[k,1]);s=float(sv[k]);sat=float(m[k,4]);alt=float(z[k]);rr.append(dict(case=i+1,loss=r[1],numerical_failure=bool(bad[k]),ground=bool(g[k]),strict_failure=bool(g[k] or bad[k] or not math.isfinite(rm)),rmse_m=rm if math.isfinite(rm) else None,min_z_m=alt if math.isfinite(alt) else None,gain_slew=s if math.isfinite(s) else 10.,saturation=sat if math.isfinite(sat) else 1.))
        out.append((rr,ws[j].cpu().tolist() if c['kind'] in ('static','dynamic') else None))
    return out
def score(rr):return (*rank(rr),float(np.mean([r['gain_slew'] for r in rr])),float(np.mean([r['saturation'] for r in rr])))
def noise_bank(n,seed,d):return torch.randn((STEPS,n,4),device=d,generator=torch.Generator(device=d).manual_seed(seed)).transpose(0,1).contiguous()
def main():
    p=argparse.ArgumentParser();p.add_argument('--device',default='cuda');p.add_argument('--profile',choices=['full','smoke'],default='full');p.add_argument('--run',default=str(ROOT/'runs/v084_full'));p.add_argument('--old',default=str(ROOT/'runs/full/evaluation/actor.json'));p.add_argument('--output');p.add_argument('--synthetic',action='store_true');p.add_argument('--max-envs',type=int,default=8192);a=p.parse_args();sm=a.profile=='smoke';assert not a.synthetic or sm
    d=torch.device(a.device);torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;assert d.type!='cuda' or torch.cuda.is_available();assert a.max_envs>=(26 if sm else 832), 'max-envs must accommodate at least one full bank'
    out=Path(a.output or ROOT/'runs'/('v092_opt_smoke' if sm else 'v092_optimized'));out.mkdir(parents=True,exist_ok=False)
    if a.synthetic:
        torch.manual_seed(235921);old=actor().to(d);new=actor().to(d);save_actor(old,out/'actor_v05.json');save_actor(new,out/'actor_v084.json')
    else:
        run=Path(a.run);po=Path(a.old);pn=run/'evaluation/actor.json';m=json.loads((run/'manifest.json').read_text());lock=json.loads((run/'selection_lock.json').read_text());assert (run/'REPORT.md').is_file() and sha(pn)==lock['sha'] and sha(po)==m['old_sha'],'Model hash mismatch';assert sm or m['profile']=='full';shutil.copyfile(po,out/'actor_v05.json');shutil.copyfile(pn,out/'actor_v084.json');old=read_actor(po,d);new=read_actor(pn,d)
    old.eval().requires_grad_(False);new.eval().requires_grad_(False);rng=np.random.default_rng(23592101);seeds=[23592111,23592122,23592133];screen=bank(1 if sm else 8,seeds[0]);val=bank(2 if sm else 32,seeds[1]);no=noise_bank(len(screen),seeds[0],d);nv=noise_bank(len(val),seeds[1],d)
    csvout(out/'screen_bank.csv',HEADER,screen);csvout(out/'validation_bank.csv',HEADER,val)
    q=2 if sm else 20;sc=(1,6) if sm else (4,48);fc=(1,3) if sm else (2,24);cc=(1,4) if sm else (4,48)
    manifest=dict(version='v092-opt-r1',profile=a.profile,synthetic=a.synthetic,device=str(d),old_sha=sha(out/'actor_v05.json'),new_sha=sha(out/'actor_v084.json'),seeds=seeds,features=list(FEATURES),grid_divisions=q,static_cem=sc,feature_cem=fc,combined_cem=cc,max_envs=a.max_envs,ranking=['strict failures','fault penalized mean','fault penalized worst 20%','healthy penalized mean','gain slew','saturation'],screen_cases=len(screen),validation_cases=len(val),test_cases=len(LEVELS)*(2 if sm else 64),noise='shared per bank per candidate',failure_penalty=10,script_sha=sha(Path(__file__)),plant_sha=sha(Path(__file__).with_name('env_v084.py')))
    write_json(out/'manifest.json',manifest);t0=time.monotonic();count=0;rollouts=0;history=[]
    screen_n=(q+1)*(q+2)//2+sc[0]*sc[1]+len(FEATURES)*fc[0]*fc[1]+(2 if sm else 5)*cc[0]*cc[1]+len(BASE)+1+len(SOFT);planned=screen_n*len(screen)+(4+3+3+len(FEATURES)+6+3)*len(val)+8*manifest['test_cases']
    def run_batch(cs,rows,noise,stage,save=False):
        nonlocal count,rollouts
        ret=[];chunk=max(1,a.max_envs//len(rows));print(f'BEGIN {stage}: {len(cs)} policies x {len(rows)} cases; max {chunk} policies/batch',flush=True)
        for k in range(0,len(cs),chunk):
            batch=cs[k:k+chunk]
            for c,(rr,w) in zip(batch,evaluate(batch,rows,noise,d,old,new)):
                rec=dict(config=c,rank=score(rr),mean_weights=w,stage=stage);ret.append(rec);history.append(rec)
                if save:csvout(out/(stage+'_'+c['name']+'.csv'),list(rr[0]),[list(r.values()) for r in rr])
            count+=len(batch);rollouts+=len(batch)*len(rows);elapsed=time.monotonic()-t0;speed=rollouts/max(elapsed,1e-6);eta=max(0,planned-rollouts)/speed;write_json(out/'progress.json',dict(stage=stage,policies=count,rollouts=rollouts,elapsed_s=elapsed,rollouts_per_s=speed,estimated_remaining_s=eta,planned_upper_rollouts=planned));print(f'{stage}: {min(k+len(batch),len(cs))}/{len(cs)}; rollouts {rollouts:,}/{planned:,} (upper plan); {speed:.1f}/s; ETA ~{eta/60:.1f} min',flush=True)
        write_json(out/'search_history.json',history);return ret
    take=lambda rs,k:sorted(rs,key=lambda r:(r['rank'],r['config']['name']))[:k]
    best=lambda rs:take(rs,1)[0]
    grid=[static(f'grid_{i}_{j}',[i/q,j/q,(q-i-j)/q]) for i in range(q+1) for j in range(q+1-i)];gr=run_batch(grid,screen,no,'grid');v0=logits(best(gr)['config']['weights']);serial=0
    def cem(prefix,start,mask,budget):
        nonlocal serial
        rounds,pop=budget;mu=np.array(start);sd=np.ones_like(mu)*1.5;rs=[];single=prefix.startswith("feature_");local=np.random.default_rng(23592102) if single else rng
        for _ in range(rounds):
            vv=np.clip(mu+local.normal(size=(pop,len(mu)))*sd,-6,6);vv[0]=mu;vv[1]=start;cs=[]
            if single:vv[:,:2*ACT]=start[:2*ACT]
            elif pop>=8:vv[-pop//4:]=local.uniform(-6,6,size=(pop//4,len(mu)))
            for v in vv:
                serial+=1;cs.append(config(f'{prefix}_{serial:05d}',v,mask))
            rr=run_batch(cs,screen,no,prefix);rs.extend(rr);idx=sorted(range(pop),key=lambda i:(rr[i]['rank'],i))[:max(2,pop//4)];elite=vv[idx];mu=.3*mu+.7*elite.mean(0);sd=np.maximum(.15,.3*sd+.7*elite.std(0))
        return rs
    st=cem('channel',v0,(),sc);v=logits(best(gr+st)['config']['weights']);singles=[]
    for f in FEATURES:singles.append(best(cem('feature_'+f,np.r_[v,0.,0.],(f,),fc)))
    singles=take(singles,len(singles));top=[r['config']['features'][0] for r in singles[:3]];masks=[tuple(top),FEATURES] if sm else [*itertools.combinations(top,2),tuple(top),FEATURES];comb=[];coef={r['config']['features'][0]:r['config']['coef'][0] for r in singles}
    for i,mask in enumerate(masks):comb.extend(cem('combined'+str(i),np.r_[v,np.array([coef[f] for f in mask]).ravel()],mask,cc))
    legacy=run_batch(BASE+[HARD]+SOFT,screen,no,'legacy_screen');short=take(gr,3)+take(st,3)+singles+take(comb,6)+take([r for r in legacy if r['config']['kind']=='blend'],3);cs=BASE+[HARD]+[r['config'] for r in short];vr=run_batch(cs,val,nv,'validation',True);winner=best(vr);fusion=best([r for r in vr if r['config']['kind'] in ('static','dynamic','blend')]);families={family:best([r for r in vr if r['config']['name'].startswith(prefix) or (family=='dynamic' and r['config']['kind']=='dynamic')]) for family,prefix in [('global','grid_'),('channel','channel_'),('dynamic','__unused__'),('legacy_blend','blend_')]};write_json(out/'selection_lock.json',dict(manifest_sha=sha(out/'manifest.json'),selected=winner,best_fusion=fusion,family_winners=families,validation=vr,feature_screen=singles));print('LOCKED',winner['config']['name'],fusion['config']['name'],flush=True)
    test=bank(2 if sm else 64,seeds[2]);nt=noise_bank(len(test),seeds[2],d);csvout(out/'test_bank.csv',HEADER,test);testcs=list({c['name']:c for c in BASE+[HARD]+[r['config'] for r in families.values()]}.values());tr=run_batch(testcs,test,nt,'test',True)
    report=['# v0.9.2 optimized frozen-policy fusion','',f'Profile: {a.profile}; synthetic: {a.synthetic}; locked overall: {winner["config"]["name"]}; locked fusion: {fusion["config"]["name"]}.',f'Screen/validation/test cases per policy: {len(screen)}/{len(val)}/{len(test)}. Policy-bank evaluations: {count}; rollouts: {rollouts}; gradient updates: 0.','',f'Best fusion config: `{json.dumps(fusion["config"],separators=(",",":"))}`','', 'Validation-locked family winners: '+', '.join(f'{k}={r["config"]["name"]}' for k,r in families.items()),'','| Controller | Strict pass/cases | Penalized cost | Worst 20% cost | Gain slew | Motor saturation |','|---|---:|---:|---:|---:|---:|']
    for r in tr:
        k=r['rank'];report.append(f'| {r["config"]["name"]} | {len(test)-k[0]}/{len(test)} | {k[1]:.6f} | {k[2]:.6f} | {k[4]:.6f} | {k[5]:.6f} |')
    def read(c):
        with (out/('test_'+c['name']+'.csv')).open(newline='') as f:return list(csv.DictReader(f))
    report+=['','| Loss | Controller | Strict pass/cases | Ground | Numerical | Pass-only RMSE (m) |','|---:|---|---:|---:|---:|---:|']
    for c in testcs:
        rr=read(c)
        for loss in LEVELS:
            group=[r for r in rr if float(r['loss'])==loss];good=[float(r['rmse_m']) for r in group if r['strict_failure']=='False'];rm=f'{np.mean(good):.6f}' if good else 'NA';report.append(f'| {loss:.0%} | {c["name"]} | {len(good)}/{len(group)} | {sum(r["ground"]=="True" for r in group)} | {sum(r["numerical_failure"]=="True" for r in group)} | {rm} |')
    report+=['','| Baseline | Fusion-only pass | Baseline-only pass | Both pass | Paired common-pass RMSE delta (m) |','|---|---:|---:|---:|---:|'];fr=read(fusion['config'])
    for c in BASE+[HARD]:
        br=read(c);pairs=list(zip(fr,br));both=[float(x['rmse_m'])-float(y['rmse_m']) for x,y in pairs if x['strict_failure']==y['strict_failure']=='False'];fo=sum(x['strict_failure']=='False' and y['strict_failure']=='True' for x,y in pairs);bo=sum(x['strict_failure']=='True' and y['strict_failure']=='False' for x,y in pairs);delta=f'{np.mean(both):.6f}' if both else 'NA';report.append(f'| {c["name"]} | {fo} | {bo} | {len(both)} | {delta} |')
    wr=next(r for r in tr if r['config']['name']==fusion['config']['name']);report+=['','Gate-active mean weights of best fusion on test (old/new/fixed; null for legacy blend):',f'`{json.dumps(wr["mean_weights"] ,separators=(",",":"))}`'];report+=['','Feature screening ranks (fixed channel intercepts, matched coefficient draws; screen only, not causal importance):','']+[f'- {r["config"]["features"][0]}: {r["rank"]}' for r in singles]+['','Separate screening, validation and test seeds; no retuning on test. Overall winner may be a single controller; the best fusion-family candidate may degenerate to a single policy. Strict FP32 allocator. Dynamic feature coefficients shared across channels, independent channel intercepts. Motor load is a thrust proxy; thrust reserve risk uses nominal mass. Gain slew uses active intervals divided by full horizon; saturation is allocator command saturation. Failure-penalized cost is not physical RMSE. Weight averaging does not prove stability. Full failure, real flight and MATLAB/Simulink fusion parity remain unverified. Synthetic/smoke runs are functional evidence only.'];(out/'REPORT.md').write_text('\n'.join(report)+'\n',encoding='utf-8');write_json(out/'progress.json',dict(stage='complete',policies=count,rollouts=rollouts,elapsed_s=time.monotonic()-t0,estimated_remaining_s=0));print('COMPLETE',out,flush=True)
if __name__=='__main__':main()
