"""Project 235: batched known-model simulation + TD3, no real-flight interface."""
import argparse, csv, json, math, random, time, hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn

ROOT=Path(__file__).resolve().parents[1]
DT=.025; STEPS=480; SUB=4; OBS=33; ACT=6
class Env:
    def __init__(self,n,device):
        self.n=n; self.d=device; self.mass=1.2; self.wind=0.
        self.B=self.tensor([[1,1,1,1],[.19/math.sqrt(2)]*2+[-.19/math.sqrt(2)]*2,[-.19/math.sqrt(2),.19/math.sqrt(2),.19/math.sqrt(2),-.19/math.sqrt(2)],[.018,-.018,.018,-.018]])
        self.BI=torch.linalg.inv(self.B);self.I=torch.eye(4,device=device).expand(n,4,4); self.R=torch.diag(self.tensor([.055,.018,.018,.009])**2); self.sigma=self.R.diag().sqrt();self.J=self.tensor([.023,.023,.042]);self.drag=self.tensor([.18,.18,.25]); self.rd=self.tensor([.025,.025,.035]);self.kp=self.tensor([1.5,1.5,3.2]);self.ki=self.tensor([.12,.12,.65]);self.kd=self.tensor([2.1,2.1,2.7]);self.ap=self.tensor([5,5,2.8]);self.ai=self.tensor([.7,.7,.4]);self.ad=self.tensor([.65,.65,.45]);self.grav=self.tensor([0,0,9.81]);self.zero=self.tensor([0,0,1]);self.alpha=1-math.exp(-DT/.055)
    def tensor(self,x): return torch.as_tensor(x,dtype=torch.float32,device=self.d)
    def reset(self,cases):
        self.cases=cases;self.rng=torch.Generator(device=self.d).manual_seed(int(cases[0][-1])); self.noise=torch.as_tensor(np.stack([np.random.default_rng(int(s[-1])).normal(size=(STEPS,4)) for s in cases]),dtype=torch.float32,device=self.d); self.rot=torch.tensor([int(s[0]) for s in cases],device=self.d);self.loss=self.tensor([s[1] for s in cases]);self.ft=self.tensor([s[2] for s in cases]);self.kind=torch.tensor([int(s[3]) for s in cases],device=self.d);self.amp=torch.where((self.kind==1)[:,None],self.tensor([.65,.45,.20]),self.tensor([.55,-.65,.16]));self.freq=torch.where((self.kind==1)[:,None],self.tensor([.48,.384,.336]),self.tensor([.60,.42,.60])); self.x=torch.zeros((self.n,12),device=self.d);self.x[:,2]=1;self.f=torch.full((self.n,4),1.2*9.81/4,device=self.d);self.eta=torch.ones_like(self.f);self.P=.06*self.I.clone();self.ip=torch.zeros((self.n,3),device=self.d);self.ia=self.ip.clone();self.gain=torch.ones((self.n,6),device=self.d); self.k=0; self.failed=torch.zeros(self.n,dtype=torch.bool,device=self.d);self.rs=torch.zeros(self.n,device=self.d);self.se=self.rs.clone();self.post=self.rs.clone();self.peak=self.rs.clone();self.mae=self.rs.clone();self.sat=self.rs.clone();return self.obs()
    def ref(self):
        t=self.k*DT;return self.amp*(1-torch.cos(self.freq*t))+self.zero,self.amp*self.freq*torch.sin(self.freq*t)
    def obs(self):
        r,rv=self.ref();return torch.cat([(r-self.x[:,:3])/2,(rv-self.x[:,3:6])/2,self.x[:,6:9],self.x[:,9:]/5,self.ip/2,self.ia/.5,self.eta-1,self.f/7,self.gain-1,torch.full((self.n,1),self.k/STEPS,device=self.d)],1).clamp(-5,5)
    def euler(self,w):
        p,t=self.x[:,6],self.x[:,7];sp,cp=p.sin(),p.cos();st,ct=t.sin(),t.cos().clamp_min(.15);u,v,z=w.unbind(1);return torch.stack([u+sp*st/ct*v+cp*st/ct*z,cp*v-sp*z,sp/ct*v+cp/ct*z],1)
    def step(self,action,mode='td3',W=None):
        r,rv=self.ref();e=r-self.x[:,:3];d=(1-self.eta.min(1).values).clamp_min(0);gate=((d-.045)/.28).clamp(0,1)
        if mode=='fixed': action=torch.zeros_like(self.gain)
        elif mode=='cem':
            z=torch.stack([torch.ones_like(d),(d/.5).clamp_max(1),e.norm(dim=1).clamp_max(1),(self.x[:,6:9].norm(dim=1)/.35).clamp_max(1)],1);action=(z@W.T).tanh()
        self.gain=(.72*gate[:,None]*action.clamp(-1,1)).exp(); rewards=torch.zeros(self.n,device=self.d)
        for _ in range(SUB):
            r,rv=self.ref();x=self.x;e=r-x[:,:3];ev=rv-x[:,3:6];G=self.gain;self.ip=(self.ip+DT*e).clamp(-2,2);a=(G[:,0:1]*self.kp*e+G[:,1:2]*self.ki*self.ip+G[:,2:3]*self.kd*ev).clamp_min(-4);a=torch.minimum(a,self.tensor([4,4,5]));th=torch.atan2(a[:,0],9.81+a[:,2]).clamp(-.45,.45);ph=torch.atan2(-a[:,1],9.81+a[:,2]).clamp(-.45,.45);ae=torch.stack([ph,th,torch.zeros_like(th)],1)-x[:,6:9];ae=torch.atan2(ae.sin(),ae.cos());self.ia=(self.ia+DT*ae).clamp(-.5,.5);tau=G[:,3:4]*self.ap*ae+G[:,4:5]*self.ai*self.ia-G[:,5:6]*self.ad*x[:,9:];thrust=1.2*(9.81+a[:,2])/(x[:,6].cos()*x[:,7].cos()).clamp_min(.65);cmd=(torch.cat([thrust[:,None],tau],1)@self.BI.T).clamp(0,7);self.f=self.f+self.alpha*(cmd-self.f)
            t=self.k*DT;te=torch.ones_like(self.f);te.scatter_(1,self.rot[:,None],(1-self.loss*(t>=self.ft))[:,None]);u=(self.f*te)@self.B.T;p,th,y=x[:,6:9].unbind(1);sp,cp=p.sin(),p.cos();st,ct=th.sin(),th.cos();sy,cy=y.sin(),y.cos();rz=torch.stack([cy*st*cp+sy*sp,sy*st*cp-cy*sp,ct*cp],1);acc=(rz*u[:,:1]-self.drag*x[:,3:6]+self.wind)/self.mass-self.grav;w=x[:,9:];wd=(u[:,1:]-torch.cross(w,self.J*w,dim=1)-self.rd*w)/self.J
            H=self.B[None,:,:]*self.f[:,None,:];P=self.P+2e-5*self.I;PH=P@H.transpose(1,2);K=torch.linalg.solve_ex(H@PH+self.R,PH.transpose(1,2))[0].transpose(1,2);self.eta=(self.eta+(K@(u+self.sigma*self.noise[:,self.k,:]-(H@self.eta[:,:,None]).squeeze(2))[:,:,None]).squeeze(2)).clamp(.25,1.12);A=self.I-K@H;P=A@P@A.transpose(1,2)+K@self.R@K.transpose(1,2);self.P=(P+P.transpose(1,2))/2
            err=e.norm(dim=1);sat=((cmd<=1e-8)|(cmd>=7-1e-8)).any(1);bad=(~torch.isfinite(x).all(1))|(err>8)|(x[:,6:8].abs().max(1).values>1.15);self.failed|=bad; active=~self.failed;reward=-(5*err.square()+.25*x[:,6:9].square().sum(1)+.025*w.square().sum(1)+.03*(G-1).square().sum(1)+.15*sat);reward=torch.where(active,reward,torch.full_like(reward,-200));rewards+=reward;self.rs+=reward;post=(t>=self.ft)&active;self.se+=torch.where(post,err.square(),0);self.post+=post;self.peak=torch.maximum(self.peak,torch.where(post,err,0));self.mae+=torch.where(post,(self.eta-te).abs().mean(1),0);self.sat+=sat
            x[:,3:6]+=DT*acc;x[:,9:]+=DT*wd;x[:,:3]+=DT*x[:,3:6];x[:,6:9]+=DT*self.euler(x[:,9:]);self.x=torch.where(active[:,None],x,torch.zeros_like(x));self.k+=1
        return self.obs(),rewards/SUB,self.failed.clone() | (self.k>=STEPS)
    def branch(self, action):
        # Dyna-style counterfactual one-decision rollout through the known dynamics.
        # Restore physical state, estimator, reward statistics and time after planning.
        keys=('x','f','eta','P','ip','ia','gain','failed','rs','se','post','peak','mae','sat')
        saved={k:getattr(self,k).clone() for k in keys}; k0=self.k
        result=self.step(action)
        for k,v in saved.items():setattr(self,k,v)
        self.k=k0
        return result
    def metrics(self):
        rmse=(self.se/self.post.clamp_min(1)).sqrt();return torch.stack([self.rs/STEPS,torch.where(self.failed,torch.full_like(rmse,float('inf')),rmse),self.peak,self.mae/self.post.clamp_min(1),self.sat/STEPS,self.failed.float()],1).cpu().numpy()

def cases(n,seed,split='train'):
    r=np.random.default_rng(seed);return [(int(r.integers(0,4)),0. if i<max(1,n//8) else float(r.uniform(.15,.55)),float(r.uniform(3,6)),int(r.integers(1,3)),int(r.integers(1,2**31-1))) for i in range(n)]
# Separate training, validation, and holdout random streams.
SPLIT_VERSION = 'q235-v041-split1'
BANK_SEED = 235041

def scenario_bank(n, profile, split, run_seed=0, episode=0):
    domains = {'train': 11, 'validation': 22, 'test': 33}
    entropy = [BANK_SEED, domains[split], int(profile == 'smoke')]
    if split == 'train':
        entropy += [run_seed, episode]
    seed = np.random.SeedSequence(entropy).generate_state(1)[0]
    return cases(n, int(seed), split)

def bank_digest(bank):
    return hashlib.sha256(json.dumps(bank, separators=(',', ':')).encode()).hexdigest()

def actor(width=128):return nn.Sequential(nn.Linear(OBS,width),nn.ReLU(),nn.Linear(width,width),nn.ReLU(),nn.Linear(width,ACT),nn.Tanh())
def critic(width=128):return nn.Sequential(nn.Linear(OBS+ACT,width),nn.ReLU(),nn.Linear(width,width),nn.ReLU(),nn.Linear(width,1))
class TD3:
    def __init__(self,d, hp=None):
        import copy
        self.hp=hp or dict(width=128,actor_lr=3e-4,critic_lr=3e-4,gamma=.99,tau=.005,policy_delay=2,target_noise=.2,noise_clip=.5)
        h=self.hp
        self.a=actor(h["width"]).to(d);self.q1=critic(h["width"]).to(d);self.q2=critic(h["width"]).to(d);self.at=copy.deepcopy(self.a);self.qt1=copy.deepcopy(self.q1);self.qt2=copy.deepcopy(self.q2);self.oa=torch.optim.Adam(self.a.parameters(),lr=h["actor_lr"]);self.oq=torch.optim.Adam(list(self.q1.parameters())+list(self.q2.parameters()),lr=h["critic_lr"]);self.updates=0
        for net in (self.at,self.qt1,self.qt2):net.requires_grad_(False)
    def update(self,b):
        s,a,r,n,done=b;r=r[:,None];done=done[:,None];self.updates+=1
        with torch.no_grad():
            na=(self.at(n)+(torch.randn_like(a)*self.hp["target_noise"]).clamp(-self.hp["noise_clip"],self.hp["noise_clip"])).clamp(-1,1);z=torch.cat([n,na],1);y=r+self.hp["gamma"]*(1-done)*torch.minimum(self.qt1(z),self.qt2(z))
        z=torch.cat([s,a],1);loss=(self.q1(z)-y).square().mean()+(self.q2(z)-y).square().mean();self.oq.zero_grad();loss.backward();self.oq.step()
        if self.updates%self.hp["policy_delay"]==0:
            self.q1.requires_grad_(False);self.oa.zero_grad();al=-self.q1(torch.cat([s,self.a(s)],1)).mean();al.backward();self.oa.step();self.q1.requires_grad_(True)
            with torch.no_grad():
                for net,tgt in ((self.a,self.at),(self.q1,self.qt1),(self.q2,self.qt2)):
                    for p,tp in zip(net.parameters(),tgt.parameters()):tp.lerp_(p,self.hp["tau"])
        return loss.detach()
    def state(self):return {k:getattr(self,k).state_dict() for k in ('a','q1','q2','at','qt1','qt2','oa','oq')}|{'updates':self.updates}
    def load(self,s):
        for k,v in s.items():
            if k=='updates':self.updates=v
            else:getattr(self,k).load_state_dict(v)
class Replay:
    def __init__(self,cap,d):self.cap=cap;self.d=d;self.pos=0;self.size=0;self.data=[torch.zeros((cap,k),device=d) if k>1 else torch.zeros(cap,device=d) for k in (OBS,ACT,1,OBS,1)]
    def add(self,*v):
        idx=(torch.arange(len(v[0]),device=self.d)+self.pos)%self.cap
        for a,b in zip(self.data,v):a[idx]=b.to(a.dtype)
        self.pos=(self.pos+len(idx))%self.cap;self.size=min(self.cap,self.size+len(idx))
    def sample(self,n):
        ix=torch.randint(self.size,(n,),device=self.d);return tuple(x[ix] for x in self.data)
    def state(self):return dict(pos=self.pos,size=self.size,data=[x[:self.size].cpu() for x in self.data])
    def load(self,s):
        self.pos=s['pos'];self.size=s['size']
        for a,b in zip(self.data,s['data']):a[:self.size]=b.to(self.d)
@torch.no_grad()
def evaluate(net,cs,d,mode='td3',W=None):
    e=Env(len(cs),d);o=e.reset(cs)
    for _ in range(STEPS//SUB):o,_,_=e.step(net(o),mode,W)
    return e.metrics()
def score(m):
    a=m[:,0];return float(.75*a.mean()+.25*np.sort(a)[:max(1,math.ceil(len(a)*.2))].mean()-200*m[:,-1].mean())
def save_actor(net,p):
    layers=[dict(weight=m.weight.detach().cpu().tolist(),bias=m.bias.detach().cpu().tolist()) for m in net if isinstance(m,nn.Linear)];p.write_text(json.dumps(dict(obs=OBS,act=ACT,layers=layers)))
def csvout(p,h,rows):
    with p.open('w',newline='') as f:w=csv.writer(f);w.writerow(h);w.writerows(rows)
def add_hyperparameters(p):
    for name,default in dict(width=128,actor_lr=3e-4,critic_lr=3e-4,gamma=.99,tau=.005,policy_delay=2,target_noise=.2,noise_clip=.5,exploration_noise=.2).items():
        p.add_argument('--'+name.replace('_','-'),type=type(default),default=default)

def hyperparameters(args):
    h={k:getattr(args,k) for k in ('width','actor_lr','critic_lr','gamma','tau','policy_delay','target_noise','noise_clip','exploration_noise')}
    if not all(math.isfinite(v) for v in h.values()) or not (h['width']>0 and h['policy_delay']>0 and 0<h['gamma']<=1 and 0<h['tau']<=1 and min(h['actor_lr'],h['critic_lr'])>0 and min(h['target_noise'],h['noise_clip'],h['exploration_noise'])>=0):
        raise ValueError('Invalid hyperparameters')
    return h

def main():
    p=argparse.ArgumentParser();p.add_argument('--profile',choices=['smoke','full'],default='full');p.add_argument('--device',default='auto');p.add_argument('--envs',type=int);p.add_argument('--steps',type=int);p.add_argument('--seed',type=int,default=2352026);p.add_argument('--output');p.add_argument('--resume',action='store_true');p.add_argument('--selection-only',action='store_true',help='Train and validate only; do not generate or evaluate holdout scenarios');p.add_argument('--plan-every',type=int,default=4,help='Counterfactual model rollout every N decisions; 0 disables');add_hyperparameters(p);args=p.parse_args();hp=hyperparameters(args);assert args.plan_every>=0;smoke=args.profile=='smoke';d=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device);assert d.type!='cuda' or torch.cuda.is_available(),'CUDA unavailable';torch.set_num_threads(1);torch.manual_seed(args.seed);np.random.seed(args.seed);n=args.envs or (4 if smoke else 64);budget=args.steps or (960 if smoke else 1500000);assert n>0 and budget>0 and args.seed>=0;out=Path(args.output or ROOT/'td3'/'results'/f'{args.profile}_{args.seed}');out.mkdir(parents=True,exist_ok=True);ck=out/'checkpoint.pt';cap=4096 if smoke else 500000;bs=64 if smoke else 256;warm=128 if smoke else 8192;nv=4 if smoke else 32;nt=8 if smoke else 128;val=scenario_bank(nv,args.profile,'validation');spec=(args.profile,args.seed,n,cap,args.plan_every,SPLIT_VERSION,bank_digest(val),args.selection_only,str(d),hp);ag=TD3(d,hp);rb=Replay(cap,d);env=Env(n,d);total=ep=synthetic=0;history=[];best=-float('inf');beststate=None
    if args.resume:
        z=torch.load(ck,map_location='cpu',weights_only=False);assert z['spec']==spec,'Resume configuration mismatch';ag.load(z['agent']);rb.load(z['replay']);total=z['total'];ep=z['ep'];synthetic=z['synthetic'];history=z['history'];best=z['best'];beststate=z['beststate'];torch.set_rng_state(z['cpu_rng']);
        if d.type=='cuda' and z['cuda_rng'] is not None:torch.cuda.set_rng_state_all(z['cuda_rng'])
    elif ck.exists():raise RuntimeError('Output already exists; use --resume or a new --output')
    csvout(out/'validation_scenarios.csv',['rotor','loss','faultTime','trajectory','seed'],[(r+1,l,t,k,s) for r,l,t,k,s in val])
    (out/'split_manifest.json').write_text(json.dumps({'split_version':SPLIT_VERSION,'profile':args.profile,'run_seed':args.seed,'validation_sha256':bank_digest(val),'validation_cases':len(val),'selection_only':args.selection_only,'hyperparameters':hp},indent=2))
    print(f'device={d}, envs={n}, target transitions={budget}, selection_only={args.selection_only}',flush=True)
    while total<budget:
        o=env.reset(scenario_bank(n,args.profile,'train',args.seed,ep));losses=[]
        for step_idx in range(STEPS//SUB):
            with torch.no_grad():a=torch.rand((n,ACT),device=d)*2-1 if total<warm else (ag.a(o)+hp["exploration_noise"]*torch.randn((n,ACT),device=d)).clamp(-1,1);live=~env.failed.clone()
            if args.plan_every and step_idx%args.plan_every==0:
                with torch.no_grad():
                    alt=(a+.35*torch.randn_like(a)).clamp(-1,1); bn,br,bd=env.branch(alt);rb.add(o[live],alt[live],br[live],torch.nan_to_num(bn[live]),bd[live]);synthetic+=n
            nxt,r,done=env.step(a);rb.add(o[live],a[live],r[live],torch.nan_to_num(nxt[live]),done[live]);o=torch.nan_to_num(nxt);total+=n
            if total>=warm and rb.size>=bs:losses.append(ag.update(rb.sample(bs)))
        ep+=1
        if ep==1 or ep%5==0 or total>=budget:
            v=evaluate(ag.a,val,d);sc=score(v)
            if sc>best:best=sc;beststate={k:x.detach().cpu().clone() for k,x in ag.a.state_dict().items()};save_actor(ag.a,out/'actor.json')
            loss=float(torch.stack(losses).mean().cpu()) if losses else None;history.append([ep,total,ag.updates,sc,best,loss]);csvout(out/'history.csv',['episode_batch','transitions','updates','validation_score','best_score','critic_loss'],history);print(f'batch={ep}, transitions={total}, updates={ag.updates}, validation={sc:.5f}, best={best:.5f}',flush=True)
            tmp=out/'checkpoint.tmp';torch.save(dict(spec=spec,agent=ag.state(),replay=rb.state(),total=total,ep=ep,synthetic=synthetic,history=history,best=best,beststate=beststate,cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if d.type=='cuda' else None),tmp);tmp.replace(ck)
    ag.a.load_state_dict(beststate);save_actor(ag.a,out/'actor.json')
    vm=evaluate(ag.a,val,d)
    csvout(out/'validation_metrics.csv',['case','loss','reward','rmse','peak','eta_mae','saturation','failed'],[[i+1,val[i][1],*vm[i]] for i in range(len(val))])
    selection={'profile':args.profile,'run_seed':args.seed,'device':str(d),'transitions':total,'gradient_updates':ag.updates,'best_validation_score':best,'recomputed_validation_score':score(vm),'validation_sha256':bank_digest(val),'validation_failures':int(vm[:,-1].sum()),'holdout_evaluated':False,'hyperparameters':hp}
    (out/'selection_summary.json').write_text(json.dumps(selection,indent=2,allow_nan=False))
    if args.selection_only:
        print(json.dumps(selection,indent=2),flush=True)
        return
    test=scenario_bank(nt,args.profile,'test')
    modes=['fixed','td3'];metrics=[evaluate(ag.a,test,d,'fixed'),evaluate(ag.a,test,d)];Wpath=ROOT/'verification'/'batch_results'/'full'/'policy.csv';source='full CEM'
    if not Wpath.exists():Wpath=ROOT/'verification'/'results'/'policy.csv';source='prototype CEM (not full search)'
    if Wpath.exists():
        W=torch.as_tensor(np.loadtxt(Wpath,delimiter=','),dtype=torch.float32,device=d);modes.insert(1,'cem');metrics.insert(1,evaluate(ag.a,test,d,'cem',W));np.savetxt(out/'cem_policy.csv',W.cpu().numpy(),delimiter=',')
    csvout(out/'test_scenarios.csv',['rotor','loss','faultTime','trajectory','seed'],[(r+1,l,t,k,s) for r,l,t,k,s in test]);csvout(out/'test_metrics.csv',['case','controller','loss','reward','rmse','peak','eta_mae','saturation','failed'],[[i+1,tag,test[i][1],*m[i]] for tag,m in zip(modes,metrics) for i in range(len(test))]);fault=np.array([c[1]>0 for c in test]);summary={'profile':args.profile,'device':str(d),'transitions':total,'counterfactual_model_transitions_scheduled':synthetic,'gradient_updates':ag.updates,'best_validation_score':best,'test_cases':len(test),'cem_source':source if 'cem' in modes else None,'metrics':{tag:{'failures':int(m[:,-1].sum()),'fault_rmse_m':float(m[fault,1].mean()) if np.isfinite(m[fault,1]).all() else None,'healthy_rmse_m':float(m[~fault,1].mean()) if np.isfinite(m[~fault,1]).all() else None} for tag,m in zip(modes,metrics)}};(out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False));print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':main()
