"""v0.8 training plant. Physical equations unchanged from v081; new reward and strict termination.
Use original allocator by default; fast allocator is an explicit experimental option.
"""
import torch
from env_v082 import EnvV082
from env_v083 import FastAllocator
from train import DT,STEPS,SUB

class EnvV084(EnvV082):
    def __init__(self,n,device,fast=False):
        super().__init__(n,device)
        if fast: self.alloc=FastAllocator(device,torch.float32,8192)
    def reset_domain(self,seed,stage=2,bank=None):
        # bank = rotor, loss, fault time, trajectory, mass, wind xyz, noise seed (optional).
        self.mass=1.2;self.wind=0.
        g=torch.Generator(device=self.d).manual_seed(int(seed)+18701)
        if bank is None:
            n=self.n; d=self.d
            rot=torch.randint(0,4,(n,),device=d,generator=g);kind=torch.randint(1,3,(n,),device=d,generator=g)
            u=torch.rand(n,device=d,generator=g);v=torch.rand(n,device=d,generator=g)
            loss=.15+.4*v
            if stage>=1:loss=torch.where(u<.4,.55+.20*v,loss)
            if stage>=2:
                loss=torch.where(u<.3,.75+.24*v,loss);loss=torch.where(u<.10,1.,loss)
            loss=torch.where(u>.875,0.,loss)
            ft=3+3*torch.rand(n,device=d,generator=g)
            span=(.0,.05,.10)[stage]; mass=1.2*(1+span*(2*torch.rand((n,1),device=d,generator=g)-1))
            wind=(2*torch.rand((n,3),device=d,generator=g)-1)*self.tensor([.35,.35,.12])*stage/2
        else:
            rot,loss,ft,kind,mass,wind=bank
        o=self.reset_gpu(seed,(rot,loss,ft,kind))
        self.mass=mass;self.wind=wind;self.f=(mass*9.81/4).expand(-1,4).clone()
        return self.obs()
    def step(self,action,mode='td3',W=None):
        if self.k>=STEPS: raise RuntimeError('reset before stepping again')
        strict_before=self.strict_failed().clone(); r,rv=self.ref(); d=(1-self.eta.min(1).values).clamp_min(0); gate=((d-.045)/.28).clamp(0,1)
        if mode=='fixed': action=torch.zeros_like(self.gain)
        elif mode=='cem':
            z=torch.stack([torch.ones_like(d),(d/.5).clamp_max(1),(r-self.x[:,:3]).norm(dim=1).clamp_max(1),(self.x[:,6:9].norm(dim=1)/.35).clamp_max(1)],1); action=(z@W.T).tanh()
        elif mode!='td3': raise ValueError(mode)
        self.gain=(.72*gate[:,None]*action.clamp(-1,1)).exp(); rewards=torch.zeros_like(self.rs)
        for _ in range(SUB):
            r,rv=self.ref(); x=self.x; e=r-x[:,:3]; ev=rv-x[:,3:6]; G=self.gain; self.latched|=self.eta.min(1).values<=.43
            self.ip=(self.ip+DT*e).clamp(-2,2); a=torch.minimum((G[:,0:1]*self.kp*e+G[:,1:2]*self.ki*self.ip+G[:,2:3]*self.kd*ev).clamp_min(-4),self.lim)
            p,th,y=x[:,6:9].unbind(1); sy,cy=y.sin(),y.cos(); ax=torch.where(self.latched,cy*a[:,0]+sy*a[:,1],a[:,0]); ay=torch.where(self.latched,-sy*a[:,0]+cy*a[:,1],a[:,1]); thd=torch.atan2(ax,9.81+a[:,2]).clamp(-.45,.45); phd=torch.atan2(-ay,9.81+a[:,2]).clamp(-.45,.45)
            ae=torch.stack([phd,thd,torch.zeros_like(thd)],1)-x[:,6:9]; ae=torch.atan2(ae.sin(),ae.cos()); ae[:,2]=torch.where(self.latched,0,ae[:,2]); self.ia=(self.ia+DT*ae).clamp(-.5,.5); self.ia[:,2]=torch.where(self.latched,0,self.ia[:,2]); tau=G[:,3:4]*self.ap*ae+G[:,4:5]*self.ai*self.ia-G[:,5:6]*self.ad*x[:,9:]; tau[:,2]=torch.where(self.latched,0,tau[:,2]); thrust=self.mass.reshape(-1)*(9.81+a[:,2])/(p.cos()*th.cos()).clamp_min(.65)
            cmd=self.alloc(torch.cat([thrust[:,None],tau],1),self.eta,self.latched); self.f=self.f+self.alpha*(cmd-self.f)
            te=self.truth[self.k]; u=(self.f*te)@self.B.T; sp,cp=p.sin(),p.cos(); st,ct=th.sin(),th.cos(); rz=torch.stack([cy*st*cp+sy*sp,sy*st*cp-cy*sp,ct*cp],1); acc=(rz*u[:,:1]-self.drag*x[:,3:6]+self.wind)/self.mass-self.grav; w=x[:,9:]; wd=(u[:,1:]-torch.cross(w,self.J*w,dim=1)-self.rd*w)/self.J
            H=self.B[None,:,:]*self.f[:,None,:]; P=self.P+2e-5*self.I; PH=P@H.transpose(1,2); K=torch.linalg.solve_ex(H@PH+self.R,PH.transpose(1,2))[0].transpose(1,2); self.raw=(self.raw+(K@(u+self.sigma*self.noise[:,self.k,:]-(H@self.raw[:,:,None]).squeeze(2))[:,:,None]).squeeze(2)).clamp(0,1); A=self.I-K@H; P=A@P@A.transpose(1,2)+K@self.R@K.transpose(1,2); self.P=(P+P.transpose(1,2))/2
            low=(self.raw<=.05)&(self.f>=.5)&~self.detected; self.dwell=torch.where(low,self.dwell+1,0); self.detected|=self.dwell>=3; self.eta=torch.where(self.detected,0,self.raw)
            err=e.norm(dim=1); sat=((cmd<=1e-8)|(cmd>=7-1e-8)).any(1); bad=(~torch.isfinite(x).all(1))|(err>8)|(x[:,6:8].abs().max(1).values>1.15); active=~self.failed; self.ground|=active&(x[:,2]<=0); self.min_z=torch.minimum(self.min_z,torch.where(active,x[:,2],self.min_z)); self.failed|=bad; active=~self.failed
            yaw_wrapped=torch.atan2(y.sin(),y.cos()); yaw_cost=torch.where(self.latched,0.,yaw_wrapped.square()); soft_sat=((cmd-6.65).clamp_min(0)/.35).square().mean(1); reward=-(5*err.square()+.25*(x[:,6:8].square().sum(1)+yaw_cost)+.025*w[:,:2].square().sum(1)+.01*w[:,2].square()+.03*(G-1).square().sum(1)+.15*soft_sat); reward=torch.where(active,reward,-200); rewards+=reward; self.rs+=reward; post=(self.k*DT>=self.ft)&active; self.se+=torch.where(post,err.square(),0); self.post+=post; self.peak=torch.maximum(self.peak,torch.where(post,err,0)); self.mae+=torch.where(post,(self.eta-te).abs().mean(1),0); self.sat+=sat&active
            x[:,3:6]+=DT*acc; x[:,9:]+=DT*wd; x[:,:3]+=DT*x[:,3:6]; x[:,6:9]+=DT*self.euler(x[:,9:]); self.ground|=active&(x[:,2]<=0); self.min_z=torch.minimum(self.min_z,torch.where(active,x[:,2],self.min_z)); self.x=torch.where(active[:,None],x,torch.zeros_like(x)); self.k+=1
        strict=self.strict_failed(); reward=rewards/SUB-100*(strict&~strict_before).float(); reward=torch.nan_to_num(reward,nan=-300.,posinf=-300.,neginf=-300.).clamp(-300,0)
        return self.obs(),reward,strict | (self.k>=STEPS)
