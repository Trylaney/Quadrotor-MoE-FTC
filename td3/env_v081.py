"""Batched v0.7.4 simulation port; diagnostic only, not connected to old trainer."""
import math

import numpy as np
import torch
from train import Env, DT, STEPS, SUB

class Allocator:
    def __init__(self,device,dtype=torch.float32):
        a=.19/math.sqrt(2)
        B=np.array([[1]*4,[a,a,-a,-a],[-a,a,a,-a],[.018,-.018,.018,-.018]])
        self.B=torch.tensor(B,device=device,dtype=dtype)
        self.BI=torch.tensor(np.linalg.inv(B),device=device,dtype=dtype)
        D=1/np.array([1.2*9.81,2*a*7,2*a*7,2*.018*7])
        self.D=torch.tensor(D,device=device,dtype=dtype)
        maps=[]
        for dim in (4,3):
            A=D[:dim,None]*B[:dim]; faces=[]
            for code in range(81):
                if dim==3 and code==0: continue
                st=np.array([(code//3**i)%3 for i in range(4)])
                fr=np.where(st==0)[0]; hi=np.where(st==2)[0]; M=np.zeros((4,8))
                M[hi,4+hi]=1
                if len(fr):
                    inv=np.linalg.pinv(A[:,fr]); M[fr,:dim]=inv*D[:dim]
                    if len(hi): M[np.ix_(fr,4+hi)]=-inv@A[:,hi]
                faces.append(M)
            maps.append(np.array(faces).reshape(-1,8))
        self.maps=torch.tensor(np.concatenate(maps).T.copy(),device=device,dtype=dtype)
        self.tol=1e-9 if dtype==torch.float64 else 3e-6
        self.tie=1e-12 if dtype==torch.float64 else 2e-8
    def __call__(self,w,eta,degraded):
        upper=eta.clamp(0,1)*7
        z0=w@self.BI.T
        Z=(torch.cat([w,upper],1)@self.maps).reshape(-1,161,4)
        valid=((Z>=-self.tol)&(Z<=upper[:,None,:]+self.tol)).all(2)
        Z=torch.minimum(Z.clamp_min(0),upper[:,None,:]); residual=(Z@self.B.T-w[:,None,:])*self.D
        normal_cost=residual[:,:81,:].square().sum(2).masked_fill(~valid[:,:81],float('inf'))
        def gather(z,i): return z.gather(1,i[:,None,None].expand(-1,1,4)).squeeze(1)
        zn=gather(Z[:,:81],normal_cost.argmin(1))
        exact=((z0>=0)&(z0<=upper)).all(1)
        zn=torch.where(exact[:,None],z0,zn)
        zd=Z[:,81:]; cost=residual[:,81:,:3].square().sum(2).masked_fill(~valid[:,81:],float('inf'))
        near=valid[:,81:] & (cost<=cost.min(1,keepdim=True).values+self.tie)
        yaw=zd@self.B[3]; ilo=yaw.masked_fill(~near,float('inf')).argmin(1); ihi=yaw.masked_fill(~near,-float('inf')).argmax(1)
        lo=yaw.gather(1,ilo[:,None]); hi=yaw.gather(1,ihi[:,None]); zl=gather(zd,ilo); zh=gather(zd,ihi)
        zmin=gather(zd,yaw.abs().masked_fill(~near,float('inf')).argmin(1))
        zinterp=(hi*zl-lo*zh)/(hi-lo).clamp_min(1e-15)
        zdeg=torch.where((lo<0)&(hi>0),zinterp,zmin)
        z=torch.where(degraded[:,None],zdeg,zn)
        cmd=torch.where(eta>0,z/eta.clamp_min(1e-15),0).clamp(0,7)
        healthy=(eta.min(1).values>=.955)&~degraded
        return torch.where(healthy[:,None],z0.clamp(0,7),cmd)

class EnvV081(Env):
    """Same nominal plant, gains, estimator, latch and allocation as v0.7.4.
    Ground crossings recorded, but old rewards/termination retained for diagnostics.
    New training semantics will be specified separately.
    """
    def __init__(self,n,device,dtype=torch.float32):
        self.dtype=dtype; super().__init__(n,device)
        for k,v in list(vars(self).items()):
            if torch.is_tensor(v) and v.is_floating_point(): setattr(self,k,v.to(dtype))
        self.alloc=Allocator(device,dtype); self.B=self.alloc.B; self.BI=self.alloc.BI
        self.lim=self.tensor([4,4,5]); self.zero1=self.tensor(0.)
    def tensor(self,x): return torch.as_tensor(x,dtype=getattr(self,'dtype',torch.float32),device=self.d)
    def ref(self):
        # Base reset calls obs before the new tables exist (or are refreshed).
        return super().ref() if not getattr(self,'ready',False) else (self.refs[self.k],self.velrefs[self.k])
    def obs(self):
        return super().obs().to(self.dtype)
    def reset(self,cases):
        self.ready=False
        super().reset(cases)
        for k in ('x','f','eta','P','ip','ia','gain','noise','rs','se','post','peak','mae','sat'):
            setattr(self,k,getattr(self,k).to(self.dtype))
        self.raw=self.eta.clone(); self.detected=torch.zeros_like(self.eta,dtype=torch.bool); self.dwell=torch.zeros_like(self.eta,dtype=torch.int32)
        self.latched=torch.zeros_like(self.failed); self.ground=self.latched.clone(); self.min_z=torch.ones_like(self.rs)
        t=torch.arange(STEPS+1,device=self.d,dtype=self.dtype)*DT; phase=t[:,None,None]*self.freq[None,:,:]
        self.refs=self.amp[None,:,:]*(1-phase.cos())+self.zero; self.velrefs=self.amp[None,:,:]*self.freq[None,:,:]*phase.sin()
        self.truth=1-torch.nn.functional.one_hot(self.rot,4).to(self.dtype)[None,:,:]*self.loss[None,:,None]*(t[:,None,None]>=self.ft[None,:,None]); self.ready=True
        return self.obs()
    def step(self,action,mode='td3',W=None):
        if self.k>=STEPS: raise RuntimeError('reset before stepping again')
        r,rv=self.ref(); d=(1-self.eta.min(1).values).clamp_min(0); gate=((d-.045)/.28).clamp(0,1)
        if mode=='fixed': action=torch.zeros_like(self.gain)
        elif mode=='cem':
            z=torch.stack([torch.ones_like(d),(d/.5).clamp_max(1),(r-self.x[:,:3]).norm(dim=1).clamp_max(1),(self.x[:,6:9].norm(dim=1)/.35).clamp_max(1)],1); action=(z@W.T).tanh()
        elif mode!='td3': raise ValueError(mode)
        self.gain=(.72*gate[:,None]*action.clamp(-1,1)).exp(); rewards=torch.zeros_like(self.rs)
        for _ in range(SUB):
            r,rv=self.ref(); x=self.x; e=r-x[:,:3]; ev=rv-x[:,3:6]; G=self.gain; self.latched|=self.eta.min(1).values<=.43
            self.ip=(self.ip+DT*e).clamp(-2,2); a=torch.minimum((G[:,0:1]*self.kp*e+G[:,1:2]*self.ki*self.ip+G[:,2:3]*self.kd*ev).clamp_min(-4),self.lim)
            p,th,y=x[:,6:9].unbind(1); sy,cy=y.sin(),y.cos(); ax=torch.where(self.latched,cy*a[:,0]+sy*a[:,1],a[:,0]); ay=torch.where(self.latched,-sy*a[:,0]+cy*a[:,1],a[:,1]); thd=torch.atan2(ax,9.81+a[:,2]).clamp(-.45,.45); phd=torch.atan2(-ay,9.81+a[:,2]).clamp(-.45,.45)
            ae=torch.stack([phd,thd,torch.zeros_like(thd)],1)-x[:,6:9]; ae=torch.atan2(ae.sin(),ae.cos()); ae[:,2]=torch.where(self.latched,0,ae[:,2]); self.ia=(self.ia+DT*ae).clamp(-.5,.5); self.ia[:,2]=torch.where(self.latched,0,self.ia[:,2]); tau=G[:,3:4]*self.ap*ae+G[:,4:5]*self.ai*self.ia-G[:,5:6]*self.ad*x[:,9:]; tau[:,2]=torch.where(self.latched,0,tau[:,2]); thrust=self.mass*(9.81+a[:,2])/(p.cos()*th.cos()).clamp_min(.65)
            cmd=self.alloc(torch.cat([thrust[:,None],tau],1),self.eta,self.latched); self.f=self.f+self.alpha*(cmd-self.f)
            te=self.truth[self.k]; u=(self.f*te)@self.B.T; sp,cp=p.sin(),p.cos(); st,ct=th.sin(),th.cos(); rz=torch.stack([cy*st*cp+sy*sp,sy*st*cp-cy*sp,ct*cp],1); acc=(rz*u[:,:1]-self.drag*x[:,3:6]+self.wind)/self.mass-self.grav; w=x[:,9:]; wd=(u[:,1:]-torch.cross(w,self.J*w,dim=1)-self.rd*w)/self.J
            H=self.B[None,:,:]*self.f[:,None,:]; P=self.P+2e-5*self.I; PH=P@H.transpose(1,2); K=torch.linalg.solve_ex(H@PH+self.R,PH.transpose(1,2))[0].transpose(1,2); self.raw=(self.raw+(K@(u+self.sigma*self.noise[:,self.k,:]-(H@self.raw[:,:,None]).squeeze(2))[:,:,None]).squeeze(2)).clamp(0,1); A=self.I-K@H; P=A@P@A.transpose(1,2)+K@self.R@K.transpose(1,2); self.P=(P+P.transpose(1,2))/2
            low=(self.raw<=.05)&(self.f>=.5)&~self.detected; self.dwell=torch.where(low,self.dwell+1,0); self.detected|=self.dwell>=3; self.eta=torch.where(self.detected,0,self.raw)
            err=e.norm(dim=1); sat=((cmd<=1e-8)|(cmd>=7-1e-8)).any(1); bad=(~torch.isfinite(x).all(1))|(err>8)|(x[:,6:8].abs().max(1).values>1.15); active=~self.failed; self.ground|=active&(x[:,2]<=0); self.min_z=torch.minimum(self.min_z,torch.where(active,x[:,2],self.min_z)); self.failed|=bad; active=~self.failed
            reward=-(5*err.square()+.25*x[:,6:9].square().sum(1)+.025*w.square().sum(1)+.03*(G-1).square().sum(1)+.15*sat); reward=torch.where(active,reward,-200); rewards+=reward; self.rs+=reward; post=(self.k*DT>=self.ft)&active; self.se+=torch.where(post,err.square(),0); self.post+=post; self.peak=torch.maximum(self.peak,torch.where(post,err,0)); self.mae+=torch.where(post,(self.eta-te).abs().mean(1),0); self.sat+=sat&active
            x[:,3:6]+=DT*acc; x[:,9:]+=DT*wd; x[:,:3]+=DT*x[:,3:6]; x[:,6:9]+=DT*self.euler(x[:,9:]); self.ground|=active&(x[:,2]<=0); self.min_z=torch.minimum(self.min_z,torch.where(active,x[:,2],self.min_z)); self.x=torch.where(active[:,None],x,torch.zeros_like(x)); self.k+=1
        return self.obs(),rewards/SUB,self.failed.clone() | (self.k>=STEPS)
    def branch(self,action):
        keys=('x','f','eta','raw','P','ip','ia','gain','failed','rs','se','post','peak','mae','sat','detected','dwell','latched','ground','min_z')
        saved={k:getattr(self,k).clone() for k in keys}; k0=self.k
        result=self.step(action)
        for k,v in saved.items(): setattr(self,k,v)
        self.k=k0
        return result
    def strict_failed(self): return self.failed|self.ground
