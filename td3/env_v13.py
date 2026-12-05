"""Data-informed GPU surrogate, NOT a Simscape replica. 33 inputs/6 gain actions.
Actuator loss is command attenuation; ideal simulated thrust sensor. No real flight."""
import math
import numpy as np
import torch

DT=.025; SUB=4; DECISIONS=180; OBS=33; ACT=6
PERM=[0,2,3,1]

class Allocator:
    """Fixed weighted bounded least squares; exact active faces when infeasible.
    Weights and healthy path match q235_v13_allocate.m. Reduced yaw weight is nonzero."""
    def __init__(self,c,d):
        B=np.asarray(c['B'],dtype=np.float64); cap=c['fmax']
        self.B=torch.tensor(B,device=d,dtype=torch.float32)
        self.BI=torch.tensor(np.linalg.inv(B),device=d,dtype=torch.float32)
        self.cap=cap; self.maps=[];self.weights=[]
        for yaw in (.8,.06):
            D=np.array([3/(1.8*9.81),4/(2*abs(B[1,0])*cap),4/(2*abs(B[2,0])*cap),yaw/(2*abs(B[3,0])*cap)])
            A=D[:,None]*B; faces=[]
            for code in range(81):
                st=np.array([(code//3**i)%3 for i in range(4)])
                fr=np.where(st==0)[0];hi=np.where(st==2)[0]; M=np.zeros((4,8))
                M[hi,4+hi]=1
                if len(fr):
                    P=np.linalg.pinv(A[:,fr]); M[fr,:4]=P*D
                    if len(hi):M[np.ix_(fr,4+hi)]=-P@A[:,hi]
                faces.append(M)
            self.maps.append(torch.tensor(np.array(faces).reshape(-1,8).T.copy(),device=d,dtype=torch.float32))
            self.weights.append(torch.tensor(D,device=d,dtype=torch.float32))
    def __call__(self,w,eta,relaxed):
        upper=eta*self.cap; z0=w@self.BI.T
        healthy=(eta==1).all(1)&~relaxed
        base=w[:,:1].clamp(0,4*self.cap)/4
        delta=w[:,1:]@self.BI[:,1:].T
        # Prioritize collective while scaling torque to actuator bounds.
        scale=torch.where(delta>0,(self.cap-base)/delta.clamp_min(1e-10),
                          torch.where(delta<0,base/(-delta).clamp_min(1e-10),1.)).amin(1,keepdim=True).clamp(0,1)
        z=torch.where(healthy[:,None],base+scale*delta,z0)
        exact=((z0>=0)&(z0<=upper)).all(1)
        for flag in (False,True):
            ids=(~healthy&~exact&(relaxed==flag)).nonzero(as_tuple=True)[0]
            for ix in ids.split(2048):
                if not ix.numel():continue
                ww=w[ix];uu=upper[ix]
                Z=(torch.cat([ww,uu],1)@self.maps[int(flag)]).reshape(-1,81,4)
                valid=((Z>=-2e-5)&(Z<=uu[:,None,:]+2e-5)).all(2)
                Z=torch.minimum(Z.clamp_min(0),uu[:,None,:])
                cost=(((Z@self.B.T-ww[:,None,:])*self.weights[int(flag)])**2).sum(2).masked_fill(~valid,float('inf'))
                z[ix]=Z[torch.arange(len(ix),device=w.device),cost.argmin(1)]
        cmd=torch.where(eta>1e-5,z/eta.clamp_min(1e-5),0).clamp(0,self.cap)
        return cmd

class Env:
    def __init__(self,n,d,c,base):
        self.n=n;self.d=torch.device(d);self.c=c;self.base=base;self.alloc=Allocator(c,self.d);self.B=self.alloc.B
        self.cap=float(c['fmax']); self.p=self.t(base['positionKp']);self.i=self.t(base['positionKi']);self.v=self.t(base['positionKd'])
        self.ap=self.t(base['attitudeKp']);self.ai=self.t(base['attitudeKi']);self.ad=self.t(base['attitudeKd'])
        self.perm=torch.tensor(PERM,device=self.d);self.gvec=self.t([0,0,9.81])
    def t(self,x):return torch.as_tensor(x,device=self.d,dtype=torch.float32)
    def reset(self,seed,stage=2,expert=0,bank=None):
        n=self.n;d=self.d;c=self.c;self.rng=torch.Generator(device=d).manual_seed(int(seed))
        def rand(*sz):return torch.rand(sz,device=d,generator=self.rng)
        def zeros(*sz):return torch.zeros(sz,device=d)
        if bank is None:
            frac=rand(n,1); self.rot=torch.randint(0,4,(n,),generator=self.rng,device=d)
            u=rand(n);v=rand(n)
            if expert==0:
                self.loss=.08+.42*v if stage==0 else torch.where(u<.25,.5+.25*v,.08+.42*v)
            else:
                self.loss=.20+.55*v if stage==0 else torch.where(u<.22,1.,torch.where(u<.6,.65+.35*v,.1+.55*v))
            self.loss=torch.where(u>.87,0.,self.loss)
            self.ft=9.5+3*rand(n)
            self.delta=(2*rand(n,3)-1)*self.t([.8,.8,.25]);self.delta[:,2]+=.08
        else:
            b=self.t(bank); self.rot=b[:,0].long(); self.loss=b[:,1];self.ft=b[:,2];frac=b[:,3:4];self.delta=b[:,4:7]
        self.mass=(c['lightMass']+(c['mass']-c['lightMass'])*frac)*(1+.06*(2*rand(n,1)-1))
        rp=self.t(c['lightRP'])+(self.t(c['loadedRP'])-self.t(c['lightRP']))*frac
        self.J=torch.cat([rp*(.7+.6*rand(n,2)),c['yawJRange'][0]+(c['yawJRange'][1]-c['yawJRange'][0])*rand(n,1)],1)
        self.rd=torch.cat([self.t(c['rollPitchDrag'])*(.6+.8*rand(n,2)),c['yawDragRange'][0]+(c['yawDragRange'][1]-c['yawDragRange'][0])*rand(n,1)],1)
        self.drag=self.t([.18,.18,.25])*(.6+.8*rand(n,3));self.wind=(2*rand(n,3)-1)*self.t([.18,.18,.07])
        motor=c['motorResponseLight']+(c['motorResponseLoaded']-c['motorResponseLight'])*frac
        self.alphaPlant=1-torch.exp(-DT/(motor*(.55+.9*rand(n,1))))
        self.alphaProxy=1-math.exp(-DT/c['motorTau'])
        self.x=zeros(n,12);self.x[:,2]=.9;self.x[:,:2]=(rand(n,2)-.5)*.07
        self.x[:,3:6]=(rand(n,3)-.5)*.06; self.x[:,6:8]=(rand(n,2)-.5)*.025
        hover=(self.mass*9.81/4).expand(-1,4)
        self.f=hover.clone();self.proxy=hover.clone();self.cmd=hover.clone();self.eta=torch.ones_like(hover);self.raw=self.eta.clone()
        self.P=torch.full_like(hover,.01);self.ip=zeros(n,3);self.ia=zeros(n,3);self.gain=torch.ones(n,6,device=d)
        self.latch=zeros(n).bool();self.dwell=zeros(n);self.edwell=zeros(n);self.em=zeros(n).bool();self.emr=zeros(n,3);self.emt=zeros(n)
        self.done=zeros(n).bool();self.bad=zeros(n).bool();self.landed=zeros(n).bool();self.k=0
        self.trackse=zeros(n);self.trackn=zeros(n);self.tailse=zeros(n);self.tailn=zeros(n);self.faultse=zeros(n);self.faultn=zeros(n)
        self.max_tilt=zeros(n);self.min_z=torch.full((n,),.9,device=d);self.max_emtilt=zeros(n)
        return self.obs()
    def ref(self,original=False):
        t=self.k*DT;u=max(0,min(1,(t-8)/6));s=10*u**3-15*u**4+6*u**5;sd=(30*u*u-60*u**3+30*u**4)/6
        r=self.delta*s+self.t([0,0,.9]);rv=self.delta*sd
        if not original:
            er=self.emr.clone();er[:,2]=(er[:,2]-.22*(t-self.emt).clamp_min(0)).clamp_min(.18)
            ev=torch.zeros_like(rv);ev[:,2]=torch.where(er[:,2]>.18,-.22,0.)
            r=torch.where(self.em[:,None],er,r);rv=torch.where(self.em[:,None],ev,rv)
        return r,rv
    def obs(self):
        r,rv=self.ref();x=self.x;angles=x[:,6:9].clone();angles[:,2]=torch.atan2(angles[:,2].sin(),angles[:,2].cos())
        # Vendor order -> legacy actor order; scale thrust by calibrated limit.
        eta=torch.empty_like(self.eta);eta[:,self.perm]=self.eta
        f=torch.empty_like(self.proxy);f[:,self.perm]=self.proxy
        return torch.cat([(r-x[:,:3])/2,(rv-x[:,3:6])/2,angles,x[:,9:]/5,self.ip/2,self.ia/.5,eta-1,f/self.cap,self.gain-1,torch.full((self.n,1),min(1,self.k/480),device=self.d)],1).clamp(-5,5)
    def step(self,action):
        c=self.c;G=self.gain;d=(1-self.eta.amin(1)).clamp(0,1)
        sc=c['gainAmplitude']*((d-c['gateStart'])/c['gateWidth']).clamp(0,1)
        self.gain=(sc[:,None]*action.clamp(-1,1)).exp();G=self.gain
        rew=torch.zeros(self.n,device=self.d)
        for _ in range(SUB):
            t=self.k*DT;live=~self.done;x=self.x
            truth=torch.ones_like(self.eta);truth.scatter_(1,self.rot[:,None],(1-self.loss*(t>=self.ft))[:,None])
            # Speed proxy uses the previous requested command; sensor sees attenuated thrust.
            fnew=((1-self.alphaPlant)*self.f.sqrt()+self.alphaPlant*(self.cmd*truth).sqrt()).square()
            pnew=((1-self.alphaProxy)*self.proxy.sqrt()+self.alphaProxy*self.cmd.sqrt()).square()
            meas=(fnew+.025*torch.randn(fnew.shape,device=self.d,generator=self.rng)).clamp_min(0)
            pp=self.P+c['estimatorQ'];R=(.055+.15*(self.cmd-pnew).abs()).square()
            K=pp*pnew/(pnew.square()*pp+R)
            self.raw=torch.where(pnew>=.5,(self.raw+K*(meas-pnew*self.raw)).clamp(0,1),self.raw)
            self.P=torch.where(pnew>=.5,(1-K*pnew).square()*pp+K.square()*R,self.P)
            self.eta=torch.where(self.raw>.965,1.,self.raw);self.proxy=pnew
            mineta=self.eta.amin(1); mass=self.mass[:,0]
            self.dwell=torch.where(4*self.cap*mineta<1.08*mass*9.81,self.dwell+DT,0.)
            self.latch|=self.dwell>=.15
            level=2*self.cap*(torch.minimum(self.eta[:,0],self.eta[:,3])+torch.minimum(self.eta[:,1],self.eta[:,2]))
            self.edwell=torch.where(self.latch&(level<1.01*mass*9.81),self.edwell+DT,0.)
            newem=~self.em&(self.edwell>=.2)
            self.emr=torch.where(newem[:,None],x[:,:3],self.emr);self.emt=torch.where(newem,t,self.emt);self.em|=newem
            r,rv=self.ref();e=r-x[:,:3];ev=rv-x[:,3:6]
            ip=(self.ip+DT*e).clamp(-2,2)
            a=(G[:,0:1]*self.p*e+G[:,1:2]*self.i*ip+G[:,2:3]*self.v*ev).clamp(-3,3)
            p,th,y=x[:,6:9].unbind(1);cy=y.cos();sy=y.sin();sp=p.sin();cp=p.cos();st=th.sin();ct=th.cos()
            ax=cy*a[:,0]+sy*a[:,1];ay=-sy*a[:,0]+cy*a[:,1]
            target=torch.stack([torch.atan2(-ay,9.81+a[:,2]).clamp(-self.base['tiltLimit'],self.base['tiltLimit']),torch.atan2(ax,9.81+a[:,2]).clamp(-self.base['tiltLimit'],self.base['tiltLimit']),torch.zeros_like(p)],1)
            ae=target-x[:,6:9];ae=torch.atan2(ae.sin(),ae.cos());ae[:,2]=torch.where(self.latch,0.,ae[:,2])
            ia=(self.ia+DT*ae).clamp(-.5,.5);ia[:,2]=torch.where(self.latch,0.,ia[:,2])
            w=x[:,9:];tau=G[:,3:4]*self.ap*ae+G[:,4:5]*self.ai*ia-G[:,5:6]*self.ad*w
            # Preserve small yaw damping when yaw angle is relinquished.
            tau[:,2]=torch.where(self.latch,(-.025*w[:,2]).clamp(-.08,.08),tau[:,2])
            F=mass*(9.81+a[:,2])/(cp*ct).clamp_min(.65);desired=torch.cat([F[:,None],tau],1)
            cmd=self.alloc(desired,self.eta,self.latch);res=desired-(cmd*self.eta)@self.B.T
            ip[:,2]=torch.where((res[:,0].abs()>.05)&(res[:,0]*e[:,2]>0),self.ip[:,2],ip[:,2])
            ip[:,:2]=torch.where(((res[:,1:3].norm(dim=1)>.015)|(res[:,0].abs()>.15))[:,None],self.ip[:,:2],ip[:,:2])
            ia=torch.where((res[:,1:].abs()>.005)&(res[:,1:]*ae>0),self.ia,ia);ia[:,2]=torch.where(self.latch,0.,ia[:,2])
            self.ip=ip;self.ia=ia;self.f=fnew;self.cmd=cmd
            u=fnew@self.B.T
            rz=torch.stack([cy*st*cp+sy*sp,sy*st*cp-cy*sp,ct*cp],1)
            acc=(rz*u[:,:1]-self.drag*x[:,3:6]+self.wind)/self.mass-self.gvec
            wd=(u[:,1:]-torch.cross(w,self.J*w,dim=1)-self.rd*w)/self.J
            wn=w+DT*wd;vx=x[:,3:6]+DT*acc;pos=x[:,:3]+DT*vx
            uu,vv,zz=wn.unbind(1);den=ct.clamp_min(.15)
            angles=x[:,6:9]+DT*torch.stack([uu+sp*st/den*vv+cp*st/den*zz,cp*vv-sp*zz,sp/den*vv+cp/den*zz],1)
            xx=torch.cat([pos,vx,angles,wn],1);tilt=angles[:,:2].abs().amax(1)
            self.max_tilt=torch.maximum(self.max_tilt,torch.where(live,tilt,0));self.min_z=torch.minimum(self.min_z,torch.where(live,pos[:,2],self.min_z))
            self.max_emtilt=torch.maximum(self.max_emtilt,torch.where(live&self.em,tilt,0))
            ground=pos[:,2]<=.18
            okland=live&ground&self.em&(self.max_emtilt<=.5)&(tilt<=.25)&(vx[:,2].abs()<=.5)&(vx[:,:2].norm(dim=1)<=.5)
            bad=live&((~torch.isfinite(xx).all(1))|(tilt>1.0)|(pos[:,:2].norm(dim=1)>7)|(ground&~okland))
            self.bad|=bad;self.landed|=okland;self.done|=bad|okland
            orig,_=self.ref(True);err=(orig-pos).square().sum(1)
            track=live&(t>=8)&(t<=14);tail=live&(t>=16);fault=live&(t>=self.ft)
            self.trackse+=torch.where(track,err,0);self.trackn+=track;self.tailse+=torch.where(tail,err,0);self.tailn+=tail
            self.faultse+=torch.where(fault,err,0);self.faultn+=fault
            cost=5*(r-pos).square().sum(1)+1.5*tilt.square()+.03*wn[:,:2].square().sum(1)+.02*(G-1).square().sum(1)+.15*((cmd/self.cap-.92).clamp_min(0)/.08).square().mean(1)
            reward=-cost-150*bad.float()+10*okland.float()
            rew+=torch.where(live,torch.nan_to_num(reward,nan=-150.,neginf=-150.,posinf=-150.).clamp(-200,10),0)
            self.x=torch.where(live[:,None],torch.nan_to_num(xx).clamp(-1e3,1e3),x);self.k+=1
        return self.obs(),rew/SUB,self.done|(self.k>=DECISIONS*SUB)
    def metrics(self):
        track=(self.trackse/self.trackn.clamp_min(1)).sqrt();tail=(self.tailse/self.tailn.clamp_min(1)).sqrt()
        good=(~self.bad)&(~self.landed)&(self.max_tilt<=.35)&(self.min_z>=.2)&(track<=.25)&(tail<=.2)&(self.x[:,3:6].norm(dim=1)<=.2)
        rm=(self.faultse/self.faultn.clamp_min(1)).sqrt()
        return good,self.landed,self.bad,rm,track,tail
