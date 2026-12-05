"""GPU-native reset and compact immutable reference tables for v0.8.1.
Legacy reset is preserved for exact reproduction of existing NumPy noise banks.
No reward, plant, allocator or policy update changes.
"""
import torch
from env_v081 import EnvV081, DT, STEPS

class FaultTruth:
    def __init__(self, rot, loss, ft, dtype):
        self.delta = torch.nn.functional.one_hot(rot,4).to(dtype)*loss[:,None]
        self.ft = ft
        self.t = torch.arange(STEPS+1,device=ft.device,dtype=dtype)*DT
    def __getitem__(self,k):
        return 1-self.delta*(self.t[k]>=self.ft)[:,None]

class EnvV082(EnvV081):
    def __init__(self,n,device,dtype=torch.float32):
        super().__init__(n,device,dtype)
        self.amps=self.tensor([[.65,.45,.20],[.55,-.65,.16]])
        self.freqs=self.tensor([[.48,.384,.336],[.60,.42,.60]])
        t=torch.arange(STEPS+1,device=self.d,dtype=self.dtype)*DT
        phase=t[:,None,None]*self.freqs[None,:,:]
        self.small_refs=self.amps[None,:,:]*(1-phase.cos())+self.zero
        self.small_velrefs=self.amps[None,:,:]*self.freqs[None,:,:]*phase.sin()
        self.compact=False
    def ref(self):
        if self.compact:
            return self.small_refs[self.k].index_select(0,self.kind0), self.small_velrefs[self.k].index_select(0,self.kind0)
        return super().ref()
    def reset(self,cases):
        # Existing test and MATLAB noise seeds must keep their original semantics.
        self.compact=False
        return super().reset(cases)
    def reset_gpu(self, seed, case_tensors=None, *, loss_min=.15, loss_max=.55, healthy_fraction=.125, noise=None):
        """Generate cases on device; same-device deterministic for fixed seed.
        Optional preloaded (rot,loss,ft,kind) tensors (rot 0..3, kind 1..2).
        Optional noise [n,480,4] supports exact-noise parity tests.
        Train only: RNG is not compatible with legacy per-case NumPy seeds.
        """
        if not (0<=loss_min<=loss_max<=1 and 0<=healthy_fraction<=1): raise ValueError('invalid curriculum range')
        n=self.n; d=self.d; dtype=self.dtype
        g=torch.Generator(device=d).manual_seed(int(seed))
        self.rng=g; self.cases=None; self.compact=True; self.ready=True
        if case_tensors is None:
            self.rot=torch.randint(0,4,(n,),device=d,generator=g)
            self.loss=torch.rand(n,device=d,dtype=dtype,generator=g)*(loss_max-loss_min)+loss_min
            self.loss=torch.where(torch.rand(n,device=d,generator=g)<healthy_fraction,0,self.loss)
            self.ft=3+3*torch.rand(n,device=d,dtype=dtype,generator=g)
            self.kind=torch.randint(1,3,(n,),device=d,generator=g)
        else:
            self.rot,self.loss,self.ft,self.kind=case_tensors
            if any(x.shape!=(n,) or x.device!=torch.device(d) for x in case_tensors):
                # cuda vs cuda:0 is normalized by tensor device below
                if any(x.shape!=(n,) or x.device!=self.B.device for x in case_tensors): raise ValueError('invalid case tensor shape/device')
            self.rot=self.rot.long();self.kind=self.kind.long();self.loss=self.loss.to(dtype);self.ft=self.ft.to(dtype)
        self.kind0=self.kind-1
        self.amp=self.amps[self.kind0]; self.freq=self.freqs[self.kind0]
        if noise is None:
            self.noise=torch.randn((STEPS,n,4),device=d,dtype=dtype,generator=g).transpose(0,1)
        else:
            if noise.shape!=(n,STEPS,4) or noise.device!=self.B.device: raise ValueError('invalid noise shape/device')
            self.noise=noise.to(dtype)
        # Do not retain the old full reference/truth tables if switching modes.
        for key in ('refs','velrefs'):
            if hasattr(self,key): delattr(self,key)
        self.truth=FaultTruth(self.rot,self.loss,self.ft,dtype)
        self.x=torch.zeros((n,12),device=d,dtype=dtype); self.x[:,2]=1
        self.f=torch.full((n,4),1.2*9.81/4,device=d,dtype=dtype)
        self.eta=torch.ones_like(self.f); self.raw=self.eta.clone();self.P=.06*self.I.clone()
        self.ip=torch.zeros((n,3),device=d,dtype=dtype); self.ia=self.ip.clone();self.gain=torch.ones((n,6),device=d,dtype=dtype)
        self.k=0; self.failed=torch.zeros(n,device=d,dtype=torch.bool); self.latched=self.failed.clone(); self.ground=self.failed.clone()
        self.rs=torch.zeros(n,device=d,dtype=dtype)
        for key in ('se','post','peak','mae','sat'):setattr(self,key,self.rs.clone())
        self.min_z=torch.ones_like(self.rs)
        self.detected=torch.zeros_like(self.eta,dtype=torch.bool);self.dwell=torch.zeros_like(self.eta,dtype=torch.int32)
        return self.obs()
