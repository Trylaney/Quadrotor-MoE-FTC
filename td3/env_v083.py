"""Exact active-face allocator with fast feasible/healthy path and bounded workspace."""
import torch
from env_v081 import Allocator
from env_v082 import EnvV082

class FastAllocator(Allocator):
    def __init__(self,device,dtype=torch.float32,chunk=8192):
        super().__init__(device,dtype);self.chunk=chunk
        self.normal_maps=self.maps[:,:81*4].contiguous();self.degraded_maps=self.maps[:,81*4:].contiguous()
    def _solve(self,w,upper,degraded):
        maps=self.degraded_maps if degraded else self.normal_maps
        Z=(torch.cat((w,upper),1)@maps).reshape(len(w),-1,4)
        valid=((Z>=-self.tol)&(Z<=upper[:,None,:]+self.tol)).all(2)
        Z=torch.minimum(Z.clamp_min(0),upper[:,None,:])
        residual=(Z@self.B.T-w[:,None,:])*self.D
        cost=residual[:,:,:3 if degraded else 4].square().sum(2).masked_fill(~valid,float('inf'))
        def gather(i):return Z.gather(1,i[:,None,None].expand(-1,1,4)).squeeze(1)
        if not degraded:return gather(cost.argmin(1))
        near=valid&(cost<=cost.min(1,keepdim=True).values+self.tie);yaw=Z@self.B[3]
        ilo=yaw.masked_fill(~near,float('inf')).argmin(1);ihi=yaw.masked_fill(~near,-float('inf')).argmax(1)
        lo=yaw.gather(1,ilo[:,None]);hi=yaw.gather(1,ihi[:,None]);zl=gather(ilo);zh=gather(ihi)
        zmin=gather(yaw.abs().masked_fill(~near,float('inf')).argmin(1))
        return torch.where((lo<0)&(hi>0),(hi*zl-lo*zh)/(hi-lo).clamp_min(1e-15),zmin)
    def __call__(self,w,eta,degraded):
        upper=eta.clamp(0,1)*7;z0=w@self.BI.T;healthy=(eta.min(1).values>=.955)&~degraded
        exact=((z0>=0)&(z0<=upper)).all(1);z=z0.clone()
        # Dynamic compaction may synchronize CUDA; benchmark rather than assume faster.
        for flag,mask in ((False,~healthy&~degraded&~exact),(True,degraded)):
            idx=mask.nonzero(as_tuple=True)[0]
            for ids in idx.split(self.chunk):
                if ids.numel():z[ids]=self._solve(w[ids],upper[ids],flag)
        cmd=torch.where(eta>0,z/eta.clamp_min(1e-15),0).clamp(0,7)
        return torch.where(healthy[:,None],z0.clamp(0,7),cmd)

class EnvV083(EnvV082):
    def __init__(self,n,device,dtype=torch.float32,chunk=8192):
        super().__init__(n,device,dtype);self.alloc=FastAllocator(device,dtype,chunk);self.B=self.alloc.B;self.BI=self.alloc.BI
