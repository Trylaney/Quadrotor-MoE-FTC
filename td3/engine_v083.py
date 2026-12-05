"""Reusable throughput components. No plant or reward changes."""
import time, threading, subprocess, csv, contextlib
import torch
from train import OBS, ACT, TD3

class PackedReplay:
    """One contiguous ring, one gather per sample. All storage on device."""
    def __init__(self,cap,d,obs=OBS,act=ACT):
        self.cap=cap; self.d=d; self.obs=obs;self.act=act;self.size=0;self.pos=0
        self.data=torch.empty((cap,2*obs+act+2),device=d,dtype=torch.float32)
    @torch.no_grad()
    def add(self,s,a,r,n,done):
        v=torch.cat((s,a,r.reshape(-1,1),n,done.reshape(-1,1)),1).float(); m=len(v)
        if m==0:return
        # Keep the most recent cap samples even for oversize writes.
        if m>=self.cap:
            self.data.copy_(v[-self.cap:]);self.pos=0;self.size=self.cap;return
        k=min(m,self.cap-self.pos);self.data[self.pos:self.pos+k].copy_(v[:k]);self.data[:m-k].copy_(v[k:]);self.pos=(self.pos+m)%self.cap;self.size=min(self.cap,self.size+m)
    def sample(self,n):
        if self.size==0:raise RuntimeError('empty replay')
        return self.data[torch.randint(self.size,(n,),device=self.d)].split((self.obs,self.act,1,self.obs,1),1)
    def state(self):return dict(pos=self.pos,size=self.size,data=self.data[:self.size].cpu())
    def load(self,s):
        assert 0<=s['size']<=self.cap and 0<=s['pos']<self.cap
        self.pos=s['pos'];self.size=s['size'];self.data[:self.size].copy_(s['data'])

class FastTD3(TD3):
    """Same TD3 equations, optional fused Adam and network-only BF16 autocast."""
    def __init__(self,d,hp=None,precision='fp32',fused=True):
        super().__init__(d,hp);self.device=torch.device(d);self.precision=precision
        if precision not in ('fp32','tf32','bf16'):raise ValueError(precision)
        if precision=='bf16' and (self.device.type!='cuda' or not torch.cuda.is_bf16_supported()):raise RuntimeError('BF16 CUDA unsupported')
        opts={'fused':True} if fused and self.device.type=='cuda' else {'foreach':True}
        self.oa=torch.optim.Adam(self.a.parameters(),lr=self.hp['actor_lr'],**opts)
        self.oq=torch.optim.Adam(list(self.q1.parameters())+list(self.q2.parameters()),lr=self.hp['critic_lr'],**opts)
    def amp(self):return torch.autocast('cuda',dtype=torch.bfloat16) if self.precision=='bf16' else contextlib.nullcontext()
    def forward(self,net,x):
        # TF32 is process-global: enable only for network call, never dynamics.
        if self.precision=='tf32' and self.device.type=='cuda':
            prev=torch.backends.cuda.matmul.allow_tf32;torch.backends.cuda.matmul.allow_tf32=True
            try:return net(x).float()
            finally:torch.backends.cuda.matmul.allow_tf32=prev
        with self.amp():return net(x).float()
    def update(self,b):
        s,a,r,n,done=b;r=r.reshape(-1,1);done=done.reshape(-1,1).float();self.updates+=1
        # Enable TF32 through backward as well; reset before plant simulation.
        prev=torch.backends.cuda.matmul.allow_tf32
        if self.precision=='tf32' and self.device.type=='cuda':torch.backends.cuda.matmul.allow_tf32=True
        try:
            with torch.no_grad(),self.amp():
                na=(self.at(n).float()+(torch.randn_like(a)*self.hp['target_noise']).clamp(-self.hp['noise_clip'],self.hp['noise_clip'])).clamp(-1,1)
                z=torch.cat((n,na),1);y=r+self.hp['gamma']*(1-done)*torch.minimum(self.qt1(z).float(),self.qt2(z).float())
            z=torch.cat((s,a),1)
            with self.amp():q1=self.q1(z).float();q2=self.q2(z).float()
            loss=(q1-y).square().mean()+(q2-y).square().mean();self.oq.zero_grad(set_to_none=True);loss.backward();self.oq.step()
            if self.updates%self.hp['policy_delay']==0:
                self.q1.requires_grad_(False);self.oa.zero_grad(set_to_none=True)
                with self.amp():al=-self.q1(torch.cat((s,self.a(s).float()),1)).float().mean()
                al.backward();self.oa.step();self.q1.requires_grad_(True)
                with torch.no_grad():
                    for net,tgt in ((self.a,self.at),(self.q1,self.qt1),(self.q2,self.qt2)):
                        torch._foreach_lerp_(list(tgt.parameters()),list(net.parameters()),self.hp['tau'])
            return loss.detach()
        finally:torch.backends.cuda.matmul.allow_tf32=prev

class ActorGraph:
    """Fixed-shape CUDA graph, actor weights remain live; output reused each call."""
    def __init__(self,net,example):
        if not example.is_cuda:raise ValueError('CUDA required')
        self.x=example.clone();stream=torch.cuda.Stream(device=example.device);stream.wait_stream(torch.cuda.current_stream(example.device))
        with torch.cuda.stream(stream),torch.no_grad():
            for _ in range(3):net(self.x)
        torch.cuda.current_stream(example.device).wait_stream(stream);self.g=torch.cuda.CUDAGraph()
        with torch.no_grad(),torch.cuda.graph(self.g):self.y=net(self.x)
    @torch.no_grad()
    def __call__(self,x):
        if x.shape!=self.x.shape or x.dtype!=self.x.dtype or x.device!=self.x.device:raise ValueError('graph shape/type changed')
        self.x.copy_(x);self.g.replay();return self.y

class Telemetry:
    """Optional low-rate nvidia-smi sampling; GPU board power, not wall energy."""
    def __init__(self,index=0,period=1):self.index=index;self.period=period;self.rows=[];self.stop=threading.Event()
    def __enter__(self):
        def poll():
            while not self.stop.is_set():
                try:
                    z=subprocess.check_output(['nvidia-smi','-i',str(self.index),'--query-gpu=utilization.gpu,power.draw,temperature.gpu,memory.used','--format=csv,noheader,nounits'],text=True,timeout=3).strip().split(',')
                    self.rows.append([time.perf_counter(),*[float(x.strip()) for x in z]])
                except (OSError,ValueError,subprocess.SubprocessError):break
                self.stop.wait(self.period)
        self.t=threading.Thread(target=poll,daemon=True);self.t.start();return self
    def __exit__(self,*args):self.stop.set();self.t.join(timeout=4)
    def summary(self,seconds,steps):
        if len(self.rows)<2:return dict(samples=len(self.rows),gpu_util_pct=None,gpu_power_W=None,gpu_temp_C=None,decisions_per_J=None)
        means=[sum(r[i] for r in self.rows)/len(self.rows) for i in (1,2,3)]
        return dict(samples=len(self.rows),gpu_util_pct=means[0],gpu_power_W=means[1],gpu_temp_C=means[2],decisions_per_J=steps/(means[1]*seconds) if means[1]>0 else None)
