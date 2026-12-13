function q235_upgrade_test(base)
% Runtime tests (MATLAB + RL/DL required). Not a Simscape flight result.
if nargin<1,base=q235_upgrade_setup();end
c=q235v14.config(base);rng(2351400,'twister');
% Healthy gate and exact active-set allocator bounds.
assert(isequal(q235v14.gain(ones(6,1),ones(4,1),c),ones(6,1)));
eta=[.45;1;1;1];[cmd,~]=q235_v13_allocate([17;.2;-.2;0],eta,c.B,c.mass,c.fmax,true);assert(all(cmd>=0&cmd<=c.fmax));
% IMM probability, covariance, boundedness and sustained fault detection.
I=q235v14.immInit();f=5*ones(4,1);R=.055^2*ones(4,1);
for k=1:80,y=f;if k>20,y(2)=2.5;end;[I,e,P]=q235v14.immUpdate(I,f,y,R,c);assert(max(abs(sum(I.mu,1)-1))<1e-12&&all(e>=0&e<=1)&&all(P>=0));end
assert(abs(e(2)-.5)<.1,'IMM does not track a constant fault');
% Run both baseline and enhanced surrogate, including noise and full motor loss.
for variant=[0 3]
 c.variant=variant;rng(9,'twister');[o,s]=q235v14.reset(c,1,[1 1 10 .5 .4 .3 .08]);s.noiseSequence=zeros(4,720);
 assert(isequal(size(o),[33 1]));
 for k=1:180,[o,r,d,s]=q235v14.step(zeros(6,1),s);assert(all(isfinite(o))&&isfinite(r)&&all(s.cmd>=0&s.cmd<=c.fmax+1e-9));if d,break;end,end
 assert(d,'Episode failed to terminate');
end
% Test a nonzero action and supervisor under fault.
x=[0;0;.9;zeros(9,1)];eta=[.6;1;1;1];P=1e-4*ones(4,1);
[g,alpha]=q235v14.supervise(q235v14.gain(.5*ones(6,1),eta,c),x,[.2;0;.9],zeros(3,1),zeros(3,1),zeros(3,1),eta,P,4*ones(4,1),4*ones(4,1),c.lightMass,false,c);
assert(all(isfinite(g))&&all(g>0)&&ismember(alpha,[0 .5 1]));
c.variant=0;env=q235v14.environment(c,1);validateEnvironment(env);
% Independent PyTorch-exported gain fixture from the original V13 release.
fixture=jsondecode(fileread(fullfile(base,'results/training/matlab_inference_probe.json')));
[na,ra]=q235v14.readActor(fullfile(base,'results/training/expert0/actor.json'));
[nb,rb]=q235v14.readActor(fullfile(base,'results/training/expert1/actor.json'));
[oInfo,aInfo]=q235v14.specs();a=rlContinuousDeterministicActor(na,oInfo,aInfo);b=rlContinuousDeterministicActor(nb,oInfo,aInfo);z=fixture.obs.';
A=q235v14.probe(a,z);B=q235v14.probe(b,z);
assert(max(abs(A-q235v14.actorReference(ra,z)),[],'all')<=3e-5&&max(abs(B-q235v14.actorReference(rb,z)),[],'all')<=3e-5);
for i=1:size(z,2)
 ee=1+z(19:22,i);d=q235v14.clip(-min(z(19:22,i)),0,1);s=q235v14.clip((d-.3)/.4,0,1);wb=c.mix.low(:)+(c.mix.high(:)-c.mix.low(:))*s;rho=c.mix.rho(:);ab=rho.*((1-wb).*A(:,i)+wb.*B(:,i));
 assert(max(abs(q235v14.gain(A(:,i),ee,c)-fixture.gain2(i,:).'))<=fixture.tolerance);
 assert(max(abs(q235v14.gain(B(:,i),ee,c)-fixture.gain3(i,:).'))<=fixture.tolerance);
 assert(max(abs(q235v14.gain(ab,ee,c)-fixture.gain4(i,:).'))<=fixture.tolerance);
end
fprintf('Q235 MATLAB ENVIRONMENT AND ACTOR CHECKS PASS (not a flight validation).\n');
end
