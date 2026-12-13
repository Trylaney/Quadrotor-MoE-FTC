function [g,w]=q235_v14_action(z,c,mode)
% Deploy actual saved MATLAB RL agents, deterministic actor getAction.
z=double(z(:));assert(numel(z)==33&&all(isfinite(z)));w=repmat([1 0 0],6,1);
if mode==3
 act=q235v14.probe(q235v14.loadActor(c.agentB),z);w=repmat([0 1 0],6,1);
elseif mode==4
 a=q235v14.probe(q235v14.loadActor(c.agentA),z);b=q235v14.probe(q235v14.loadActor(c.agentB),z);
 d=q235v14.clip(-min(z(19:22)),0,1);s=q235v14.clip((d-.3)/.4,0,1);wb=c.mix.low(:)+(c.mix.high(:)-c.mix.low(:))*s;rho=c.mix.rho(:);
 w=[rho.*(1-wb),rho.*wb,1-rho];act=w(:,1).*a+w(:,2).*b;
elseif mode==9
 act=q235v14.probe(q235v14.loadActor(c.agentC),z);
elseif ismember(mode,[2 6 7 8])
 act=q235v14.probe(q235v14.loadActor(c.agentA),z);
else
 error('Invalid learned mode %d',mode);
end
assert(all(isfinite(act)));g=q235v14.gain(act,1+z(19:22),c);
end
