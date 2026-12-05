function [g,w]=q235_v13_action(z,cfg,mode)
% Two transferred TD3 experts and channel-wise fixed-expert residual mix.
z=double(z(:));assert(numel(z)==33);
a=infer(cfg.actorA,z);b=infer(cfg.actorB,z);
d=max(0,min(1,-min(z(19:22))));
if mode==2
 w=repmat([1 0 0],6,1);act=a;
elseif mode==3
 w=repmat([0 1 0],6,1);act=b;
elseif mode==4
 s=max(0,min(1,(d-.3)/.4));wb=cfg.mix.low(:)+(cfg.mix.high(:)-cfg.mix.low(:))*s;
 rho=cfg.mix.rho(:);w=[rho.*(1-wb),rho.*wb,1-rho];act=w(:,1).*a+w(:,2).*b;
else
 w=repmat([0 0 1],6,1);act=zeros(6,1);
end
sc=cfg.gainAmplitude*max(0,min(1,(d-cfg.gateStart)/cfg.gateWidth));
g=exp(sc*max(-1,min(1,act)));
end
function z=infer(p,z)
j=1;
for k=1:3
 n=p(j);m=p(j+1);j=j+2;W=reshape(p(j:j+n*m-1),n,m);j=j+n*m;b=p(j:j+n-1);j=j+n;
 z=W*z+b;if k<3,z=max(0,z);else,z=tanh(z);end
end
end
