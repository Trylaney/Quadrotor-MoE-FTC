function a=modeAction(o,c,mode)
if mode==1,a=zeros(6,1);return;end
if mode==3,a=q235v14.probe(q235v14.loadActor(c.agentB),o);return;end
if mode==9,a=q235v14.probe(q235v14.loadActor(c.agentC),o);return;end
a=q235v14.probe(q235v14.loadActor(c.agentA),o);
if mode==4
 b=q235v14.probe(q235v14.loadActor(c.agentB),o);d=q235v14.clip(-min(o(19:22)),0,1);s=q235v14.clip((d-.3)/.4,0,1);wb=c.mix.low(:)+(c.mix.high(:)-c.mix.low(:))*s;rho=c.mix.rho(:);a=rho.*((1-wb).*a+wb.*b);
end
end
