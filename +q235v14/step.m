function [o,reward,done,s]=step(action,s)
c=s.c;action=double(action(:));assert(numel(action)==6&&all(isfinite(action)),'Invalid action');
if s.done,o=q235v14.observation(s);reward=0;done=true;return;end
s.gain=q235v14.gain(action,s.eta,c);s.lastAlpha=1;s.govScale=1;
if ismember(c.variant,[2 3])
 [r,rv]=q235v14.reference(s,false);[r,rv,s.govScale]=q235v14.govern(r,rv,s.x,s.eta,s.P,s.mass,c,s.em);
 [s.gain,s.lastAlpha]=q235v14.supervise(s.gain,s.x,r,rv,s.ip,s.ia,s.eta,s.P,s.f,s.cmd,s.mass,s.latch,c);
end
reward=0;
for sub=1:c.sub
 t=s.k*c.dt;x=s.x;truth=ones(4,1);if t>=s.ft,truth(s.rot)=1-s.loss;end
 fnew=((1-s.alphaPlant)*sqrt(s.f)+s.alphaPlant*sqrt(s.cmd.*truth)).^2;
 pnew=((1-s.alphaProxy)*sqrt(s.proxy)+s.alphaProxy*sqrt(s.cmd)).^2;
 if isempty(s.noiseSequence),noise=randn(4,1);else,noise=s.noiseSequence(:,s.k+1);end
 y=max(0,fnew+c.sensorNoise*noise+c.sensorBias);
 s.measurementHistory=[s.measurementHistory(:,2:end) y];meas=s.measurementHistory(:,1);
 [s.raw,s.P,s.eta,s.I]=q235v14.estimate(s.raw,s.P,s.I,pnew,meas,s.cmd,c,ismember(c.variant,[1 3]));s.proxy=pnew;
 if 4*c.fmax*min(s.eta)<1.08*s.mass*9.81,s.dwell=s.dwell+c.dt;else,s.dwell=0;end
 s.latch=s.latch||s.dwell>=.15;
 level=2*c.fmax*(min(s.eta([1 4]))+min(s.eta([2 3])));
 if s.latch&&level<1.01*s.mass*9.81,s.edwell=s.edwell+c.dt;else,s.edwell=0;end
 if ~s.em&&s.edwell>=.2,s.em=true;s.emr=x(1:3);s.emt=t;end
 [r,rv]=q235v14.reference(s,false);rReward=r;
 if ismember(c.variant,[2 3]),[r,rv,s.govScale]=q235v14.govern(r,rv,x,s.eta,s.P,s.mass,c,s.em);end
 [s.cmd,s.ip,s.ia]=q235v14.control(x,r,rv,s.ip,s.ia,s.gain,s.eta,s.latch,s.mass,c);
 s.f=fnew;xx=q235v14.propagate(x,fnew,s.mass,s.J,s.rd,s.drag,s.wind,c);pos=xx(1:3);vx=xx(4:6);tilt=max(abs(xx(7:8)));
 s.maxTilt=max(s.maxTilt,tilt);s.minZ=min(s.minZ,pos(3));if s.em,s.maxEmTilt=max(s.maxEmTilt,tilt);end
 ground=pos(3)<=.18;okland=ground&&s.em&&s.maxEmTilt<=.5&&tilt<=.25&&abs(vx(3))<=.5&&norm(vx(1:2))<=.5;
 bad=~all(isfinite(xx))||tilt>1||norm(pos(1:2))>7||(ground&&~okland);
 s.bad=s.bad||bad;s.landed=s.landed||okland;s.done=s.bad||s.landed;
 [orig,~]=q235v14.reference(s,true);err=sum((orig-pos).^2);
 if t>=8&&t<=14,s.trackse=s.trackse+err;s.trackn=s.trackn+1;end
 if t>=16,s.tailse=s.tailse+err;s.tailn=s.tailn+1;end
 if t>=s.ft,s.faultse=s.faultse+err;s.faultn=s.faultn+1;end
 % Original V13 reward; reference governance does not make scoring easier.
 cost=5*sum((rReward-pos).^2)+1.5*tilt^2+.03*sum(xx(10:11).^2)+.02*sum((s.gain-1).^2)+.15*mean((max(0,s.cmd/c.fmax-.92)/.08).^2);
 rr=-cost-150*double(bad)+10*double(okland);if ~isfinite(rr),rr=-150;end
 reward=reward+q235v14.clip(rr,-200,10);xx(~isfinite(xx))=0;s.x=q235v14.clip(xx,-1e3,1e3);s.k=s.k+1;
 if s.done,break;end
end
reward=reward/c.sub;s.done=s.done||s.k>=c.decisions*c.sub;done=s.done;o=q235v14.observation(s);
end
