function [g,alpha,risk]=supervise(g,x,r,rv,ip,ia,eta,P,meas,cmd,m,latched,c)
% Nominal finite-horizon comparison, with conservative efficiency estimate.
% No true fault labels, no future measurements, no formal safety certificate.
alpha=1;risk=0;if all(eta==1)||all(abs(g-1)<1e-12),return;end
lo=q235v14.clip(eta-c.uncertaintyK*sqrt(max(P,0)),0,1);
frac=q235v14.clip((m-c.lightMass)/max(eps,c.loadedMass-c.lightMass),0,1);
J=[c.lightRP(:)+(c.loadedRP(:)-c.lightRP(:))*frac;mean(c.yawJRange)];rd=[c.rollPitchDrag(:);mean(c.yawDragRange)];
motor=c.motorResponseLight+(c.motorResponseLoaded-c.motorResponseLight)*frac;ap=1-exp(-c.dt/motor);
choices=[1 .5 0];loss=inf(1,3);feas=false(1,3);
for j=1:3
 gg=exp(choices(j)*log(g));xx=x;f=max(0,meas(:));u=cmd(:);pi=ip;ai=ia;rr=0;ok=true;
 for k=1:c.predictionSteps
  f=((1-ap)*sqrt(f)+ap*sqrt(max(0,u.*lo))).^2;
  [u,pi,ai]=q235v14.control(xx,r,rv,pi,ai,gg,eta,latched,m,c);
  xx=q235v14.propagate(xx,f,m,J,rd,[.18;.18;.25],zeros(3,1),c);
  if ~all(isfinite(xx)),ok=false;rr=Inf;break;end
  tilt=max(abs(xx(7:8)));z=xx(3);rate=norm(xx(10:11));
  viol=max(0,tilt-c.riskTilt)^2+max(0,c.riskMinZ-z)^2+max(0,rate-c.riskMaxRate)^2;
  rr=rr+5*sum((r-xx(1:3)).^2)+1.5*tilt^2+.03*rate^2+100*viol;
  ok=ok&&tilt<=c.riskTilt&&z>=c.riskMinZ&&rate<=c.riskMaxRate;
 end
 loss(j)=rr;feas(j)=ok;
end
% Largest feasible RL contribution not materially worse than fixed-gain prediction.
threshold=loss(3)*1.05+1e-9;idx=find(feas&loss<=threshold,1);
if isempty(idx),[~,idx]=min(loss);end
alpha=choices(idx);g=exp(alpha*log(g));risk=loss(idx);
end
