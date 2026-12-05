function [eta,raw,P,detected,dwell]=v11_estimator_step(f,u,raw,P,detected,dwell,noise,c)
% f: nominal actuator thrust proxy (N), u: measured rotor wrench [N; Nm].
% noise is optional synthetic measurement noise, not fault ground truth.
% Original estimator; requires a separately validated wrench observer.
    H=c.B.*f.'; I=eye(4,'single');P=P+c.kfQ*I;PH=P*H';K=(PH)/(H*PH+c.kfR); raw=max(0,min(1,raw+K*(u+sqrt(diag(c.kfR)).*noise-H*raw))); A=I-K*H;P=A*P*A'+K*c.kfR*K';P=(P+P')/2;
    low=raw<=single(.05)&f>=single(.5)&~detected;dwell(~low)=0;dwell(low)=dwell(low)+1;detected=detected|dwell>=3;eta=raw;eta(detected)=0;
end
