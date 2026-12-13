function g=gain(a,eta,c)
d=q235v14.clip(1-min(eta),0,1);
sc=c.gainAmplitude*q235v14.clip((d-c.gateStart)/c.gateWidth,0,1);
g=exp(sc*q235v14.clip(double(a(:)),-1,1));
end
