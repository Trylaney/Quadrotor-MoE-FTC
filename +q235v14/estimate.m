function [raw,P,eta,I]=estimate(raw,P,I,f,y,cmd,c,useIMM)
f=f(:); y=y(:);cmd=cmd(:);R=(.055+.15*abs(cmd-f)).^2;
if useIMM
 [I,raw,P]=q235v14.immUpdate(I,f,y,R,c);
else
 for j=1:4
  if f(j)>=.5
   pp=P(j)+c.estimatorQ;K=pp*f(j)/(f(j)^2*pp+R(j));
   raw(j)=q235v14.clip(raw(j)+K*(y(j)-f(j)*raw(j)),0,1);
   P(j)=(1-K*f(j))^2*pp+K^2*R(j);
  end
 end
end
eta=raw;eta(eta>.965)=1;
end
