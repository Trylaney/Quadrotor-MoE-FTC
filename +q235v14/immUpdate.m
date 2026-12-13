function [I,eta,P]=immUpdate(I,f,y,R,c)
% Three scalar random-walk models per rotor, with Markov mixing and log likelihood.
f=f(:);y=y(:);R=R(:);eta=zeros(4,1);P=eta;T=c.immTransition;
for j=1:4
 if f(j)>=.5
  prev=I.mu(:,j); prior=T.'*prev; xx=zeros(3,1); pp=xx; loglik=xx;
  for k=1:3
   w=prev.*T(:,k)/max(realmin,prior(k));
   x0=sum(w.*I.x(:,j));p0=sum(w.*(I.P(:,j)+(I.x(:,j)-x0).^2))+c.immQ(k);
   e=y(j)-f(j)*x0;S=max(eps,f(j)^2*p0+R(j));K=p0*f(j)/S;
   xx(k)=q235v14.clip(x0+K*e,0,1); pp(k)=max(eps,(1-K*f(j))^2*p0+K^2*R(j));
   loglik(k)=log(max(realmin,prior(k)))-.5*(log(S)+e^2/S);
  end
  w=exp(loglik-max(loglik));I.mu(:,j)=w/sum(w);I.x(:,j)=xx;I.P(:,j)=pp;
 end
 eta(j)=q235v14.clip(sum(I.mu(:,j).*I.x(:,j)),0,1); P(j)=sum(I.mu(:,j).*(I.P(:,j)+(I.x(:,j)-eta(j)).^2));
end
end
