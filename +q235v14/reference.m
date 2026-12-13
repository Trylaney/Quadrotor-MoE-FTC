function [r,rv]=reference(s,original)
u=q235v14.clip((s.k*.025-8)/6,0,1);h=10*u^3-15*u^4+6*u^5;hd=(30*u^2-60*u^3+30*u^4)/6;
r=[0;0;.9]+s.delta*h;rv=s.delta*hd;
if ~original&&s.em
 r=s.emr;r(3)=max(.18,r(3)-.22*max(0,s.k*.025-s.emt));rv=[0;0;-.22*double(r(3)>.18)];
end
end
