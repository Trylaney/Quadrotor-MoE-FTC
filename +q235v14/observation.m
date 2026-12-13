function o=observation(s)
[r,rv]=q235v14.reference(s,false);x=s.x;angles=x(7:9);angles(3)=atan2(sin(angles(3)),cos(angles(3)));
eta=zeros(4,1);f=eta;eta([1 3 4 2])=s.eta;f([1 3 4 2])=s.proxy;
o=q235v14.clip([(r-x(1:3))/2;(rv-x(4:6))/2;angles;x(10:12)/5;s.ip/2;s.ia/.5;eta-1;f/s.c.fmax;s.gain-1;min(1,s.k/480)],-5,5);
end
