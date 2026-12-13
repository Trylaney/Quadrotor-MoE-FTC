function [cmd,ip,ia,Ftau]=control(x,r,rv,ip,ia,g,eta,latched,m,c)
% Same weighted allocator and healthy-path saturation as V13.
dt=c.dt;e=r-x(1:3);ev=rv-x(4:6);ip0=ip;ia0=ia;
ip=q235v14.clip(ip+dt*e,-2,2);
a=q235v14.clip(g(1)*c.positionKp(:).*e+g(2)*c.positionKi(:).*ip+g(3)*c.positionKd(:).*ev,-3,3);
y=x(9);ax=cos(y)*a(1)+sin(y)*a(2);ay=-sin(y)*a(1)+cos(y)*a(2);
ph=q235v14.clip(atan2(-ay,9.81+a(3)),-c.tiltLimit,c.tiltLimit);th=q235v14.clip(atan2(ax,9.81+a(3)),-c.tiltLimit,c.tiltLimit);
ae=[ph;th;0]-x(7:9);ae=atan2(sin(ae),cos(ae));if latched,ae(3)=0;end
ia=q235v14.clip(ia+dt*ae,-.5,.5);if latched,ia(3)=0;end
tau=g(4)*c.attitudeKp(:).*ae+g(5)*c.attitudeKi(:).*ia-g(6)*c.attitudeKd(:).*x(10:12);
if latched,tau(3)=q235v14.clip(-.025*x(12),-.08,.08);end
F=m*(9.81+a(3))/max(.65,cos(x(7))*cos(x(8)));Ftau=[F;tau];
if all(eta==1)&&~latched
 base=q235v14.clip(F,0,4*c.fmax)/4;d=c.B\[0;tau];alpha=1;
 for j=1:4,if d(j)>0,alpha=min(alpha,(c.fmax-base)/d(j));elseif d(j)<0,alpha=min(alpha,base/(-d(j)));end,end
 cmd=q235v14.clip(base+q235v14.clip(alpha,0,1)*d,0,c.fmax);
else
 [cmd,~]=q235_v13_allocate(Ftau,eta,c.B,m,c.fmax,latched);
end
res=Ftau-c.B*(cmd.*eta);
if abs(res(1))>.05&&res(1)*e(3)>0,ip(3)=ip0(3);end
if norm(res(2:3))>.015||abs(res(1))>.15,ip(1:2)=ip0(1:2);end
for j=1:3,if abs(res(j+1))>.005&&res(j+1)*ae(j)>0,ia(j)=ia0(j);end,end
if latched,ia(3)=0;end
end
