function xx=propagate(x,f,m,J,rd,drag,wind,c)
% Semi-implicit Euler update matching the V13 surrogate ordering.
u=c.B*f;p=x(7);th=x(8);y=x(9);cy=cos(y);sy=sin(y);sp=sin(p);cp=cos(p);st=sin(th);ct=cos(th);
rz=[cy*st*cp+sy*sp;sy*st*cp-cy*sp;ct*cp];acc=(rz*u(1)-drag.*x(4:6)+wind)/m-[0;0;9.81];
w=x(10:12);wd=(u(2:4)-cross(w,J.*w)-rd.*w)./J;wn=w+c.dt*wd;vx=x(4:6)+c.dt*acc;pos=x(1:3)+c.dt*vx;
ct=max(.15,ct);ang=x(7:9)+c.dt*[wn(1)+sp*st/ct*wn(2)+cp*st/ct*wn(3);cp*wn(2)-sp*wn(3);sp/ct*wn(2)+cp/ct*wn(3)];
xx=[pos;vx;ang;wn];
end
