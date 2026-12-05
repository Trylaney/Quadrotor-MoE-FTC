function v=v11_reference_step(v,t,r,rv,noise,s)
% Single physics step; same FP32 equations as the validated v091 port.
v=single(v(:));if v(62)~=0,return;end
r=single(r(:));rv=single(rv(:));noise=single(noise(:));t=single(t);c=q235.config();dt=single(c.dt);
for key={'B','J','drag','rotDrag','kp','ki','kd','ap','ai','ad','kfR','P0','kfQ','g','fmax','ipMax','iaMax','tiltMax'}
    c.(key{1})=single(c.(key{1}));
end
mass=single(s(5));wind=single(s(6:8));wind=wind(:);ft=single(s(3));rot=s(1)+1;loss=single(s(2));alpha=single(1-exp(-.025/.055));
x=v(1:12);f=v(13:16);eta=v(17:20);raw=v(21:24);P=reshape(v(25:40),4,4);ip=v(41:43);ia=v(44:46);g=v(47:52);detected=logical(v(53:56));dwell=v(57:60);latched=logical(v(61));ground=logical(v(63));minZ=v(64);se=v(65);post=v(66);e=r-x(1:3);ev=rv-x(4:6);
    [cmd,ip,ia,latched,e]=q235.v11_control_step(x,eta,ip,ia,g,latched,r,rv,mass,c);
    p=x(7);th=x(8);y=x(9);sy=sin(y);cy=cos(y);
    f=f+alpha*(cmd-f);trueEta=ones(4,1,'single');if t>=ft,trueEta(rot)=1-loss;end
    u=c.B*(f.*trueEta);sp=sin(p);cp=cos(p);st=sin(th);ct=cos(th);rz=[cy*st*cp+sy*sp;sy*st*cp-cy*sp;ct*cp];
    acc=(rz*u(1)-c.drag.*x(4:6)+wind)/mass-single([0;0;9.81]);w=x(10:12);wd=(u(2:4)-cross(w,c.J.*w)-c.rotDrag.*w)./c.J;
    [eta,raw,P,detected,dwell]=q235.v11_estimator_step(f,u,raw,P,detected,dwell,noise,c);
    ground=ground || x(3)<=0; minZ=min(minZ,x(3));err=norm(e);
    failed=any(~isfinite(x)) || err>8 || max(abs(x(7:8)))>single(1.15);
if ~failed
    if t>=ft,se=se+err^2;post=post+1;end
    x(4:6)=x(4:6)+dt*acc;x(10:12)=x(10:12)+dt*wd;
    w=x(10:12);cs=max(single(.15),ct);ed=[w(1)+sp*st/cs*w(2)+cp*st/cs*w(3);cp*w(2)-sp*w(3);sp/cs*w(2)+cp/cs*w(3)];
    x(1:3)=x(1:3)+dt*x(4:6);x(7:9)=x(7:9)+dt*ed;ground=ground||x(3)<=0;minZ=min(minZ,x(3));
end
v(1:66)=[x;f;eta;raw;P(:);ip;ia;g;single(detected);dwell;single(latched);single(failed);single(ground);minZ;se;post];
end
