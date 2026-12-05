function [cmd,ip,ia,latched,e]=v11_control_step(x,eta,ip,ia,g,latched,r,rv,mass,c)
% Extracted controller; c must be the original single-precision config.
% Output cmd is nominal thrust in N, not RPM or actual faulty thrust.
dt=single(c.dt);e=r-x(1:3);ev=rv-x(4:6);
    latched=latched || min(eta)<=single(.43);
    ip=max(-c.ipMax,min(c.ipMax,ip+dt*e));a=g(1)*c.kp.*e+g(2)*c.ki.*ip+g(3)*c.kd.*ev;a=max(-4,min(single([4;4;5]),a));
    p=x(7);th=x(8);y=x(9);sy=sin(y);cy=cos(y);ax=a(1);ay=a(2);
    if latched, ax=cy*a(1)+sy*a(2);ay=-sy*a(1)+cy*a(2); end
    thd=max(-c.tiltMax,min(c.tiltMax,atan2(ax,c.g+a(3))));phd=max(-c.tiltMax,min(c.tiltMax,atan2(-ay,c.g+a(3))));
    ae=[phd;thd;single(0)]-x(7:9);ae=atan2(sin(ae),cos(ae));if latched, ae(3)=0;end
    ia=max(-c.iaMax,min(c.iaMax,ia+dt*ae));if latched,ia(3)=0;end
    tau=g(4)*c.ap.*ae+g(5)*c.ai.*ia-g(6)*c.ad.*x(10:12);if latched,tau(3)=0;end
    thrust=mass*(c.g+a(3))/max(single(.65),cos(p)*cos(th));cmd=q235.allocate_v091([thrust;tau],eta,latched,c);
end
