function c = config()
% SI units; world z up, body z thrust up, ZYX Euler angles.
c.dt=.025; c.T=12; c.m=1.2; c.g=9.81; c.J=[.023;.023;.042];
c.arm=.19; c.kYaw=.018; c.drag=[.18;.18;.25]; c.rotDrag=[.025;.025;.035];
a=c.arm/sqrt(2); c.B=[1 1 1 1; a a -a -a; -a a a -a; c.kYaw -c.kYaw c.kYaw -c.kYaw];
c.fmax=7; c.motorTau=.055; c.tiltMax=.45;
c.kp=[1.5;1.5;3.2]; c.ki=[.12;.12;.65]; c.kd=[2.1;2.1;2.7];
c.ap=[5.0;5.0;2.8]; c.ai=[.7;.7;.4]; c.ad=[.65;.65;.45];
c.ipMax=[2;2;2]; c.iaMax=[.5;.5;.5];
c.kfQ=2e-5; c.kfR=diag([.055 .018 .018 .009].^2); c.P0=.06*eye(4);
c.diverge=8; c.obsNoise=.015; c.policyPeriod=4;
end
