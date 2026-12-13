function [o,s]=reset(c,expert,scenario)
% Scenario row: [rotor (1 based), loss, time, payload fraction, dx dy dz].
% Optional explicit fixture fields for parity tests override random draws.
if nargin<3||isempty(scenario)
 frac=rand;rot=randi(4);u=rand;v=rand;
 if expert==1, loss=.08+.42*v;if u<.25,loss=.5+.25*v;end
 else,loss=.1+.55*v;if u<.22,loss=1;elseif u<.6,loss=.65+.35*v;end,end
 if u>.87,loss=0;end
 scenario=[rot loss 9.5+3*rand frac ((2*rand(1,3)-1).*[.8 .8 .25]+[0 0 .08])];
end
s.c=c;s.rot=scenario(1);s.loss=scenario(2);s.ft=scenario(3);frac=scenario(4);s.delta=scenario(5:7).';
s.mass=(c.lightMass+(c.mass-c.lightMass)*frac)*(1+.06*(2*rand-1));
rp=c.lightRP(:)+(c.loadedRP(:)-c.lightRP(:))*frac;
s.J=[rp.*(.7+.6*rand(2,1));c.yawJRange(1)+diff(c.yawJRange)*rand];
s.rd=[c.rollPitchDrag(:).*(.6+.8*rand(2,1));c.yawDragRange(1)+diff(c.yawDragRange)*rand];
s.drag=[.18;.18;.25].*(.6+.8*rand(3,1));s.wind=(2*rand(3,1)-1).*[.18;.18;.07];
motor=c.motorResponseLight+(c.motorResponseLoaded-c.motorResponseLight)*frac;
s.alphaPlant=1-exp(-c.dt/(motor*(.55+.9*rand)));s.alphaProxy=1-exp(-c.dt/c.motorTau);
s.x=zeros(12,1);s.x(3)=.9;s.x(1:2)=(rand(2,1)-.5)*.07;s.x(4:6)=(rand(3,1)-.5)*.06;s.x(7:8)=(rand(2,1)-.5)*.025;
s.f=repmat(s.mass*9.81/4,4,1);s.proxy=s.f;s.cmd=s.f;s.eta=ones(4,1);s.raw=s.eta;s.P=.01*ones(4,1);s.I=q235v14.immInit();s.ip=zeros(3,1);s.ia=s.ip;s.gain=ones(6,1);
s.latch=false;s.dwell=0;s.edwell=0;s.em=false;s.emr=zeros(3,1);s.emt=0;s.done=false;s.bad=false;s.landed=false;s.k=0;s.trackse=0;s.trackn=0;s.tailse=0;s.tailn=0;s.faultse=0;s.faultn=0;s.maxTilt=0;s.minZ=.9;s.maxEmTilt=0;
s.lastAlpha=1;s.govScale=1;s.measurementHistory=repmat(s.f,1,max(1,c.sensorDelaySteps+1));s.noiseSequence=[];
o=q235v14.observation(s);
end
