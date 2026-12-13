function q235_v14_sfun(b)
% Experimental Simscape controller; measured thrust is an ideal simulation sensor.
b.NumDialogPrms=8; % mass, target, kf, handover, variant, legacy policy, speed ratios, configuration
b.DialogPrmsTunable=repmat({'Nontunable'},1,8);
b.NumInputPorts=1;b.NumOutputPorts=2;
b.SetPreCompInpPortInfoToDynamic;b.SetPreCompOutPortInfoToDynamic;
b.InputPort(1).Dimensions=16;b.InputPort(1).DatatypeID=0;b.InputPort(1).Complexity='Real';b.InputPort(1).DirectFeedthrough=false;
b.OutputPort(1).Dimensions=4;b.OutputPort(2).Dimensions=51;
for i=1:2,b.OutputPort(i).DatatypeID=0;b.OutputPort(i).Complexity='Real';end
b.SampleTimes=[.025 0];b.SimStateCompliance='DefaultSimState';
b.RegBlockMethod('PostPropagationSetup',@dwork);b.RegBlockMethod('InitializeConditions',@init);b.RegBlockMethod('Outputs',@output);b.RegBlockMethod('Update',@update);
end
function dwork(b)
names={'state','rpm','proxy','diagnostics','emergency','imm','supervisor'};dims=[85 4 4 51 7 36 2];b.NumDworks=7;
for k=1:7,b.Dwork(k).Name=names{k};b.Dwork(k).Dimensions=dims(k);b.Dwork(k).DatatypeID=0;b.Dwork(k).Complexity='Real';b.Dwork(k).UsedAsDiscState=true;end
end
function init(b)
m=b.DialogPrm(1).Data;kf=b.DialogPrm(3).Data;p=b.DialogPrm(6).Data;
s=zeros(8,1);s(5)=m;v=q235.final_init(s,p);b.Dwork(1).Data=double(v);rpm=repmat(sqrt(m*9.81/(4*kf)),4,1);b.Dwork(2).Data=rpm;b.Dwork(3).Data=rpm;
imm=q235v14.immInit();b.Dwork(6).Data=[imm.x(:);imm.P(:);imm.mu(:)];b.Dwork(7).Data=[1;1];
b.Dwork(4).Data=[ones(4,1);ones(6,1);double(v(67:84));zeros(4,1);0;imm.mu(:);.1*ones(4,1);1;1];
b.Dwork(5).Data=zeros(7,1);
end
function output(b)
b.OutputPort(1).Data=b.Dwork(2).Data;b.OutputPort(2).Data=b.Dwork(4).Data;
end
function update(b)
t=b.CurrentTime;h=b.DialogPrm(4).Data;if t<h-.025-1e-9,return;end
z=b.InputPort(1).Data(:);assert(all(isfinite(z)),'Nonfinite state or thrust feedback.');x=z(1:12);meas=max(0,z(13:16));
m=b.DialogPrm(1).Data;r0=b.DialogPrm(2).Data(:);kf=b.DialogPrm(3).Data;mode=b.DialogPrm(5).Data;p=b.DialogPrm(6).Data;ratio=b.DialogPrm(7).Data(:);
cfg=b.DialogPrm(8).Data;c=q235.config();dt=c.dt;v=single(b.Dwork(1).Data);I=double(v(41:46));
[useIMM,useSupervisor]=q235v14.flags(mode);im=b.Dwork(6).Data;imm=struct('x',reshape(im(1:12),3,4),'P',reshape(im(13:24),3,4),'mu',reshape(im(25:36),3,4));
extra=b.Dwork(7).Data;alphaRL=extra(1);govScale=1;
% Vendor order: roll/pitch sign matching to the original observation order.
% Yaw conventions and policy feature scaling are not independently validated.
perm=[1 3 4 2]; B=cfg.B;
% Unfaulted speed proxy driven only by OUR prior requested RPM, not injected command.
% First-order motor proxy is an approximation; increase measurement variance during transients.
prev=b.Dwork(3).Data;rpm=b.Dwork(2).Data;proxy=prev+(1-exp(-dt/cfg.motorTau))*(rpm-prev);
f=kf*(ratio.*proxy).^2;f=max(0,f);raw=zeros(4,1);raw(perm)=double(v(21:24));
Pold=reshape(double(v(25:40)),4,4);Pdiag=zeros(4,1);Pdiag(perm)=diag(Pold);
if t<h-1e-9
    raw=ones(4,1);Pdiag(:)=.01;imm=q235v14.immInit();
elseif useIMM
    R=(.055+.15*abs(kf*(ratio.*rpm).^2-f)).^2;
    [imm,raw,Pdiag]=q235v14.immUpdate(imm,f,meas,R,cfg);
else
    for j=1:4
        if f(j)>=.5
            % Scalar thrust measurement y=f*eta+noise; diagonal KF.
            q=cfg.estimatorQ;R=(.055+.15*abs(kf*(ratio(j)*rpm(j))^2-f(j)))^2;
            pp=Pdiag(j)+q;K=pp*f(j)/(f(j)^2*pp+R);
            raw(j)=max(0,min(1,raw(j)+K*(meas(j)-f(j)*raw(j))));Pdiag(j)=(1-K*f(j))^2*pp+K^2*R;
        end
    end
end
eta=raw;eta(eta>.965)=1; % calibrated healthy deadband, not ground-truth fault flag
v(21:24)=single(raw(perm));v(25:40)=reshape(single(diag(Pdiag(perm))),16,1);v(17:20)=single(eta(perm));v(13:16)=single(f(perm));
[r,rv]=q235_v13_reference(t,r0,cfg);v(1:12)=single(x);v(41:46)=single(I);
if mode==0,usedEta=ones(4,1);else,usedEta=eta;end
% Predict static yaw and reduced-attitude feasibility using estimated efficiency only.
% No access to true fault injection parameters.
latched=logical(v(61));em=b.Dwork(5).Data;
if mode>0 && 4*cfg.fmax*min(usedEta)<1.08*m*c.g,em(6)=em(6)+dt;else,em(6)=0;end
if mode>0,latched=latched||em(6)>=.15;end
v(61)=single(latched);
levelMax=2*cfg.fmax*(min(usedEta([1 4]))+min(usedEta([2 3])));
if latched&&levelMax<1.01*m*c.g,em(7)=em(7)+dt;else,em(7)=0;end
if mode>0 && (em(1)>0 || (latched && em(7)>=.2))
 if em(1)==0,em(1:5)=[1;x(1:3);t];end
 r=[em(2:3);max(.18,em(4)-.22*max(0,t-em(5)))];rv=[0;0;-.22*double(r(3)>.18)];
end
% Transferred actors use the same observation and action scaling as the GPU surrogate.
k=max(0,round((t-h)/dt));
if mod(k,4)==0
 if ismember(mode,[2 3 4 6 7 8 9])
  angles=x(7:9);angles(3)=atan2(sin(angles(3)),cos(angles(3)));
  z=max(-5,min(5,[(r-x(1:3))/2;(rv-x(4:6))/2;angles;x(10:12)/5;I(1:3)/2;I(4:6)/.5;double(v(17:20))-1;double(v(13:16))/cfg.fmax;double(v(47:52))-1;min(1,k/480)]));
  [g,w]=q235_v14_action(z,cfg,mode);alphaRL=1;
  if useSupervisor
    [rg,rvg,govScale]=q235v14.govern(r,rv,x,eta,Pdiag,m,cfg,em(1)>0);
    [g,alphaRL]=q235v14.supervise(g,x,rg,rvg,I(1:3),I(4:6),eta,Pdiag,meas,kf*rpm.^2,m,latched,cfg);
  end
  v(47:52)=single(g);v(67:84)=single(reshape(w.',[],1));
 elseif mode==5
  pstate=v;pstate(9)=single(atan2(sin(x(9)),cos(x(9))));
  pstate(13:16)=pstate(13:16)*single(7/cfg.fmax);
  pstate=q235.final_schedule(pstate,min(k,480),r,rv,p,3);
  v(47:52)=single(exp(.5*log(max(.1,double(pstate(47:52))))));v(67:85)=pstate(67:85);
 else
  v(47:52)=1;v(67:84)=repmat(single([0;0;1]),6,1);
 end
end
g=double(v(47:52));if mode<=1,g=ones(6,1);end
if useSupervisor,[r,rv,govScale]=q235v14.govern(r,rv,x,eta,Pdiag,m,cfg,em(1)>0);end
% Preserve comparable controller structure; common PID base for all arms.
P=cfg.positionKp(:);Ii=cfg.positionKi(:);D=cfg.positionKd(:);
AP=cfg.attitudeKp(:);AI=cfg.attitudeKi(:);AD=cfg.attitudeKd(:);
e=r-x(1:3);ev=rv-x(4:6);ip=max(-c.ipMax,min(c.ipMax,I(1:3)+dt*e));
a=max(-3,min(3,g(1)*P.*e+g(2)*Ii.*ip+g(3)*D.*ev));
y=x(9);ax=cos(y)*a(1)+sin(y)*a(2);ay=-sin(y)*a(1)+cos(y)*a(2);
phd=max(-cfg.tiltLimit,min(cfg.tiltLimit,atan2(-ay,c.g+a(3))));thd=max(-cfg.tiltLimit,min(cfg.tiltLimit,atan2(ax,c.g+a(3))));
ae=[phd;thd;0]-x(7:9);ae=atan2(sin(ae),cos(ae));if latched,ae(3)=0;end
ia=max(-c.iaMax,min(c.iaMax,I(4:6)+dt*ae));if latched,ia(3)=0;end
tau=g(4)*AP.*ae+g(5)*AI.*ia-g(6)*AD.*x(10:12);if latched,tau(3)=max(-.08,min(.08,-.025*x(12)));end
F=m*(c.g+a(3))/max(.65,cos(x(7))*cos(x(8)));
if all(usedEta==1)&&~latched
 Fclip=max(0,min(4*cfg.fmax,F));base=Fclip/4;d=B\[0;tau];alpha=1;
 for j=1:4,if d(j)>0,alpha=min(alpha,(cfg.fmax-base)/d(j));elseif d(j)<0,alpha=min(alpha,base/(-d(j)));end,end
 alpha=max(0,min(1,alpha));cmd=max(0,min(cfg.fmax,base+alpha*d));
else
 [cmd,~]=q235_v13_allocate([F;tau],usedEta,B,m,cfg.fmax,latched);
end
% Conditional integration based on allocated wrench error rather than freezing all axes.
res=[F;tau]-B*(cmd.*usedEta);
if abs(res(1))>.05 && res(1)*e(3)>0,ip(3)=I(3);end
if norm(res(2:3))>.015 || abs(res(1))>.15,ip(1:2)=I(1:2);end
for j=1:3,if abs(res(j+1))>.005 && res(j+1)*ae(j)>0,ia(j)=I(j+3);end,end
if latched,ia(3)=0;end
v(41:46)=single([ip;ia]);b.Dwork(1).Data=double(v);b.Dwork(2).Data=sqrt(cmd/kf);b.Dwork(3).Data=proxy;
b.Dwork(4).Data=[eta;g;double(v(67:84));f;double(latched);imm.mu(:);sqrt(max(0,Pdiag));alphaRL;govScale];b.Dwork(5).Data=em;
b.Dwork(6).Data=[imm.x(:);imm.P(:);imm.mu(:)];b.Dwork(7).Data=[alphaRL;govScale];
end
