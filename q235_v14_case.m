function summary = q235_v14_case(vendorRoot, loss, rotor, mode, outputFolder, cfg)
% v1.2: calibrated bounded allocation and frozen-policy adaptation.
% Run from the Project235 folder in a fresh MATLAB session.
% Vendor PID used only for warm-up; Q235 fixed gains after 8 s.
if nargin<1 || isempty(vendorRoot)
    vendorRoot=uigetdir(pwd,'Select extracted Quadcopter-Drone-Model-Simscape-25.2.1.7 folder');
    assert(~isequal(vendorRoot,0),'No vendor folder selected.');
end
if nargin<2 || isempty(loss), loss=0.10; end
if nargin<3 || isempty(rotor), rotor=1; end
if nargin<4 || isempty(mode), mode=4; end
validateattributes(mode,{'numeric'},{'scalar','integer','>=',0,'<=',9});
labels={'uncompensated fixed','v13 compensated PID','MATLAB TD3 A','MATLAB TD3 B','MATLAB TD3 fusion','v13 frozen legacy MoE comparator','V15 A+IMM','V15 A+supervisor','V15 A+IMM+supervisor','V15 trained full'};
variant=labels{mode+1};
validateattributes(loss,{'numeric'},{'scalar','real','finite','>=',0,'<=',1});
validateattributes(rotor,{'numeric'},{'scalar','integer','>=',1,'<=',4});
assert(nargin==6 && isstruct(cfg),'Use main(''replay'',...) or q235_upgrade_validate to construct the configuration.');
stopSeconds=26; faultTime=cfg.faultTime;
% Nominal thrust-equivalent command loss; NOT a measured aerodynamic loss.
atten=sqrt(1-loss);
vendorRoot=char(vendorRoot);
root=cfg.v13Root;
mdl='quadcopter_package_delivery';
assert(isfile(fullfile(vendorRoot,'Quadcopter_Drone.prj')) && ...
    isfile(fullfile(vendorRoot,'Models',[mdl '.slx'])),'Select the extracted vendor project root, not the ZIP.');
assert(~bdIsLoaded(mdl) && ~bdIsLoaded('quadcopter_library'), ...
    'Close the official model and library first (or restart MATLAB).');
oldPath=path; oldDir=pwd;
cleanup=onCleanup(@()restoreEnvironment(mdl,oldPath,oldDir)); %#ok<NASGU>
addpath(root);
cd(vendorRoot);
for folder={'Models','Libraries','Scripts_Data','CAD','CAD/Geometry'}
    addpath(fullfile(vendorRoot,folder{1}));
end
fprintf('=== Project 235 upgrade: %s ===\n',variant);
products={'Simscape','Simscape Multibody','Simscape Electrical','Simscape Driveline','Simscape Battery'};
installed=ver; names={installed.Name};
for k=1:numel(products)
    fprintf('%s installed: %d\n',products{k},any(strcmp(names,products{k})));
end
% Do not open the project: its startup invokes check_pyenv. No weather workflow.
load_system(fullfile(vendorRoot,'Models',[mdl '.slx']));
load_system('quadcopter_library');
% Model uses the batteryecm_lib library (inspect actual availability).
try
    load_system('batteryecm_lib');
    fprintf('batteryecm_lib available: 1\n');
catch ME
    fprintf('batteryecm_lib unavailable: %s\n',ME.identifier);
    error('q235:BatteryLibraryMissing','Battery library could not load. Check Simscape Battery installation/license.');
end
% Assert actual model topology rather than silently using a different release.
ctrl=get_param([mdl '/Maneuver Controller'],'PortHandles');
plant=get_param([mdl '/Quadcopter'],'PortHandles');
assert(numel(ctrl.Outport)==2 && numel(plant.Inport)==2 && numel(plant.Outport)==1,'Unexpected vendor interface.');
ln=get_param(plant.Inport(2),'Line');
assert(ln~=-1 && get_param(ln,'SrcPortHandle')==ctrl.Outport(1),'Unexpected command connection.');
% Calibrate from the already verified baseline CSV, not guessed units.
folder=fullfile(root,'runs','diagnostics','v11_vendor');
if nargin<5 || isempty(outputFolder),outputFolder=fullfile(folder,'ftc_batch_single');end
if ~isfolder(outputFolder),mkdir(outputFolder);end
T0=readtable(fullfile(folder,'vendor_interface.csv'));
policy=q235.final_load(fullfile(root,'runs','diagnostics','final235'));
% Install the frozen vector BEFORE add_block evaluates its Parameters.
% Model-local workspace is discarded when the unsaved model is closed.
assert(isnumeric(policy)&&iscolumn(policy)&&all(isfinite(policy)), 'Invalid frozen policy vector.');
mdlWks=get_param(mdl,'ModelWorkspace');
assignin(mdlWks,'q235_v11_packed_policy',policy);
assignin(mdlWks,'q235_v12_cfg',cfg);
assert(isequal(evalin(mdlWks,'q235_v11_packed_policy'),policy),'Policy workspace binding failed.');

assert(all(isfinite(T0{:,:}),'all'),'Nonfinite calibration CSV.');
mask=T0.time_s>=4 & T0.time_s<=12;
assert(nnz(mask)>20,'Insufficient calibration data.');
F=zeros(height(T0),4); W=F;
for j=1:4
 F(:,j)=T0.(sprintf('prop%d_thrust',j)); W(:,j)=T0.(sprintf('prop%d_w',j));
end
K=F(mask,:)./(W(mask,:).^2); kf=median(K(:));
assert(isfinite(kf)&&kf>0&&max(abs(K(:)/kf-1))<.02,'Unexpected thrust calibration.');
mass=cfg.mass;
ratio=zeros(4,1);for j=1:4,cc=T0.(sprintf('cmd%d_in',j));ratio(j)=median(abs(W(mask,j))./max(1,abs(cc(mask))));end
assert(all(isfinite(ratio))&&all(ratio>.9 & ratio<1.1),'Unexpected healthy speed ratios.');
assert(mass>1 && mass<3,'Unexpected mass estimate.');
handover=8; assert(stopSeconds>=26,'Need at least 26 seconds for the trajectory trial.');
[~,i]=min(abs(T0.time_s-handover)); target=[T0.px(i);T0.py(i);.9];
fprintf('Calibration: effective mass %.6f kg, thrust/rpm^2 %.9g, handover %.2f s.\n',mass,kf,handover);
% Original vendor control remains connected before handover.
sel=[mdl '/Q235 Vendor Selector']; bus=[mdl '/Q235 Command Bus'];
state=[mdl '/Q235 State Selector']; mux=[mdl '/Q235 State Vector'];
sf=[mdl '/Q235 Fixed PID']; dem=[mdl '/Q235 RPM Split']; clk=[mdl '/Q235 Handover Clock'];
add_block('simulink/Signal Routing/Bus Selector',sel,'OutputSignals','w1,w2,w3,w4');
add_block('simulink/Signal Routing/Bus Creator',bus,'Inputs','4');
names={'px','py','pz','vx','vy','vz','roll','pitch','yaw','nRoll','nPitch','nYaw'};
stateNames=[strcat('Chassis.',names),{'Prop1.thrust','Prop2.thrust','Prop3.thrust','Prop4.thrust'}];
add_block('simulink/Signal Routing/Bus Selector',state,'OutputSignals',strjoin(stateNames,','));
add_block('simulink/Signal Routing/Mux',mux,'Inputs','16');
add_block('simulink/User-Defined Functions/Level-2 MATLAB S-Function',sf, ...
 'FunctionName','q235_v14_sfun','Parameters',sprintf('%.17g,%s,%.17g,%.17g,%d,q235_v11_packed_policy,%s,q235_v12_cfg',mass,mat2str(target,17),kf,handover,mode,mat2str(ratio,17)));
add_block('simulink/Signal Routing/Demux',dem,'Outputs','4');
add_block('simulink/Sources/Clock',clk);
ps=get_param(sel,'PortHandles'); pb=get_param(bus,'PortHandles');
px=get_param(state,'PortHandles'); pm=get_param(mux,'PortHandles');
pc=get_param(sf,'PortHandles'); pd=get_param(dem,'PortHandles'); pt=get_param(clk,'PortHandles');
delete_line(ln);
add_line(mdl,ctrl.Outport(1),ps.Inport(1),'autorouting','on');
add_line(mdl,plant.Outport(1),px.Inport(1),'autorouting','on');
for j=1:16, add_line(mdl,px.Outport(j),pm.Inport(j),'autorouting','on'); end
add_line(mdl,pm.Outport(1),pc.Inport(1),'autorouting','on');
add_line(mdl,pc.Outport(1),pd.Inport(1),'autorouting','on');
term=[mdl '/Q235 Diagnostics Sink'];add_block('simulink/Sinks/Terminator',term);ph=get_param(term,'PortHandles');add_line(mdl,pc.Outport(2),ph.Inport(1),'autorouting','on');
set_param(pc.Outport(2),'DataLogging','on','DataLoggingNameMode','Custom','DataLoggingName','q235_ftc_diag');
for j=1:4
 sw=[mdl '/Q235 Handover ' num2str(j)];
 add_block('simulink/Signal Routing/Switch',sw,'Criteria','u2 >= Threshold','Threshold',num2str(handover));
 h=get_param(sw,'PortHandles');
 add_line(mdl,pd.Outport(j),h.Inport(1),'autorouting','on');
 add_line(mdl,pt.Outport(1),h.Inport(2),'autorouting','on');
 add_line(mdl,ps.Outport(j),h.Inport(3),'autorouting','on');
 % Record requested speed before fault injection. No fault signal goes to controller.
 set_param(h.Outport(1),'DataLogging','on','DataLoggingNameMode','Custom','DataLoggingName',sprintf('q235_requested_%d',j));
 if j==rotor
   step=[mdl '/Q235 Fault Efficiency']; prod=[mdl '/Q235 Fault Actuator'];
   add_block('simulink/Sources/Step',step,'Time',num2str(faultTime,17),'Before','1','After',num2str(atten,17),'SampleTime','0');
   add_block('simulink/Math Operations/Product',prod,'Inputs','2');
   hp=get_param(prod,'PortHandles'); hs=get_param(step,'PortHandles');
   add_line(mdl,h.Outport(1),hp.Inport(1),'autorouting','on');
   add_line(mdl,hs.Outport(1),hp.Inport(2),'autorouting','on');
   l=add_line(mdl,hp.Outport(1),pb.Inport(j),'autorouting','on');
 else
   l=add_line(mdl,h.Outport(1),pb.Inport(j),'autorouting','on');
 end
 set_param(l,'Name',sprintf('w%d',j));
end
add_line(mdl,pb.Outport(1),plant.Inport(2),'autorouting','on');
set_param(pb.Outport(1),'DataLogging','on','DataLoggingNameMode','Custom','DataLoggingName','q235_fixed_cmd');
vars=vendorParameters();
vars.pkgDensity=vars.pkgDensity*cfg.payloadKg; % nominal original package = 1 kg
assert(vars.qc_motor.max_power==cfg.motorPower && vars.qc_motor.time_const==cfg.motorTau,'Vendor motor parameters differ from calibration.');
assert(vars.timespot_spl(end)+2>=stopSeconds,'Vendor reference duration too short for trajectory test.');
in=Simulink.SimulationInput(mdl);
fields=fieldnames(vars);
for k=1:numel(fields), in=in.setVariable(fields{k},vars.(fields{k})); end
in=in.setModelParameter('StopTime',num2str(stopSeconds,17),'ReturnWorkspaceOutputs','on','SignalLogging','on','SimulationMode','normal');
logName=get_param(mdl,'SignalLoggingName');
fprintf('Simulating %.3f s; rotor %d command attenuation %.6f at %.2f s (nominal thrust-equivalent loss %.1f%%).\n',stopSeconds,rotor,atten,faultTime,100*loss);
out=sim(in);
logs=out.get(logName);
q=logs.get('Quadcopter').Values;
ch=q.Chassis;
series={'px','py','pz','vx','vy','vz','roll','pitch','yaw','nRoll','nPitch','nYaw'};
t=double(ch.px.Time(:));
assert(numel(t)>1 && t(end)>=stopSeconds-1e-4,'Simulation stopped before requested time.');
T=table(t,'VariableNames',{'time_s'});
for k=1:numel(series)
    name=series{k}; ts=ch.(name);
    T.(name)=sampleScalar(ts,t);
end
for k=1:4
    p=q.(sprintf('Prop%d',k));
    for name={'thrust','w','drag'}
        T.(sprintf('prop%d_%s',k,name{1}))=sampleScalar(p.(name{1}),t);
    end
end
commands=logs.get('q235_fixed_cmd').Values;
for j=1:4
 T.(sprintf('cmd%d',j))=sampleScalar(commands.(sprintf('w%d',j)),t);
 req=logs.get(sprintf('q235_requested_%d',j)).Values;
 T.(sprintf('requested%d',j))=sampleScalar(req,t);
end
diagLog=logs.get('q235_ftc_diag').Values;
D=sampleDiag(diagLog,t);
for j=1:4,T.(sprintf('eta%d',j))=D(:,j);T.(sprintf('proxy_thrust%d',j))=D(:,28+j);end
for j=1:6,T.(sprintf('gain%d',j))=D(:,4+j);end
for j=1:18,T.(sprintf('weight%d',j))=D(:,10+j);end
T.yaw_relaxed=D(:,33);
for j=1:12,T.(sprintf('imm_probability%d',j))=D(:,33+j);end
for j=1:4,T.(sprintf('eta_sigma%d',j))=D(:,45+j);end
T.rl_alpha=D(:,50);T.reference_scale=D(:,51);
% Avoid the transition interval when testing independently logged speed commands.
pre=t>=handover+.1 & t<=faultTime-.1;
postFault=t>=faultTime+.1;
assert(any(pre)&&any(postFault),'Missing pre/post fault data.');
req=T{:,{'requested1','requested2','requested3','requested4'}};
cmd=T{:,{'cmd1','cmd2','cmd3','cmd4'}};
expect=req; expect(postFault,rotor)=atten*req(postFault,rotor);
maxPreDelta=max(abs(cmd(pre,:)-req(pre,:)),[],'all');
maxPostDelta=max(abs(cmd(postFault,:)-expect(postFault,:)),[],'all');
% Independent logs can be sampled differently; 1 rpm is the declared tolerance.
injectionPass=maxPreDelta<=1 && maxPostDelta<=1;
T.fault_nominal_loss=loss*double(t>=faultTime);
finiteOutputs=all(isfinite(T{:,:}),'all');
post=t>=handover; tail=t>=stopSeconds-2;
assert(any(post)&&any(tail),'No post-handover data.');
ref=zeros(numel(t),3);
for j=1:numel(t), ref(j,:)=q235_v13_reference(t(j),target,cfg).'; end
T.ref_x=ref(:,1); T.ref_y=ref(:,2); T.ref_z=ref(:,3);
err=vecnorm(T{:,{'px','py','pz'}}-ref,2,2);
tracking=t>=cfg.maneuverStart & t<=cfg.maneuverStart+cfg.maneuverDuration;
assert(nnz(tracking)>2,'Missing trajectory segment.');
trackingRMSE=sqrt(trapz(t(tracking),err(tracking).^2)/max(eps,t(find(tracking,1,'last'))-t(find(tracking,1))));
tailRMSE=sqrt(trapz(t(tail),err(tail).^2)/max(eps,t(end)-t(find(tail,1))));
maxTilt=max(max(abs(T{post,{'roll','pitch'}}))); minZ=min(T.pz(post));
finalSpeed=norm(T{end,{'vx','vy','vz'}});
pass=finiteOutputs && t(end)>=stopSeconds-1e-4 && tailRMSE<=.2 && trackingRMSE<=.25 && maxTilt<=.35 && minZ>=.2 && finalSpeed<=.2;
summary=struct('simulationCompleted',true,'controllerVariant',variant,'mode',mode,'trackingCriteriaPass',pass,'handoverSeconds',handover, ...
 'actualSeconds',t(end),'massEstimate',mass,'thrustPerRpmSquared',kf,'initialTarget',target.','finalTarget',q235_v13_reference(stopSeconds,target,cfg).', ...
 'finalPosition',T{end,{'px','py','pz'}},'tailPositionRMSE',tailRMSE,'trackingRMSE',trackingRMSE,'maxAbsTiltPost',maxTilt, ...
 'minZPost',minZ,'finalSpeed',finalSpeed,'finiteOutputs',finiteOutputs,'samples',numel(t));
% Time-weighted statistics: variable-step solver samples are not uniform.
tp=t(post); cp=T{post,{'requested1','requested2','requested3','requested4'}};
fp=sum(T{post,{'prop1_thrust','prop2_thrust','prop3_thrust','prop4_thrust'}},2);
summary.capTimeFraction=trapz(tp,double(any(cp>=sqrt(cfg.fmax/kf)-.1,2)))/max(eps,tp(end)-tp(1));
summary.meanActualThrust=trapz(tp,fp)/max(eps,tp(end)-tp(1));
summary.rotor=rotor; summary.faultTime=faultTime;
summary.nominalThrustEquivalentLoss=loss; summary.speedCommandMultiplier=atten;
summary.maxPreCommandDelta=maxPreDelta; summary.maxPostCommandDelta=maxPostDelta;
summary.injectionPass=injectionPass && finiteOutputs;
mask=t>=faultTime+.5 & req(:,rotor)>1000;
summary.medianMeasuredToRequestedThrustRatio=NaN;
if any(mask)
 actual=T.(sprintf('prop%d_thrust',rotor));
 summary.medianMeasuredToRequestedThrustRatio=median(actual(mask)./(kf*req(mask,rotor).^2));
end
fmask=t>=faultTime;
summary.postFaultRMSE=sqrt(trapz(t(fmask),err(fmask).^2)/max(eps,t(end)-t(find(fmask,1))));
summary.minZAfterFault=min(T.pz(fmask));
summary.estimatedEtaTail=median(D(tail,1:4),1);
expectedEta=ones(1,4);expectedEta(rotor)=1-loss;
summary.etaTailMAE=mean(abs(summary.estimatedEtaTail-expectedEta));
summary.gainMin=min(D(post,5:10),[],1);summary.gainMax=max(D(post,5:10),[],1);
summary.gainChanged=any(abs(D(fmask,5:10)-1)>1e-5,'all');
summary.meanRLAlpha=mean(D(fmask,50));summary.meanReferenceScale=mean(D(fmask,51));
summary.nominalVerticalReserve_N=cfg.fmax*(4-loss)-mass*9.81;
summary.nominalHoverFeasibleByCollective=summary.nominalVerticalReserve_N>=0;
summary.strictPass=summary.injectionPass&&pass;
summary.requestedThrustCap_N=cfg.fmax;
actualPower=zeros(height(T),4);
for j=1:4,actualPower(:,j)=abs(T.(sprintf('prop%d_drag',j))).*abs(T.(sprintf('prop%d_w',j)))*pi/30;end
summary.maxMeasuredPropellerPower_W=max(actualPower(post,:),[],'all');
summary.measuredPropellerPowerWithinRated=summary.maxMeasuredPropellerPower_W<=cfg.motorPower*1.01;
summary.maxRequestedRPM=max(req(post,:),[],'all');
summary.payloadKg=cfg.payloadKg; summary.policyScale=cfg.policyScale; summary.gainSet=cfg.gainSet;
summary.referenceDelta=cfg.delta(:).';
summary.warmupMassEstimate=median(sum(T{t>=5&t<=7.8,{'prop1_thrust','prop2_thrust','prop3_thrust','prop4_thrust'}},2))/9.81;
% Level roll/pitch equilibrium with free yaw requires opposite-pair equality.
summary.levelHoverReserve_N=2*cfg.fmax*(2-loss)-mass*9.81;
summary.yawHoldReserve_N=4*cfg.fmax*(1-loss)-mass*9.81;
summary.yawRelaxed=any(T.yaw_relaxed(fmask)>0.5);
summary.maxAbsYawPost=max(abs(T.yaw(fmask)));
% Emergency landing is separately recorded; never counted as tracking success.
land=find(fmask & T.pz<=.22,1,'first');
summary.controlledLandingCriteriaPass=false;
if ~isempty(land) && summary.levelHoverReserve_N<0 && mode>0
 summary.controlledLandingCriteriaPass=finiteOutputs && injectionPass && ...
 max(abs(T{land,{'roll','pitch'}}))<=.25 && abs(T.vz(land))<=.5 && ...
 norm(T{land,{'vx','vy'}})<=.5 && max(abs(T{fmask & t<=t(land),{'roll','pitch'}}),[],'all')<=.5 && finalSpeed<=.2;
end
% Metrics-only correction: retain the legacy flag for transparency.
% The historical audit requires both the old gate and the stricter descent proxy.
summary.legacyControlledLandingCriteriaPass=summary.controlledLandingCriteriaPass;
audit=q235v16.auditTrace(T,loss,rotor);
summary.strictDescentProxyPass=audit.pass;
summary.descentProxyReason=char(audit.reason);
summary.controlledLandingCriteriaPass=summary.legacyControlledLandingCriteriaPass && audit.pass;
summary.estimatorTailTolerancePass=summary.etaTailMAE<=.05 && max(abs(summary.estimatedEtaTail-expectedEta))<=.1;
stem=sprintf('vendor_ftc_m%d_r%d_loss%06.2f',mode,rotor,100*loss); stem=strrep(stem,'.','p');
writetable(T,fullfile(outputFolder,[stem '.csv']));
fid=fopen(fullfile(outputFolder,[stem '_summary.json']),'w');assert(fid>=0,'Cannot write summary.');
fileCleanup=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,'%s\n',jsonencode(summary,'PrettyPrint',true));
disp(summary);
fprintf('FTC CASE COMPLETE. Injection: %d; tracking: %d; estimate: %d.\n',summary.injectionPass,pass,summary.estimatorTailTolerancePass);
end

function vars=vendorParameters()
% Run original parameter and trajectory code in a separate workspace.
quadcopter_package_parameters;
[waypoints,timespot_spl,spline_data,spline_yaw,wayp_path_vis]=quadcopter_package_select_trajectory(1,true); %#ok<ASGLU>
names=who; vars=struct;
for k=1:numel(names),vars.(names{k})=eval(names{k});end
end

function v=sampleScalar(ts,t)
a=double(ts.Time(:)); b=double(squeeze(ts.Data)); b=b(:);
assert(numel(a)==numel(b) && ~isempty(a),'Unexpected nonscalar log signal.');
[a,idx]=unique(a,'last'); b=b(idx);
if numel(a)==1,v=repmat(b,numel(t),1);else,v=interp1(a,b,t,'linear','extrap');end
end

function D=sampleDiag(ts,t)
a=double(ts.Time(:));b=double(squeeze(ts.Data));
if size(b,1)~=numel(a)&&size(b,2)==numel(a),b=b.';end
assert(size(b,1)==numel(a)&&size(b,2)==51,'Unexpected diagnostic log dimensions.');
[a,ix]=unique(a,'last');b=b(ix,:);
if numel(a)==1,D=repmat(b,numel(t),1);else,D=interp1(a,b,t,'previous','extrap');end
end

function restoreEnvironment(mdl,oldPath,oldDir)
if bdIsLoaded(mdl),close_system(mdl,0);end
if bdIsLoaded('quadcopter_library'),close_system('quadcopter_library',0);end
cd(oldDir);path(oldPath);
end
