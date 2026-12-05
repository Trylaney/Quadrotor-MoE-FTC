function productZip=q235_v13_final(vendorRoot,pythonExe)
% Final bounded run: preflight -> GPU training -> frozen Simscape development
% selection -> independent paired holdout -> product archive. No automatic upload.
root=fileparts(mfilename('fullpath'));addpath(root);cd(root);
out=fullfile(root,'runs','diagnostics','v13_final');if ~isfolder(out),mkdir(out);end
productZip=fullfile(root,'dist','Project235_v1.3_Product.zip');
if isfile(fullfile(out,'RUN_COMPLETE.txt')) && isfile(productZip)
 fprintf('Already finished. Product: %s\n',productZip);return
end
if nargin<1||isempty(vendorRoot)
 vendorRoot=uigetdir(pwd,'Select official extracted Quadcopter-Drone-Model-Simscape project');
 assert(~isequal(vendorRoot,0),'No vendor project selected.');
end
vendorRoot=char(vendorRoot);
assert(isfile(fullfile(vendorRoot,'Quadcopter_Drone.prj'))&&isfile(fullfile(vendorRoot,'Models','quadcopter_package_delivery.slx')),'Incorrect official project root.');
if nargin<2||isempty(pythonExe)
 [st,~]=system('py -3.12 -c "import torch; assert torch.cuda.is_available()"');
 if st==0,py='py -3.12';else,py='python';end
else,py=['"' char(pythonExe) '"'];end
[st,msg]=system([py ' -c "import torch,numpy; assert torch.cuda.is_available(); print(torch.__version__,torch.cuda.get_device_name(0))"']);
assert(st==0,'Python/CUDA preflight failed. Select the existing Python environment with torch and CUDA.');disp(msg);
q235_v11_ftc_preflight(root);
c=jsondecode(fileread(fullfile(root,'td3','v13_calibration.json')));
c.maneuverStart=16;c.maneuverDuration=6;
c.delta=[.5;.3;.15];c.faultTime=19;c.policyScale=1;c.gainSet=2;c.tiltLimit=.15;
% Validate official interface before committing the GPU budget.
fprintf('\nPHASE 1/5 | Simscape structural preflight\n');
p=runCase(vendorRoot,out,'preflight',1,0,1,1,c);
assert(p.completed&&p.valid,'Simscape preflight could not produce valid data. See preflight case status; training not started.');
cl=loadCase(c,0);cl.delta=[-.3;.25;.12];
p=runCase(vendorRoot,out,'preflight',2,0,1,1,cl);
assert(p.completed&&p.valid,'Light-load structural preflight failed; training not started.');
fprintf('\nPHASE 2/5 | 294,912,000 scheduled GPU policy decisions (not flight simulations)\n');
trainDir=fullfile(out,'training');
cmd=sprintf('%s "%s" --output "%s" --device cuda',py,fullfile(root,'td3','train_v13.py'),trainDir);
status=system(cmd,'-echo');assert(status==0,'Training stopped; rerun q235_v13_final to resume last saved wave.');
tr=jsondecode(fileread(fullfile(trainDir,'TRAIN_COMPLETE.json')));
assert(~tr.spec.smoke&&tr.scheduled==tr.spec.budget&&tr.scheduled==294912000,'Full training did not complete.');
fields=fieldnames(tr.base);for j=1:numel(fields),c.(fields{j})=tr.base.(fields{j});end
c.actorA=q235_v13_pack(fullfile(trainDir,'expert0','actor.json'));
c.actorB=q235_v13_pack(fullfile(trainDir,'expert1','actor.json'));c.mix=tr.mix;
for mode=2:4
 [g,w]=q235_v13_action([zeros(18,1);-.3;zeros(14,1)],c,mode);
 assert(all(isfinite(g))&&all(g>0)&&max(abs(sum(w,2)-1))<1e-10,'Actor inference preflight failed.');
end
probe=jsondecode(fileread(fullfile(trainDir,'matlab_inference_probe.json')));
for ii=1:size(probe.obs,1)
 for mm=2:4
  gg=q235_v13_action(probe.obs(ii,:).',c,mm);
  mat=probe.(sprintf('gain%d',mm));expected=mat(ii,:).';assert(max(abs(gg-expected(:)))<=probe.tolerance,'Python/MATLAB actor inference mismatch.');
 end
end
fprintf('Python/MATLAB transferred actor arithmetic cross-check passed.\n');
fprintf('\nPHASE 3/5 | Simscape development selection (30 cases)\n');
% These development trajectories are NOT the final holdout trajectories.
D=[1 0 1;0 0 1;1 .25 2;0 .50 3;1 .75 4;0 1 2];
dev=struct([]);n=0;
for i=1:size(D,1)
 cc=loadCase(c,D(i,1));cc.delta=[.33*(-1)^i;-.26;.13];cc.faultTime=18.35+.27*i;
 cc.maneuverStart=15.7;cc.maneuverDuration=6.2;
 for mode=1:5
  n=n+1;fprintf('Development %d/30 | mode %d | rotor %d | loss %.0f%%\n',n,mode,D(i,3),100*D(i,2));
  r=runCase(vendorRoot,out,'development',i,D(i,2),D(i,3),mode,cc);
  if isempty(dev),dev=r;else,dev(end+1)=r;end %#ok<AGROW>
  writetable(struct2table(dev),fullfile(out,'development.csv'));
 end
end
scores=zeros(5,5);
for mode=1:5,scores(mode,:)=rankCases(dev([dev.mode]==mode));end
[~,ix]=sortrows(scores(2:4,:));learned=ix(1)+1;
arms=unique([1 4 5 learned],'stable');[~,ix]=sortrows(scores(arms,:));deployed=arms(ix(1));
selection=struct('learned_mode',learned,'deployed_mode',deployed,'holdout_modes',arms,'development_scores',scores,'selection_rule','development only: invalid, healthy failures, fault mission failures, fault tracking failures, capped fault error');
lock=fullfile(out,'selection_lock.json');
if isfile(lock),prev=jsondecode(fileread(lock));assert(prev.learned_mode==learned&&prev.deployed_mode==deployed&&isequal(prev.holdout_modes(:),arms(:)),'Selection changed; do not reuse a holdout.');else,writeJson(lock,selection);end
save(fullfile(out,'deployment_config.mat'),'c','selection');
fprintf('Frozen before holdout: learned mode %d, deployment mode %d.\n',learned,deployed);
fprintf('\nPHASE 4/5 | independent Simscape holdout\n');
% Distinct reference displacement and fault time for each paired scenario.
losses=[0 .1 .25 .5 .75 1];total=42*numel(arms);count=0;scenario=0;hold=struct([]);
for payload=[1 0]
 for loss=losses
  rr=1:4;if loss==0,rr=1;end
  for rotor=rr
   scenario=scenario+1;cc=loadCase(c,payload);
   q=2*pi*mod(scenario*7,23)/23;
   cc.delta=[.48*cos(q);.55*sin(q);.18+.07*cos(2*q)];
   cc.maneuverStart=15.8+.15*mod(scenario,3);cc.maneuverDuration=5.8+.2*mod(scenario,4);
   cc.faultTime=18.6+.38*mod(scenario,5);
   for mode=arms
    count=count+1;fprintf('HOLDOUT %d/%d (%.1f%%) | payload %.2f kg | mode %d | rotor %d | loss %.0f%%\n',count,total,100*count/total,cc.payloadKg,mode,rotor,100*loss);
    r=runCase(vendorRoot,out,'holdout',scenario,loss,rotor,mode,cc);
    if isempty(hold),hold=r;else,hold(end+1)=r;end %#ok<AGROW>
    writetable(struct2table(hold),fullfile(out,'holdout.csv'));
    writeJson(fullfile(out,'progress.json'),struct('stage','holdout','done',count,'total',total));
   end
  end
 end
end
assert(numel(hold)==total);
fprintf('\nPHASE 5/5 | reports, viewer, product archive\n');
% Final results are never used for retraining, tuning or deployment selection.
status=system(sprintf('%s "%s" --results "%s"',py,fullfile(root,'td3','export_v13.py'),out),'-echo');
assert(status==0&&isfile(productZip),'Product export failed; all training/validation data saved. Rerun same command to resume export.');
writeJson(fullfile(out,'progress.json'),struct('stage','complete','done',total,'total',total));
fid=fopen(fullfile(out,'RUN_COMPLETE.txt'),'w');assert(fid>=0);fprintf(fid,'Fixed budget finished. See product report for actual validation and limitations. No automatic retraining.\n');fclose(fid);
fprintf('\nFINAL PRODUCT: %s\n',productZip);
try,q235_v13_product;catch ME,fprintf(2,'Optional viewer did not open: %s\n',ME.identifier);end
end
function c=loadCase(c,loaded)
if loaded,c.payloadKg=1;else,c.payloadKg=.05;c.mass=c.lightMass;end
end
function R=runCase(vendor,out,stage,scenario,loss,rotor,mode,cfg)
rel=fullfile(stage,sprintf('case%03d',scenario),sprintf('mode%d',mode));
folder=fullfile(out,rel);if ~isfolder(folder),mkdir(folder);end
manifest=fullfile(folder,'configuration.mat');rowfile=fullfile(folder,'row.mat');
if isfile(manifest),prev=load(manifest,'cfg');assert(isequaln(prev.cfg,cfg),'Configuration mismatch; preserve previous run.');else,save(manifest,'cfg');end
if isfile(rowfile)
 a=load(rowfile,'R');R=a.R;
 if ~strcmp(stage,'preflight')||R.valid,fprintf('Resume: %s\n',rel);return;end
 delete(rowfile); % preflight can be retried after environment correction
end
stem=strrep(sprintf('vendor_ftc_m%d_r%d_loss%06.2f',mode,rotor,100*loss),'.','p');
js=fullfile(folder,[stem '_summary.json']);csv=fullfile(folder,[stem '.csv']);
R=struct('stage',string(stage),'scenario',scenario,'mode',mode,'payload_kg',cfg.payloadKg,'loss',loss,'rotor',rotor,'completed',false,'valid',false,'strict_pass',false,'landing_pass',false,'power_pass',false,'qualified_tracking',false,'qualified_landing',false,'post_fault_rmse',NaN,'tracking_rmse',NaN,'tail_rmse',NaN,'max_tilt',NaN,'min_z',NaN,'final_speed',NaN,'seconds',NaN,'status',"not_run",'trace',string(strrep(fullfile(rel,[stem '.csv']),'\','/')));
try
 s=[];
 if isfile(js)&&isfile(csv)
  try,a=jsondecode(fileread(js));if a.simulationCompleted&&a.actualSeconds>=26-1e-4&&a.mode==mode&&a.rotor==rotor&&abs(a.nominalThrustEquivalentLoss-loss)<1e-9,s=a;end;catch,end
 end
 if isempty(s),s=q235_v13_case(vendor,loss,rotor,mode,folder,cfg);end
 R.completed=s.simulationCompleted&&s.actualSeconds>=26-1e-4;
 R.valid=R.completed&&s.finiteOutputs&&s.injectionPass;
 R.strict_pass=R.valid&&s.strictPass;R.landing_pass=R.valid&&s.controlledLandingCriteriaPass;
 R.power_pass=R.valid&&s.measuredPropellerPowerWithinRated;
 R.qualified_tracking=R.strict_pass&&R.power_pass;R.qualified_landing=R.landing_pass&&R.power_pass;
 R.post_fault_rmse=s.postFaultRMSE;R.tracking_rmse=s.trackingRMSE;R.tail_rmse=s.tailPositionRMSE;R.max_tilt=s.maxAbsTiltPost;
 R.min_z=s.minZPost;R.final_speed=s.finalSpeed;R.seconds=s.actualSeconds;
 if R.valid,R.status="valid";else,R.status="invalid_log";end
catch ME
 R.status="execution_error_"+string(ME.identifier);
 fprintf(2,'Case error (not counted as valid flight): %s\n',ME.identifier);
end
save(rowfile,'R');
end
function r=rankCases(S)
healthy=[S.loss]==0;fault=~healthy;track=[S.qualified_tracking];land=[S.qualified_landing];valid=[S.valid];
v=[S.post_fault_rmse];v(~valid|~isfinite(v))=30;v=min(30,v);v(~track&~land)=v(~track&~land)+10;
r=[nnz(~valid),nnz(healthy&~track),nnz(fault&~(track|land)),nnz(fault&~track),mean(v(fault))];
end
function writeJson(file,s)
fid=fopen([file '.tmp'],'w');assert(fid>=0);fprintf(fid,'%s\n',jsonencode(s,'PrettyPrint',true));fclose(fid);movefile([file '.tmp'],file,'f');
end
