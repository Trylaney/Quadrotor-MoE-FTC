function out=q235_upgrade_validate(vendorRoot,profile)
% Real official-model validation; uses stored MATLAB-trained agents.
if nargin<2,profile='full';end
root=fileparts(mfilename('fullpath'));addpath(root);
if nargin<1||isempty(vendorRoot),vendorRoot=uigetdir(pwd,'Select extracted official Simscape model root');assert(~isequal(vendorRoot,0),'No model selected');end
[ok,info]=fileattrib(vendorRoot);assert(ok);vendorRoot=info.Name;
assert(isfile(fullfile(vendorRoot,'Quadcopter_Drone.prj'))&&isfile(fullfile(vendorRoot,'Models','quadcopter_package_delivery.slx')),'Wrong official model root');
runDir=fullfile(root,'runs',char(profile));assert(isfile(fullfile(runDir,'TRAIN_COMPLETE.json')),'Run q235_upgrade_train first');c=q235v14.loadRun(runDir);
out=fullfile(runDir,'simscape');if ~isfolder(out),mkdir(out);end
lockTrain=jsondecode(fileread(fullfile(runDir,'training_selection_lock.json')));modes=lockTrain.modes(:).';
meta=struct('vendorRoot',vendorRoot,'vendorModelSHA256',q235v14.sha256(fullfile(vendorRoot,'Models','quadcopter_package_delivery.slx')),'matlab',version,'toolboxes',ver,'trainingLockSHA256',q235v14.sha256(fullfile(runDir,'training_selection_lock.json')));
path=fullfile(out,'environment_lock.mat');if isfile(path),x=load(path,'meta');assert(isequaln(x.meta,meta),'Simulation environment changed. Preserve old output.');else,save(path,'meta');end
D=q235v14.simBank('development',char(profile));H=q235v14.simBank('holdout',char(profile));
writetable(D,fullfile(out,'development_bank.csv'));writetable(H,fullfile(out,'holdout_bank.csv'));
% Structural preflight, independent of model selection. Do not burn a large budget if broken.
p=q235v14.simCase(vendorRoot,fullfile(out,'preflight'),D(1,:),1,c);assert(p.valid,'PID preflight failed. Read preflight error.txt; do not proceed.');
p=q235v14.simCase(vendorRoot,fullfile(out,'preflight'),D(find(D.loss>0,1),:),2,c);assert(p.valid,'MATLAB actor preflight failed. Read preflight error.txt.');
T=q235v14.simEvaluate(vendorRoot,fullfile(out,'development'),D,modes,c);
scores=zeros(numel(modes),5);for i=1:numel(modes),scores(i,:)=q235v14.rankSim(T(T.mode==modes(i),:));end
[~,order]=sortrows(scores);selected=modes(order(1));
selection=struct('modes',modes,'selectedMode',selected,'developmentScores',scores,'devHash',q235v14.sha256(fullfile(out,'development_bank.csv')),'holdoutHash',q235v14.sha256(fullfile(out,'holdout_bank.csv')),'trainingLockHash',meta.trainingLockSHA256,'rule','development only; no holdout-based tuning');
lock=fullfile(out,'selection_lock.json');if isfile(lock),old=jsondecode(fileread(lock));assert(old.selectedMode==selected&&strcmp(old.devHash,selection.devHash)&&strcmp(old.holdoutHash,selection.holdoutHash)&&strcmp(old.trainingLockHash,selection.trainingLockHash),'Selection changed; never reuse holdout');else,q235v14.writeJson(lock,selection);end
Hresults=q235v14.simEvaluate(vendorRoot,fullfile(out,'holdout'),H,modes,c);
S=struct([]);for mode=modes
 t=Hresults(Hresults.mode==mode,:);s=struct('mode',mode,'cases',height(t),'valid',nnz(t.valid),'tracking',nnz(t.tracking),'landing',nnz(t.landing),'qualifiedTracking',nnz(t.qualifiedTracking),'qualifiedLanding',nnz(t.qualifiedLanding));if isempty(S),S=s;else,S(end+1)=s;end
end
q235v14.writeJson(fullfile(out,'VALIDATION_COMPLETE.json'),struct('selection',selection,'results',S,'allCasesValid',all(Hresults.valid),'simulationOnly',true));
q235_upgrade_report(runDir);fprintf('Simscape evaluation complete (validity and outcomes in report): %s\n',out);
end
