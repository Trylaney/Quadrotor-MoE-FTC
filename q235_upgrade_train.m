function runDir=q235_upgrade_train(profile,device,source)
% Full MATLAB-native training. Each profile has a separate output directory.
% Example: q235_upgrade_train('full','auto','D:\Quadrotor-MoE-FTC')
if nargin<1||isempty(profile),profile='full';end
if nargin<2||isempty(device),device='auto';end
if nargin<3,source=[];end
root=fileparts(mfilename('fullpath'));addpath(root);base=q235_upgrade_setup(source);
assert(exist('rlFunctionEnv','file')~=0&&exist('rlTD3Agent','file')~=0&&exist('dlnetwork','class')~=0,'Install Reinforcement Learning Toolbox and Deep Learning Toolbox.');
device=q235v14.chooseDevice(device);c=q235v14.config(base);
switch char(profile)
 case 'smoke',episodes=10;block=10;ndev=1;nhold=1;
 case 'pilot',episodes=100;block=50;ndev=1;nhold=2;
 case {'full','official'},episodes=1000;block=250;ndev=4;nhold=8;
 case 'extended',episodes=5000;block=500;ndev=4;nhold=16;
 otherwise,error('Use smoke, pilot, official, full, or extended.');
end
runDir=fullfile(root,'runs',char(profile));if ~isfolder(runDir),mkdir(runDir);end
if isfile(fullfile(runDir,'TRAIN_COMPLETE.json'))
 fprintf('Training already completed for profile %s. Validating hashes before reuse.\n',profile);q235v14.loadRun(runDir);return;
end
if isfile(fullfile(runDir,'training_selection_lock.json'))
 q235v14.loadRun(runDir);
 if ~isfile(fullfile(runDir,'SURROGATE_HOLDOUT_COMPLETE.json')),q235_upgrade_surrogate(runDir);end
 lock=jsondecode(fileread(fullfile(runDir,'training_selection_lock.json')));q235v14.writeJson(fullfile(runDir,'TRAIN_COMPLETE.json'),lock);q235_upgrade_report(runDir);return;
end
old=rng;cleanup=onCleanup(@()rng(old));rng(2351444,'twister');probe=2*rand(33,48)-1;probe(19:22,:)=-rand(4,48); %#ok<NASGU>
dev=q235v14.bank('development',ndev);hold=q235v14.bank('holdout',nhold);writematrix(dev,fullfile(runDir,'development_bank.csv'));writematrix(hold,fullfile(runDir,'holdout_bank.csv'));
meta=struct('profile',char(profile),'matlab',version,'toolboxes',ver,'device',device,'episodesPerAgent',episodes,'devCases',size(dev,1),'holdoutCases',size(hold,1),'baselineCommit','c32eef724cd95f03a3595e92295094c992878b21');q235v14.writeJson(fullfile(runDir,'training_plan.json'),meta);
q235_upgrade_test(base); % prerequisites, deterministic fixtures, actor parity
c.variant=0;
recordA=q235v14.trainOne(c,fullfile(runDir,'expertA'),1,episodes,block,device,probe,dev,fullfile(base,'results/training/expert0/actor.json'));
recordB=q235v14.trainOne(c,fullfile(runDir,'expertB'),2,episodes,block,device,probe,dev,fullfile(base,'results/training/expert1/actor.json'));
records=[recordA,recordB];modes=[1 2 3 4];
if ~strcmp(profile,'official')
 c.variant=3;
 recordC=q235v14.trainOne(c,fullfile(runDir,'expertC'),3,episodes,block,device,probe,dev,fullfile(base,'results/training/expert0/actor.json'));
 records=[records,recordC];modes=[1 2 3 4 6 7 8 9];
end
c.variant=0;c.agentA=fullfile(runDir,'expertA','agent.mat');c.agentB=fullfile(runDir,'expertB','agent.mat');c.agentC=fullfile(runDir,'expertC','agent.mat');
q235v14.saveAtomic(fullfile(runDir,'deployment_config.mat'),struct('c',c));
lock=struct('trainingProfile',char(profile),'records',records,'developmentBankHash',q235v14.sha256(fullfile(runDir,'development_bank.csv')),'holdoutBankHash',q235v14.sha256(fullfile(runDir,'holdout_bank.csv')),'modes',modes,'note','Agents chosen using development only; new holdout reported without selection.');
q235v14.writeJson(fullfile(runDir,'training_selection_lock.json'),lock);
q235_upgrade_surrogate(runDir);
q235v14.writeJson(fullfile(runDir,'TRAIN_COMPLETE.json'),lock);q235_upgrade_report(runDir);
fprintf('MATLAB training and surrogate evaluation complete: %s\n',runDir);
end
