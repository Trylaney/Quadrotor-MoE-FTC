function c=loadRun(runDir)
a=load(fullfile(runDir,'deployment_config.mat'),'c');c=a.c;
root=fileparts(fileparts(mfilename('fullpath')));base=q235_upgrade_setup(c.v13Root);c.v13Root=base;
% Relocatable relative agent paths. Integrity check prevents accidental mix-up.
c.agentA=fullfile(runDir,'expertA','agent.mat');c.agentB=fullfile(runDir,'expertB','agent.mat');c.agentC=fullfile(runDir,'expertC','agent.mat');
lock=jsondecode(fileread(fullfile(runDir,'training_selection_lock.json')));paths={c.agentA,c.agentB,c.agentC};
for i=1:numel(lock.records),assert(strcmp(q235v14.sha256(paths{i}),lock.records(i).agentSHA256),'Agent checksum mismatch');end
assert(strcmp(q235v14.sha256(fullfile(runDir,'holdout_bank.csv')),lock.holdoutBankHash),'Holdout bank modified');
assert(isfolder(root));
end
