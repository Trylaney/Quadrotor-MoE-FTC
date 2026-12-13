function out=q235_mw_check()
% Verify the exact packaged artifacts and locally execute actor probes.
root=fileparts(mfilename('fullpath'));addpath(root,'-begin');
M=readtable(fullfile(root,'release_manifest.csv'),'TextType','string');
for i=1:height(M)
 p=fullfile(root,char(M.path(i)));
 assert(isfile(p)&&strcmp(q235v14.sha256(p),char(M.sha256(i))), ...
  'Release file missing or changed: %s',char(M.path(i)));
end
E=jsondecode(fileread(fullfile(root,'ACTOR_EXPORT.json')));
meta=fullfile(root,'evidence','original_metadata');
L=jsondecode(fileread(fullfile(meta,'training_selection_lock.json')));
S=jsondecode(fileread(fullfile(meta,'simscape','selection_lock.json')));
assert(strcmp(q235v14.sha256(fullfile(meta,'training_selection_lock.json')),E.trainingLockSHA256));
assert(strcmp(E.trainingLockSHA256,S.trainingLockHash)&&S.selectedMode==4);
assert(strcmp(q235v14.sha256(fullfile(meta,'development_bank.csv')),L.developmentBankHash));
assert(strcmp(q235v14.sha256(fullfile(meta,'holdout_bank.csv')),L.holdoutBankHash));
assert(strcmp(q235v14.sha256(fullfile(meta,'simscape','development_bank.csv')),S.devHash));
assert(strcmp(q235v14.sha256(fullfile(meta,'simscape','holdout_bank.csv')),S.holdoutHash));
assert(exist('rlTD3Agent','file')~=0,'Reinforcement Learning Toolbox required');
assert(exist('dlnetwork','class')~=0,'Deep Learning Toolbox required');
records=struct([]);
for i=1:numel(E.records)
 r=E.records(i);
 p=fullfile(root,'actors',[r.expert '_actor.mat']);
 assert(strcmp(q235v14.sha256(p),r.actorSHA256));
 assert(strcmp(r.originalAgentSHA256,L.records(i).agentSHA256));
 assert(r.selectedEpisode==L.records(i).selectedEpisode);
 d=load(p,'obs','expected');
 assert(size(d.obs,1)==33&&size(d.obs,2)==r.probeCount);
 y=q235v14.probe(q235v14.loadActor(p),d.obs);
 assert(isequal(size(y),size(d.expected))&&all(isfinite(y),'all'));
 err=max(abs(y-d.expected),[],'all');
 assert(err<=r.tolerance,'Actor %s probe mismatch: %.8g',r.expert,err);
 records(i).expert=r.expert;records(i).probes=r.probeCount;
 records(i).maxProbeError=err;records(i).tolerance=r.tolerance;
 fprintf('%s: %d probes, max error %.9g PASS\n',r.expert,r.probeCount,err);
end
out=struct('matlab',version,'sourceFilesVerified',height(M),'selectedMode',S.selectedMode, ...
 'records',records,'note','Local finite-probe check only; not a Simscape replay.');
disp(out);fprintf('MW RELEASE CHECK PASS (not flight validation).\n');
end
