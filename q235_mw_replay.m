function [T,out]=q235_mw_replay(vendorRoot,split,scenario,modes,baselineRoot)
% Replays fixed, archived cases; never rewrites historical results.
if nargin<5,baselineRoot=[];end
root=fileparts(mfilename('fullpath'));addpath(root,'-begin');
if nargin<1||isempty(vendorRoot)
 vendorRoot=uigetdir(pwd,'Select extracted official Simscape model root');
 assert(~isequal(vendorRoot,0),'No vendor folder selected.');
end
[ok,f]=fileattrib(vendorRoot);assert(ok&&f.directory,'Invalid vendor root');vendorRoot=f.Name;
p=fullfile(vendorRoot,'Models','quadcopter_package_delivery.slx');
assert(isfile(p)&&isfile(fullfile(vendorRoot,'Quadcopter_Drone.prj')),'Wrong vendor model root');
assert(ismember(string(split),["development","holdout"]),'Unknown split');
assert(all(ismember(modes,[1 2 3 4 6 7 8 9]))&&numel(unique(modes))==numel(modes),'Invalid modes');
check=q235_mw_check();[c,base]=q235_mw_load(baselineRoot); %#ok<ASGLU>
bank=readtable(fullfile(root,'evidence','original_metadata','simscape',[char(split) '_bank.csv']));
s=bank(bank.scenario==scenario,:);assert(height(s)==1,'Unknown scenario');
env=jsondecode(fileread(fullfile(root,'evidence','environment_metadata.json')));
hash=q235v14.sha256(p);
sameModel=strcmp(hash,env.vendorModelSHA256);
if ~sameModel,warning('Vendor model hash differs from R2025b evidence. This is a new-environment replay, not an exact reproduction.');end
parent=fullfile(root,'live_runs');if ~isfolder(parent),mkdir(parent);end
out=tempname(parent);mkdir(out);
meta=struct('matlab',version,'vendorModelSHA256',hash,'matchesHistoricalModel',sameModel, ...
 'matchesHistoricalMATLAB',strcmp(version,env.matlab),'split',char(split),'scenario',scenario,'modes',modes, ...
 'note','Diagnostic replay of fixed archived case, not a new independent holdout.');
q235v14.writeJson(fullfile(out,'REPLAY_METADATA.json'),meta);
writetable(s,fullfile(out,'scenario.csv'));
rows=cell(numel(modes),1);
for i=1:numel(modes)
 rows{i}=q235v14.simCase(vendorRoot,out,s,modes(i),c);
end
T=struct2table(vertcat(rows{:}));writetable(T,fullfile(out,'results.csv'));
disp(T(:,{'scenario','mode','valid','qualifiedTracking','qualifiedLanding','ratedPower','status'}));
fprintf('Diagnostic replay results: %s\n',out);
assert(all(T.valid),'One or more runs invalid. Read error.txt under the case folders.');
fprintf('MW REPLAY COMPLETE (valid simulation/injection only; tracking may fail).\n');
end
