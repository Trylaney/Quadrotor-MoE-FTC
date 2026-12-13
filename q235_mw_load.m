function [c,base]=q235_mw_load(baselineRoot)
% Rebind all old absolute paths without changing the trained policy.
if nargin<1,baselineRoot=[];end
root=fileparts(mfilename('fullpath'));addpath(root,'-begin');
base=q235_upgrade_setup(baselineRoot);
a=load(fullfile(root,'deployment_config.mat'),'c');c=a.c;
c.v13Root=base;
c.agentA=fullfile(root,'actors','expertA_actor.mat');
c.agentB=fullfile(root,'actors','expertB_actor.mat');
c.agentC=fullfile(root,'actors','expertC_actor.mat');
end
