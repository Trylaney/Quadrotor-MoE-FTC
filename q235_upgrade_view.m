function q235_upgrade_view(profile)
% Inspect actual saved official-model runs, no synthetic plots.
if nargin<1,profile='full';end
root=fileparts(mfilename('fullpath'));runDir=fullfile(root,'runs',char(profile));res=fullfile(runDir,'simscape','holdout','results.csv');assert(isfile(res),'No Simscape holdout results');T=readtable(res,'TextType','string');
fig=uifigure('Name','Project 235 upgrade - actual simulation results','Position',[100 100 1150 760]);g=uigridlayout(fig,[4 2]);g.RowHeight={38,38,'1x',180};
items=cell(height(T),1);for i=1:height(T),items{i}=sprintf('Case %d | mode %d | %.2f kg | %.0f%% rotor %d',T.scenario(i),T.mode(i),T.payload_kg(i),100*T.loss(i),T.rotor(i));end
lab=uilabel(g,'Text','New local Simscape holdout - landing is a descent proxy, not contact','FontWeight','bold');lab.Layout.Column=[1 2];
dd=uidropdown(g,'Items',items,'ItemsData',1:height(T),'ValueChangedFcn',@(~,~)refresh());
btn=uibutton(g,'Text','Re-run selected scenario (not part of holdout)','ButtonPushedFcn',@(~,~)rerun());
ax=uiaxes(g);ax2=uiaxes(g);tab=uitable(g);tab.Layout.Column=[1 2];refresh();
function refresh
 row=T(dd.Value,:);tab.Data=T(T.scenario==row.scenario,{'mode','valid','tracking','landing','ratedPower','faultRMSE','etaTailMAE','rlAlpha','referenceScale'});cla(ax);cla(ax2);
 if ~isfile(row.trace),title(ax,'No valid trace');return;end
 X=readtable(row.trace);plot3(ax,X.px,X.py,X.pz,'b',X.ref_x,X.ref_y,X.ref_z,'k--');grid(ax,'on');view(ax,3);title(ax,'Actual and original reference');xlabel(ax,'X (m)');ylabel(ax,'Y (m)');zlabel(ax,'Z (m)');legend(ax,{'Actual','Original reference'});
 plot(ax2,X.time_s,X{:,{'eta1','eta2','eta3','eta4','rl_alpha','reference_scale'}});title(ax2,'Estimated efficiency and supervision');legend(ax2,{'eta1','eta2','eta3','eta4','RL alpha','reference scale'});ylim(ax2,[0 1.05]);xlabel(ax2,'s');
end
function rerun
 try
  row=T(dd.Value,:);v=uigetdir(pwd,'Select official Simscape model root');if isequal(v,0),return;end
  bank=readtable(fullfile(runDir,'simscape','holdout_bank.csv'));c=q235v14.loadRun(runDir);s=bank(bank.scenario==row.scenario,:);out=fullfile(runDir,'live',char(datetime('now','Format','yyyyMMdd_HHmmss_SSS')));r=q235v14.simCase(v,out,s,row.mode,c);uialert(fig,char(r.status),'Live case status');
 catch ME,uialert(fig,ME.message,'Error');end
end
end
