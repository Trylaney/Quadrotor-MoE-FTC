function q235_mw_view()
% Historical tables and optional live trace; never fabricate historical trajectories.
root=fileparts(mfilename('fullpath'));
T=readtable(fullfile(root,'evidence','holdout_results_compact.csv'),'TextType','string');
fig=uifigure('Name','Project 235 - audited R2025b evidence','Position',[80 80 1120 780]);
g=uigridlayout(fig,[5 2]);g.RowHeight={42,38,225,'1x',35};
lab=uilabel(g,'Text','Historical holdout (336 valid runs). Corrected descent proxy; no contact claim.','FontWeight','bold');lab.Layout.Column=[1 2];
items=arrayfun(@(k)sprintf('Scenario %d | mode %d | loss %.0f%%',T.scenario(k),T.mode(k),100*T.loss(k)),1:height(T),'UniformOutput',false);
dd=uidropdown(g,'Items',items,'ItemsData',1:height(T),'ValueChangedFcn',@(~,~)refresh());
dd.Value=find(T.mode==4,1);
uibutton(g,'Text','Re-run selected case (new diagnostic)','ButtonPushedFcn',@(~,~)rerun());
tab=uitable(g);tab.Layout.Column=[1 2];
ax=uiaxes(g);ax2=uiaxes(g);
status=uilabel(g,'Text','No historical raw traces in the lightweight package. Re-run to plot actual trajectories.');
status.Layout.Column=[1 2];refresh();
function refresh()
 r=T(dd.Value,:);
 tab.Data=T(T.scenario==r.scenario,{'mode','valid','qualifiedTracking','ratedPower','correctedQualifiedLanding','faultRMSE','etaTailMAE'});
 cla(ax);cla(ax2);title(ax,'Live trajectory not run');title(ax2,'Live efficiency not run');
 status.Text='Historical table only. Raw traces are not bundled.';
end
function rerun()
 try
  r=T(dd.Value,:);v=uigetdir(pwd,'Select official Simscape model root');if isequal(v,0),return;end
  status.Text='Running selected diagnostic case...';drawnow;
  [R,out]=q235_mw_replay(v,'holdout',r.scenario,r.mode,[]);
  X=readtable(char(R.trace(1)));
  plot3(ax,X.px,X.py,X.pz,'b',X.ref_x,X.ref_y,X.ref_z,'k--');grid(ax,'on');view(ax,3);
  xlabel(ax,'X (m)');ylabel(ax,'Y (m)');zlabel(ax,'Z (m)');title(ax,'New diagnostic trace');legend(ax,{'Actual','Original reference'});
  plot(ax2,X.time_s,X{:,{'eta1','eta2','eta3','eta4'}});title(ax2,'Estimated rotor efficiencies');xlabel(ax2,'s');ylim(ax2,[0 1.05]);
  status.Text=sprintf('New replay: tracking %d, descent proxy %d, rated power %d. %s',R.qualifiedTracking(1),R.qualifiedLanding(1),R.ratedPower(1),out);
 catch ME
  status.Text='Replay failed. See error message and live_runs.';
  uialert(fig,ME.message,'Replay error');
 end
end
end
