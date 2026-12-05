function q235_v13_product
% Interactive inspection of ACTUAL saved Simscape runs. No synthetic traces.
root=fileparts(mfilename('fullpath'));res=fullfile(root,'results');
if ~isfile(fullfile(res,'holdout.csv')),res=fullfile(root,'runs','diagnostics','v13_final');end
assert(isfile(fullfile(res,'holdout.csv'))&&isfile(fullfile(res,'selection_lock.json')),'Run q235_v13_final first, or open the exported product.');
T=readtable(fullfile(res,'holdout.csv'),'TextType','string');
S=jsondecode(fileread(fullfile(res,'selection_lock.json')));
labels=["Uncompensated PID","Compensated PID","Transferred TD3 A","Transferred TD3 B","Transferred MoE","Frozen legacy MoE"];
fig=uifigure('Name','Project 235 | Fault-tolerant quadrotor simulation','Position',[100 100 1120 750]);
g=uigridlayout(fig,[4 2]);g.RowHeight={42,36,'1x',190};g.ColumnWidth={'1x','1x'};
hdr=uilabel(g,'Text',sprintf('Project 235 v1.3 | Frozen deployment: %s | Simulation only',labels(S.deployed_mode+1)),'FontWeight','bold','FontSize',15);hdr.Layout.Row=1;hdr.Layout.Column=[1 2];
items=cell(height(T),1);for i=1:height(T),items{i}=sprintf('#%03d | %.2f kg | %s | rotor %d | %.0f%%',T.scenario(i),T.payload_kg(i),labels(T.mode(i)+1),T.rotor(i),T.loss(i)*100);end
dd=uidropdown(g,'Items',items,'ItemsData',1:height(T),'Value',1,'ValueChangedFcn',@(~,~)refresh());dd.Layout.Row=2;dd.Layout.Column=1;
btn=uibutton(g,'Text','Run selected scenario in official Simscape model','ButtonPushedFcn',@(~,~)live());btn.Layout.Row=2;btn.Layout.Column=2;
ax=uiaxes(g);ax.Layout.Row=3;ax.Layout.Column=1;
ax2=uiaxes(g);ax2.Layout.Row=3;ax2.Layout.Column=2;
ut=uitable(g);ut.Layout.Row=4;ut.Layout.Column=[1 2];
idx=find(T.mode==S.deployed_mode & T.loss==.25,1);if ~isempty(idx),dd.Value=idx;end
refresh();
function refresh
 i=dd.Value;row=T(i,:);paired=T(T.scenario==row.scenario,:);
 ut.Data=paired(:,{'mode','payload_kg','loss','rotor','valid','strict_pass','landing_pass','power_pass','post_fault_rmse','tracking_rmse','max_tilt','status'});
 cla(ax);cla(ax2);file=fullfile(res,char(row.trace));
 if ~isfile(file)
  title(ax,'No valid trace exported for this case');title(ax2,char(row.status));return
 end
 X=readtable(file);t=X.time_s;plot3(ax,X.px,X.py,X.pz,'b','LineWidth',1.7);hold(ax,'on');plot3(ax,X.ref_x,X.ref_y,X.ref_z,'k--','LineWidth',1.3);hold(ax,'off');grid(ax,'on');xlabel(ax,'X (m)');ylabel(ax,'Y (m)');zlabel(ax,'Z (m)');title(ax,'Actual / reference trajectory');legend(ax,{'Actual','Reference'},'Location','best');view(ax,3);
 plot(ax2,t,X.roll*180/pi,t,X.pitch*180/pi,'LineWidth',1.2);grid(ax2,'on');xlabel(ax2,'Simulation time (s)');ylabel(ax2,'Angle (deg)');title(ax2,sprintf('Tracking: %d | Landing: %d | RMSE %.3f m',row.strict_pass,row.landing_pass,row.post_fault_rmse));legend(ax2,{'Roll','Pitch'},'Location','best');
end
function live
 try
  vendor=uigetdir(pwd,'Select extracted official Simscape project');if isequal(vendor,0),return;end
  i=dd.Value;row=T(i,:);q235_v13_live(vendor,row.scenario,row.mode,res);
 catch ME,uialert(fig,ME.message,'Simulation error');end
end
end
