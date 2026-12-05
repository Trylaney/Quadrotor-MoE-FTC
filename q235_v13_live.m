function s=q235_v13_live(vendorRoot,scenario,mode,res)
% Optional on-demand repeat; not part of the locked final evaluation.
root=fileparts(mfilename('fullpath'));
if nargin<4,res=fullfile(root,'results');end
q=load(fullfile(res,'deployment_config.mat'),'c','selection');c=q.c;
T=readtable(fullfile(res,'holdout.csv'));r=T(T.scenario==scenario&T.mode==mode,:);assert(height(r)==1);
if r.payload_kg<.5,c.payloadKg=.05;c.mass=c.lightMass;else,c.payloadKg=1;end
a=2*pi*mod(scenario*7,23)/23;c.delta=[.48*cos(a);.55*sin(a);.18+.07*cos(2*a)];c.maneuverStart=15.8+.15*mod(scenario,3);c.maneuverDuration=5.8+.2*mod(scenario,4);c.faultTime=18.6+.38*mod(scenario,5);
out=fullfile(root,'live_runs',char(datetime('now','Format','yyyyMMdd_HHmmss_SSS')));
s=q235_v13_case(vendorRoot,r.loss,r.rotor,mode,out,c);
end
