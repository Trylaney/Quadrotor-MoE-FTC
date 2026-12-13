function q235_upgrade_stress(profile)
% Post-training sensitivity study, not a new untouched confirmatory holdout.
% Common paired disturbances; never feed results back into the frozen selection.
if nargin<1,profile='full';end
root=fileparts(mfilename('fullpath'));runDir=fullfile(root,'runs',char(profile));assert(isfile(fullfile(runDir,'TRAIN_COMPLETE.json')));c=q235v14.loadRun(runDir);
rows=q235v14.bank('holdout',4);rows(:,8)=rows(:,8)+812345;lock=jsondecode(fileread(fullfile(runDir,'training_selection_lock.json')));modes=lock.modes(:).';
out=fullfile(runDir,'stress');if ~isfolder(out),mkdir(out);end
stress=[.025 0 0;.075 0 0;.025 2 0;.075 2 .03];R=struct([]);
for k=1:size(stress,1)
 c.sensorNoise=stress(k,1);c.sensorDelaySteps=stress(k,2);c.sensorBias=stress(k,3);
 for mode=modes
  [a,b]=q235v14.flags(mode);c.variant=double(a)+2*double(b);[s,T]=q235v14.evaluate(c,rows,@(z)q235v14.modeAction(z,c,mode));
  s.mode=mode;s.noiseN=c.sensorNoise;s.delaySeconds=c.sensorDelaySteps*c.dt;s.biasN=c.sensorBias;writetable(T,fullfile(out,sprintf('stress%d_mode%d.csv',k,mode)));
  if isempty(R),R=s;else,R(end+1)=s;end
 end
end
q235v14.writeJson(fullfile(out,'STRESS_COMPLETE.json'),R);
end
