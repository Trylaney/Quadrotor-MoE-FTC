function q235_upgrade_surrogate(runDir)
c=q235v14.loadRun(runDir);rows=readmatrix(fullfile(runDir,'holdout_bank.csv'));lock=jsondecode(fileread(fullfile(runDir,'training_selection_lock.json')));modes=lock.modes(:).';out=fullfile(runDir,'surrogate_holdout');if ~isfolder(out),mkdir(out);end
summary=struct([]);
for mode=modes
 [imm,sup]=q235v14.flags(mode);c.variant=double(imm)+2*double(sup);
 [s,T]=q235v14.evaluate(c,rows,@(o)q235v14.modeAction(o,c,mode));s.mode=mode;
 writetable(T,fullfile(out,sprintf('mode%d.csv',mode)));if isempty(summary),summary=s;else,summary(end+1)=s;end
 fprintf('Surrogate holdout mode %d: %d/%d tracking, %d landing\n',mode,s.tracking,s.cases,s.landing);
end
q235v14.writeJson(fullfile(runDir,'SURROGATE_HOLDOUT_COMPLETE.json'),summary);
end
