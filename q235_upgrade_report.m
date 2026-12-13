function report=q235_upgrade_report(runDir)
% Report real completed runs only. Never populate placeholder results as facts.
report=fullfile(runDir,'TECHNICAL_REPORT_RESULTS.md');f=fopen(report,'w','n','UTF-8');assert(f>=0);cleanup=onCleanup(@()fclose(f)); %#ok<NASGU>
fprintf(f,'# Project 235 MATLAB-native upgrade results\n\nSimulation study only. No real-flight certification. Simscape landing columns are descent proxies, not ground contact. Historical revision results are in evidence/AUDITED_RESULTS.md.\n\n');
if isfile(fullfile(runDir,'TRAIN_COMPLETE.json'))
 lock=jsondecode(fileread(fullfile(runDir,'TRAIN_COMPLETE.json')));
 fprintf(f,'## MATLAB TD3 training\n\n| Expert | Completed episodes | Actual decisions | Selected trained checkpoint | Actor parity error |\n|---|---:|---:|---:|---:|\n');
 for i=1:numel(lock.records),r=lock.records(i);fprintf(f,'| %d | %d | %d | %d | %.8g |\n',r.expert,r.episodes,r.actualSteps,r.selectedEpisode,r.importParity);end
else,fprintf(f,'Training has not completed.\n');end
fprintf(f,'\n## Historical V13 surrogate holdout (not V14 results)\n\n| Policy | Strict tracking |\n|---|---:|\n| Fixed | 180/288 |\n| Expert A | 171/288 |\n| Expert B | 140/288 |\n| Fusion | 170/288 |\n\n');
fprintf(f,'V13 fixed gains outperform learned experts on the surrogate, unlike the reported official Simscape holdout. Contact, actuator dynamics, timing, randomization and metric mismatch are plausible explanations, not established causes. Individual PID results can vary with the vendor version. Reviewers reported that V13 scenario 6 (25%% loss, rotor 1) passed on an R2026a replay but was stored as a failure.\n');
if isfile(fullfile(runDir,'SURROGATE_HOLDOUT_COMPLETE.json'))
 S=jsondecode(fileread(fullfile(runDir,'SURROGATE_HOLDOUT_COMPLETE.json')));fprintf(f,'\n## New surrogate holdout\n\n| Mode | Cases | Tracking | Landing | Failure |\n|---|---:|---:|---:|---:|\n');
 for i=1:numel(S),r=S(i);fprintf(f,'| %d | %d | %d | %d | %d |\n',r.mode,r.cases,r.tracking,r.landing,r.failure);end
end
p=fullfile(runDir,'simscape','VALIDATION_COMPLETE.json');
if isfile(p)
 V=jsondecode(fileread(p));fprintf(f,'\n## New official Simscape holdout\n\nDevelopment-selected mode: %d. All cases valid: %d.\n\n| Mode | Scheduled | Valid | Strict tracking | Landing | Rated tracking | Rated landing |\n|---|---:|---:|---:|---:|---:|---:|---:|\n',V.selection.selectedMode,V.allCasesValid);
 for i=1:numel(V.results),r=V.results(i);fprintf(f,'| %d | %d | %d | %d | %d | %d | %d |\n',r.mode,r.cases,r.valid,r.tracking,r.landing,r.qualifiedTracking,r.qualifiedLanding);end
else,fprintf(f,'\nNo new Simscape holdout has completed.\n');end
fprintf(f,'\nSee docs/METHODS.md for controller, observations, gain mapping and reward; original calibration identification code was not available and is not claimed reproducible.\n');
end
