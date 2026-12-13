function record=trainOne(c,out,expert,episodes,block,device,probe,devRows,initPath)
% A/B native TD3; C is enhanced environment fine-tuning. Checkpoints are independent.
if ~isfolder(out),mkdir(out);end
cp=fullfile(out,'checkpoint.mat');bestFile=fullfile(out,'agent.mat');
seed=23514500+expert;spec=struct('expert',expert,'episodes',episodes,'block',block,'device',device,'variant',c.variant,'initHash',q235v14.sha256(initPath),'matlab',version,'sourceHash',q235v14.sourceFingerprint(),'config',c);
if isfile(cp)
 z=load(cp);assert(isequaln(z.spec,spec),'Checkpoint does not match current training configuration. Use a new run directory.');
 agent=z.agent;done=z.done;bestRank=z.bestRank;bestEpisode=z.bestEpisode;history=z.history;before=z.before;parity=z.parity;rng(z.rngState);
else
 rng(seed,'twister');[agent,parity]=q235v14.createAgent(initPath,device,probe,64);initialActor=getActor(agent);initialActor.UseDevice='cpu';before=q235v14.probe(initialActor,probe);
 done=0;bestRank=inf(1,5);bestEpisode=0;history=struct([]);
 initial=getActor(agent);initial.UseDevice='cpu';[s0,~]=q235v14.evaluate(c,devRows,@(o)q235v14.probe(initial,o));q235v14.writeJson(fullfile(out,'initial_development.json'),s0);
end
while done<episodes
 n=min(block,episodes-done);rng(seed+done+1,'twister');env=q235v14.environment(c,expert);validateEnvironment(env);
 opt=rlTrainingOptions('MaxEpisodes',n,'MaxStepsPerEpisode',c.decisions,'StopTrainingCriteria','EpisodeCount','StopTrainingValue',n,'Verbose',true,'Plots','none','UseParallel',false,'StopOnError','on');
 fprintf('\nExpert %d | episodes %d..%d / %d | %s\n',expert,done+1,done+n,episodes,device);
 stats=train(agent,env,opt);agent.UseExplorationPolicy=false;
 % Verify the number of completed episodes and actual actor output changes.
 try,steps=double(stats.EpisodeSteps(:));catch,try,steps=double(stats.TrainingStats.EpisodeSteps(:));catch,error('Could not extract EpisodeSteps from MATLAB train output. Inspect stats for this MATLAB release.');end,end
 assert(numel(steps)==n&&all(isfinite(steps))&&all(steps>0),'Training stopped early or invalid episode stats');
 done=done+n;actor=getActor(agent);actor.UseDevice='cpu';after=q235v14.probe(actor,probe);delta=max(abs(after-before),[],'all');
 assert(all(isfinite(after),'all'),'Nonfinite trained actor');
 [score,T]=q235v14.evaluate(c,devRows,@(o)q235v14.probe(actor,o));
 r=struct('episode',done,'actualSteps',sum(steps),'actorProbeChange',delta,'development',score);if isempty(history),history=r;else,history(end+1)=r;end
 % Select only a genuinely changed trained actor. No holdout is accessed here.
 [~,idx]=sortrows([score.rank;bestRank]);
 if delta>1e-7&&idx(1)==1
  bestRank=score.rank;bestEpisode=done;
  q235v14.saveAtomic(fullfile(out,sprintf('selected_%05d.mat',done)),struct('agent',agent,'trainingEpisode',done,'parity',parity,'actorProbeChange',delta,'spec',spec));
  writetable(T,fullfile(out,'selected_development.csv'));
 end
 q235v14.saveAtomic(fullfile(out,sprintf('stats_%05d.mat',done)),struct('stats',stats));
 rngState=rng;q235v14.saveAtomic(cp,struct('agent',agent,'done',done,'bestRank',bestRank,'bestEpisode',bestEpisode,'history',history,'before',before,'parity',parity,'rngState',rngState,'spec',spec));
 q235v14.writeJson(fullfile(out,'history.json'),history);
end
assert(bestEpisode>0,'No verified actor change; do not claim native training completed. Increase budget / inspect stats.');
selected=fullfile(out,sprintf('selected_%05d.mat',bestEpisode));assert(isfile(selected),'Selected checkpoint missing');
copyfile(selected,[bestFile '.tmp'],'f');movefile([bestFile '.tmp'],bestFile,'f');
record=struct('expert',expert,'episodes',done,'actualSteps',sum([history.actualSteps]),'selectedEpisode',bestEpisode,'selectedDevelopmentRank',bestRank,'importParity',parity,'agentSHA256',q235v14.sha256(bestFile),'device',device);
q235v14.writeJson(fullfile(out,'COMPLETE.json'),record);
end
