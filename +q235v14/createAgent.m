function [agent,parity]=createAgent(path,device,probe,batch)
[o,a]=q235v14.specs();[net,raw]=q235v14.readActor(path);
actor=rlContinuousDeterministicActor(net,o,a,'ObservationInputNames','obs','UseDevice','cpu');
ref=q235v14.actorReference(raw,probe);actual=q235v14.probe(actor,probe);
parity=max(abs(ref-actual),[],'all');assert(parity<=3e-5,'Actor import mismatch: %.8g',parity);
actor.UseDevice=device;
critic1=critic(o,a,device,size(raw.layers(1).weight,1));critic2=critic(o,a,device,size(raw.layers(1).weight,1));
opts=rlTD3AgentOptions('SampleTime',.1,'DiscountFactor',.99,'TargetSmoothFactor',.005,'ExperienceBufferLength',200000,'MiniBatchSize',batch,'PolicyUpdateFrequency',2);
if isprop(opts,'LearningFrequency'),opts.LearningFrequency=4;end
if isprop(opts,'MaxMiniBatchPerEpoch'),opts.MaxMiniBatchPerEpoch=1;end
opts.ActorOptimizerOptions.LearnRate=8e-5;opts.CriticOptimizerOptions(1).LearnRate=3e-4;opts.CriticOptimizerOptions(2).LearnRate=3e-4;
opts.ExplorationModel.StandardDeviation=.15;opts.ExplorationModel.StandardDeviationDecayRate=0;
opts.TargetPolicySmoothModel.StandardDeviation=.2;
if isprop(opts.TargetPolicySmoothModel,'LowerLimit'),opts.TargetPolicySmoothModel.LowerLimit=-.5;opts.TargetPolicySmoothModel.UpperLimit=.5;end
if isprop(opts,'ResetExperienceBufferBeforeTraining'),opts.ResetExperienceBufferBeforeTraining=false;end
if isprop(opts,'InfoToSave'),opts.InfoToSave=struct('Optimizer',true,'PolicyState',true,'Target',true,'ExperienceBuffer',true);end
if isprop(opts,'SaveExperienceBufferWithAgent'),opts.SaveExperienceBufferWithAgent=true;end
agent=rlTD3Agent(actor,[critic1 critic2],opts);agent.UseExplorationPolicy=false;
end
function q=critic(o,a,dev,w)
net=dlnetwork();net=addLayers(net,featureInputLayer(33,'Normalization','none','Name','obs'));net=addLayers(net,featureInputLayer(6,'Normalization','none','Name','action'));
net=addLayers(net,[concatenationLayer(1,2,'Name','cat');fullyConnectedLayer(w,'Name','qfc1');reluLayer('Name','qr1');fullyConnectedLayer(w,'Name','qfc2');reluLayer('Name','qr2');fullyConnectedLayer(1,'Name','qout')]);
net=connectLayers(net,'obs','cat/in1');net=connectLayers(net,'action','cat/in2');net=initialize(net);
q=rlQValueFunction(net,o,a,'ObservationInputNames','obs','ActionInputNames','action','UseDevice',dev);
end
