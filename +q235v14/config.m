function c=config(base)
c=jsondecode(fileread(fullfile(base,'td3','v13_calibration.json')));
t=jsondecode(fileread(fullfile(base,'results','training','TRAIN_COMPLETE.json')));
n=fieldnames(t.base);for j=1:numel(n),c.(n{j})=t.base.(n{j});end
c.mix=t.mix;c.loadedMass=c.mass;c.v13Root=base;c.dt=.025;c.sub=4;c.decisions=180;
c.gravity=9.81;c.immTransition=[.985 .014 .001;.025 .95 .025;.015 .085 .9];
c.immQ=[.1 5 100]*c.estimatorQ;c.governorReserve=.30;c.predictionSteps=8;
c.uncertaintyK=2;c.sensorNoise=.025;c.riskTilt=.35;c.riskMinZ=.22;c.riskMaxRate=5;
c.maneuverStart=16;c.maneuverDuration=6;c.faultTime=19;c.delta=[.5;.3;.15];
c.variant=0; % 0 = exact baseline structure; 1 = IMM; 2 = governor+risk; 3 = all
% For apples-to-apples evaluation sensor perturbations are identical across arms.
c.sensorDelaySteps=0;c.sensorBias=0;
end
