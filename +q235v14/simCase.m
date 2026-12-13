function row=simCase(vendor,out,S,mode,c)
folder=fullfile(out,sprintf('case%03d',S.scenario),sprintf('mode%d',mode));if ~isfolder(folder),mkdir(folder);end
c.payloadKg=S.payload_kg;if c.payloadKg<.5,c.mass=c.lightMass;end
c.delta=[S.dx;S.dy;S.dz];c.maneuverStart=S.maneuverStart;c.maneuverDuration=S.maneuverDuration;c.faultTime=S.faultTime;
manifest=fullfile(folder,'configuration.mat');result=fullfile(folder,'row.mat');
if isfile(manifest),p=load(manifest,'c');assert(isequaln(p.c,c),'Configuration mismatch; preserve the old run');else,save(manifest,'c');end
if isfile(result),r=load(result,'row');row=r.row;if row.valid||~endsWith(out,'preflight'),return;end;delete(result);end
row=struct('scenario',S.scenario,'payload_kg',S.payload_kg,'loss',S.loss,'rotor',S.rotor,'mode',mode,'valid',false,'tracking',false,'landing',false,'ratedPower',false,'qualifiedTracking',false,'qualifiedLanding',false,'faultRMSE',NaN,'trackingRMSE',NaN,'tailRMSE',NaN,'maxTilt',NaN,'etaTailMAE',NaN,'rlAlpha',NaN,'referenceScale',NaN,'seconds',NaN,'status',"not_run",'trace',"");
try
 r=q235_v14_case(vendor,S.loss,S.rotor,mode,folder,c);
 row.valid=r.simulationCompleted&&r.actualSeconds>=26-1e-4&&r.finiteOutputs&&r.injectionPass;
 row.tracking=row.valid&&r.strictPass;row.landing=row.valid&&r.controlledLandingCriteriaPass;row.ratedPower=row.valid&&r.measuredPropellerPowerWithinRated;
 row.qualifiedTracking=row.tracking&&row.ratedPower;row.qualifiedLanding=row.landing&&row.ratedPower;
 row.faultRMSE=r.postFaultRMSE;row.trackingRMSE=r.trackingRMSE;row.tailRMSE=r.tailPositionRMSE;row.maxTilt=r.maxAbsTiltPost;row.etaTailMAE=r.etaTailMAE;row.rlAlpha=r.meanRLAlpha;row.referenceScale=r.meanReferenceScale;row.seconds=r.actualSeconds;
 if row.valid,row.status="valid";else,row.status="invalid_log";end
 csv=dir(fullfile(folder,'vendor_ftc_*.csv'));if numel(csv)==1,row.trace=string(fullfile(csv.folder,csv.name));end
catch ME
 row.status=string(['execution_error_' ME.identifier]);fid=fopen(fullfile(folder,'error.txt'),'w');fprintf(fid,'%s',getReport(ME,'extended','hyperlinks','off'));fclose(fid);fprintf(2,'Case %d mode %d error: %s\n',S.scenario,mode,ME.message);
end
q235v14.saveAtomic(result,struct('row',row));
end
