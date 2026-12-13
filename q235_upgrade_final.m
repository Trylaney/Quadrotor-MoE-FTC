function runDir=q235_upgrade_final(vendorRoot,profile,device,source)
% Full MATLAB-only upgrade pipeline: native training, fresh validation, report.
if nargin<1,vendorRoot=[];end
if nargin<2,profile='full';end
if nargin<3,device='auto';end
if nargin<4,source=[];end
runDir=q235_upgrade_train(profile,device,source);q235_upgrade_validate(vendorRoot,profile);
end
