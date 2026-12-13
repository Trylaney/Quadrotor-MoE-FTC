function T=simBank(split,profile)
% New fixed scenario bank; never use V13 holdout trajectory/time formula.
if strcmp(split,'development'),seed=23514701;else,seed=23514702;end
old=rng;clean=onCleanup(@()rng(old));rng(seed,'twister'); %#ok<NASGU>
if strcmp(profile,'smoke'),losses=[0 .5];rotors=1;
elseif strcmp(profile,'pilot'),losses=[0 .25 .75 1];rotors=[1 3];
elseif strcmp(split,'development'),losses=[0 .25 .5 .75 1];rotors=2;
else,losses=[0 .1 .25 .5 .75 1];rotors=1:4;end
R=[];k=0;
for payload=[1 .05]
 for loss=losses
  rr=rotors;if loss==0,rr=1;end
  for rotor=rr
   k=k+1;theta=2*pi*rand;d=[(.36+.16*rand)*cos(theta),(.36+.20*rand)*sin(theta),.10+.16*rand];
   R(k,:)=[k payload loss rotor d 15.4+.7*rand 5.5+.8*rand 18.3+1.9*rand]; %#ok<AGROW>
  end
 end
end
T=array2table(R,'VariableNames',{'scenario','payload_kg','loss','rotor','dx','dy','dz','maneuverStart','maneuverDuration','faultTime'});
end
