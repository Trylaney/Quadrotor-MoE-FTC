function rows=bank(split,n)
% Separate scenario generation streams, paired across policies. Never select on holdout.
if strcmp(split,'development'),seed=23514031;elseif strcmp(split,'holdout'),seed=23514071;else,error('Unknown split');end
old=rng;clean=onCleanup(@()rng(old));rng(seed,'twister'); %#ok<NASGU>
rows=zeros(3*6*n,8);k=0;
for frac=[0 .5 1]
 for loss=[0 .1 .25 .5 .75 1]
  for j=1:n,k=k+1;rows(k,:)=[1+mod(j-1,4) loss 9.6+2.9*rand frac (2*rand(1,3)-1).*[.75 .75 .20]+[0 0 .08] seed+k*17];end
 end
end
end
