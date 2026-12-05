function p=q235_v13_pack(filename)
% Numeric portable policy; JSON exported by train_v13.py.
a=jsondecode(fileread(filename));assert(a.obs==33&&a.act==6&&numel(a.layers)==3,'Unexpected actor architecture.');
p=[];
for k=1:3
 W=double(a.layers(k).weight);b=double(a.layers(k).bias(:));
 assert(size(W,1)==numel(b)&&all(isfinite(W(:)))&&all(isfinite(b)));
 p=[p;size(W,1);size(W,2);W(:);b]; %#ok<AGROW>
end
assert(all(isfinite(p)));
end
