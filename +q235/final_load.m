function p=final_load(folder)
% Load locked models and pack into a numeric vector for MATLAB/Simulink.
if nargin<1,folder='runs/diagnostics/final235';end
f=jsondecode(fileread(fullfile(folder,'fixture.json')));
assert(strcmp(f.version,'final235-fixture1') && f.replay_matches,'Fixture replay not verified');
a=jsondecode(fileread(fullfile(folder,'actor_v05.json')));b=jsondecode(fileread(fullfile(folder,'actor_v084.json')));
g=jsondecode(fileread(fullfile(folder,'fusion.json')));assert(strcmp(g.name,f.winner)&&strcmp(g.kind,'dynamic'));
keys={'loss_est','loss_rate','position_error','velocity_error','tilt','body_rate','motor_load','thrust_reserve_risk','actor_disagreement'};
C=zeros(9,2,'single');for i=1:numel(g.features),j=find(strcmp(keys,g.features{i}));assert(isscalar(j));C(j,:)=single(g.coef(i,:));end
assert(isequal(size(g.bias),[6 2])&&abs(g.rate-.35)<1e-8);
p=[single(g.bias(:));C(:);pack(a);pack(b)];assert(all(isfinite(p)));
end
function v=pack(a)
assert(a.obs==33&&a.act==6&&numel(a.layers)==3);v=single([]);
for i=1:3
    W=single(a.layers(i).weight);b=single(a.layers(i).bias(:));assert(size(W,1)==numel(b));v=[v;single(size(W,1));single(size(W,2));W(:);b]; %#ok<AGROW>
end
end
