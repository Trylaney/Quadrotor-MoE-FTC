function b=final_fixture(folder)
% Binary layout exported by Python, little endian FP32.
b.meta=jsondecode(fileread(fullfile(folder,'fixture.json')));n=b.meta.n;assert(b.meta.steps==480&&b.meta.sub==4&&b.meta.replay_matches);
b.p=q235.final_load(folder);b.bank=readmatrix(fullfile(folder,'test_bank.csv'));assert(isequal(size(b.bank),[n 8]));b.noise=readF('noise.f32',[4 480 n]);b.ref=readF('ref.f32',[3 2 481]);b.vel=readF('velref.f32',[3 2 481]);b.t=readF('time.f32',[1 481]);b.trace=readF('fusion_trace.f32',[29 121 n]);b.weights=readF('fusion_weights.f32',[18 120 n]);b.metrics=readtable(fullfile(folder,'metrics.csv'),'VariableNamingRule','preserve');assert(height(b.metrics)==n);
    function x=readF(name,sz)
        f=fopen(fullfile(folder,name),'r','ieee-le');assert(f>=0,name);cleanup=onCleanup(@()fclose(f));x=fread(f,prod(sz),'*single');assert(numel(x)==prod(sz)&&isempty(fread(f,1,'uint8')));x=reshape(x,sz);
    end
end
