function [summary,T]=evaluate(c,rows,actionFcn)
% Fixed random streams; environment and noise identical for each paired scenario.
old=rng;clean=onCleanup(@()rng(old)); %#ok<NASGU>
results=cell(size(rows,1),1);
for i=1:size(rows,1)
 rng(rows(i,8),'twister');[o,s]=q235v14.reset(c,1,rows(i,1:7));s.noiseSequence=randn(4,c.decisions*c.sub);
 for k=1:c.decisions
  a=actionFcn(o);[o,~,done,s]=q235v14.step(a,s);if done,break;end
 end
 r=q235v14.metrics(s);r.scenario=i;r.rotor=rows(i,1);r.loss=rows(i,2);r.payloadFraction=rows(i,4);results{i}=r;
end
T=struct2table(vertcat(results{:}));h=T.loss==0;f=~h;cost=min(T.faultRMSE,15);cost(T.failure)=15;cost(T.landing)=min(cost(T.landing),3);cost(~isfinite(cost))=15;
sorted=sort(cost(f),'descend');rank=[nnz(h&~T.tracking),nnz(f&~(T.tracking|T.landing)),nnz(f&~T.tracking),mean(cost(f)),mean(sorted(1:max(1,ceil(.2*numel(sorted)))))];
summary=struct('cases',height(T),'tracking',nnz(T.tracking),'landing',nnz(T.landing),'failure',nnz(T.failure),'rank',rank,'meanFaultPenalty',mean(cost(f)));
end
