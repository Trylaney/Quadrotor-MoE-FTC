function r=rankSim(T)
healthy=T.loss==0;fault=~healthy;track=T.qualifiedTracking;land=T.qualifiedLanding;v=T.faultRMSE;v(~T.valid|~isfinite(v))=30;v=min(30,v);v(~track&~land)=v(~track&~land)+10;
r=[nnz(~T.valid) nnz(healthy&~track) nnz(fault&~(track|land)) nnz(fault&~track) mean(v(fault))];
end
