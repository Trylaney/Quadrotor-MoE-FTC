function o=final_simulate(s,p,mode,noise,refs,velrefs,t)
% Native closed loop, same two stage functions used by Simulink.
N=480;sub=4;v=q235.final_init(s,p);full=nan(85,N+1,'single');full(:,1)=v;trace=nan(29,N/sub+1,'single');trace(:,1)=pick(v);weights=nan(18,N/sub,'single');
for k=1:N
    v=q235.final_schedule(v,k-1,refs(:,k),velrefs(:,k),p,mode);
    if mod(k-1,sub)==0,weights(:,(k-1)/sub+1)=v(67:84);end
    v=q235.final_plant(v,t(k),refs(:,k),velrefs(:,k),noise(:,k),s);
    if v(62),break;end
    full(:,k+1)=v;
    if mod(k,sub)==0,trace(:,k/sub+1)=pick(v);end
end
rmse=sqrt(v(65)/max(v(66),1));if v(62),rmse=Inf;end
o=struct('full',full,'trace',trace,'weights',weights,'x',full(1:12,:),'ref',refs,'t',t,'g',full(47:52,:),'eta',full(17:20,:),'rmse',rmse,'failed',logical(v(62)),'ground',logical(v(63)),'strictFailed',logical(v(62)||v(63)||~isfinite(rmse)),'minZ',v(64),'last',v);
end
function z=pick(v)
z=v([1:20 47:52 61:63]);
end
