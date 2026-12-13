function a=probe(actor,z)
a=zeros(6,size(z,2));for i=1:size(z,2),out=getAction(actor,{double(z(:,i))});a(:,i)=double(gatherIfNeeded(out{1}(:)));end
end
function v=gatherIfNeeded(v)
if isa(v,'gpuArray'),v=gather(v);end
end
