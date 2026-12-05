function [cmd,sat]=q235_v13_allocate(w,eta,B,m,fmax,degraded)
% Bounded weighted least squares over all 81 active sets; physical thrust z.
% Use common allocator in fixed/TD3/MoE arms. Do not relax motor limits.
persistent maps key
eta=max(0,min(1,double(eta(:))));upper=fmax*eta;w=double(w(:));
D=diag(1./[1.8*9.81;2*abs(B(2,1))*fmax;2*abs(B(3,1))*fmax;2*abs(B(4,1))*fmax]);
% Give roll/pitch priority relative to yaw; degraded mode relinquishes yaw.
D(1,1)=3*D(1,1);D(2,2)=4*D(2,2);D(3,3)=4*D(3,3);D(4,4)=.8*D(4,4);if degraded,D(4,4)=.06/.8*D(4,4);end
A=D*B;newkey=[A(:);D(:)];
if isempty(key)||~isequal(key,newkey)
 maps=zeros(4,8,81);
 for code=0:80
  st=mod(floor(code./3.^(0:3)),3);fr=find(st==0);hi=find(st==2);M=zeros(4,8);
  for j=hi(:).',M(j,4+j)=1;end
  if ~isempty(fr),P=pinv(A(:,fr));M(fr,1:4)=P*D;M(fr,4+hi)=-P*A(:,hi);end
  maps(:,:,code+1)=M;
 end
 maps=reshape(permute(maps,[1 3 2]),[],8);key=newkey;
end
Z=reshape(maps*[w;upper],4,[]);valid=all(Z>=-1e-7&Z<=upper+1e-7,1);Z=max(0,min(upper,Z));cost=sum((D*(B*Z-w)).^2,1);cost(~valid)=Inf;
% Small nonzero yaw weight provides a unique bounded solution and limited damping.
[~,j]=min(cost);
assert(any(valid),'No feasible allocation face');z=Z(:,j);cmd=zeros(4,1);live=eta>1e-5;cmd(live)=min(fmax,z(live)./eta(live));sat=any(cmd>=fmax-1e-6)||norm(D*(B*z-w))>1e-3;
end
