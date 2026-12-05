function v=final_init(s,p)
% Explicit state: plant, estimator, integrators, gains, flags, metrics, mixer.
c=q235.config();v=zeros(85,1,'single');v(3)=1;v(13:16)=single(s(5))*single(c.g)/4;v(17:24)=1;v(25:40)=single(c.P0(:));v(47:52)=1;v(64)=1;
z=[reshape(p(1:12),6,2),zeros(6,1,'single')];z=exp(z-max(z,[],2));w=z./sum(z,2);v(67:84)=reshape(w.',[],1);
end
