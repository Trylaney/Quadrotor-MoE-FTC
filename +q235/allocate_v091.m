function cmd=allocate_v091(w,eta,degraded,c)
% Strict v084 face enumeration, with nominal-mass weighting and FP32
% tolerances. No optimization toolbox or Python required.
persistent B D BI maps
if isempty(maps)
    a=.19/sqrt(2); Bd=[1 1 1 1;a a -a -a;-a a a -a;.018 -.018 .018 -.018];
    dd=1./[1.2*9.81;2*a*7;2*a*7;2*.018*7];
    B=single(Bd); D=single(dd); BI=single(inv(Bd)); maps=cell(2,1);
    for group=1:2
        dim=5-group; A=dd(1:dim).*Bd(1:dim,:); M=zeros(4,8,82-group);
        for code=group-1:80
            st=mod(floor(code./(3.^(0:3))),3); fr=find(st==0); hi=find(st==2); L=zeros(4,8);
            for h=hi(:).', L(h,4+h)=1; end
            if ~isempty(fr)
                invA=pinv(A(:,fr)); L(fr,1:dim)=invA.*dd(1:dim).';
                if ~isempty(hi), L(fr,4+hi)=-invA*A(:,hi); end
            end
            M(:,:,code+2-group)=L;
        end
        maps{group}=single(reshape(permute(M,[1 3 2]),[],8));
    end
end
w=single(w(:)); eta=single(eta(:)); upper=min(1,max(0,eta))*single(c.fmax); z0=BI*w;
if ~degraded && min(eta)>=single(.955), cmd=min(single(c.fmax),max(0,z0)); return; end
if ~degraded && all(z0>=0 & z0<=upper), z=z0;
else
    group=1+double(degraded); Z=reshape(maps{group}*[w;upper],4,[]);
    valid=all(Z>=single(-3e-6) & Z<=upper+single(3e-6),1);
    Z=max(0,min(upper,Z)); residual=(B*Z-w).*D;
    if ~degraded
        cost=sum(residual.^2,1); cost(~valid)=Inf; [~,j]=min(cost); z=Z(:,j);
    else
        cost=sum(residual(1:3,:).^2,1); cost(~valid)=Inf;
        near=find(valid & cost<=min(cost)+single(2e-8)); assert(~isempty(near),'No allocation face');
        yaw=B(4,:)*Z(:,near); [lo,il]=min(yaw); [hi,ih]=max(yaw);
        if lo<0 && hi>0, z=(hi*Z(:,near(il))-lo*Z(:,near(ih)))/max(hi-lo,single(1e-15));
        else, [~,j]=min(abs(yaw)); z=Z(:,near(j)); end
    end
end
cmd=zeros(4,1,'single'); live=eta>0; cmd(live)=min(single(c.fmax),max(0,z(live)./max(eta(live),single(1e-15))));
end
