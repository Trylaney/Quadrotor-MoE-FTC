function v=final_schedule(v,k,r,rv,p,mode)
% k is zero-based integration step; mode 0 fixed, 1 old, 2 new, 3 fusion.
% Each channel mixes three gain multipliers with separate normalized weights.
v=single(v(:));p=single(p(:));r=single(r(:));rv=single(rv(:));
if mod(k,4)~=0 || v(62)~=0,return;end
x=v(1:12);f=v(13:16);eta=v(17:20);ip=v(41:43);ia=v(44:46);g=v(47:52);d=max(0,min(1,1-min(eta)));sc=single(.72)*min(1,max(0,(d-single(.045))/single(.28)));
e=r-x(1:3);ev=rv-x(4:6);z=max(-5,min(5,[e/2;ev/2;x(7:9);x(10:12)/5;ip/2;ia/single(.5);eta-1;f/7;g-1;single(k/480)]));
[a,j]=infer(p,31,z);[b,~]=infer(p,j,z);a=max(-1,min(1,a));b=max(-1,min(1,b));
if mode==0,act=zeros(6,1,'single');elseif mode==1,act=a;elseif mode==2,act=b;
elseif mode==3
    reserve=1-((sum(eta*7)*max(0,cos(x(7)))*max(0,cos(x(8)))/single(1.2*9.81)-1)/single(28/(1.2*9.81)-1));
    feat=[d;abs(d-v(85))/single(.2);norm(e)/2;norm(ev)/3;max(abs(x(7:8)))/single(1.15);norm(x(10:11))/5;max(f)/7;reserve;mean(abs(a-b))/2];feat=max(0,min(1,feat));feat(isnan(feat))=0;
    bias=reshape(p(1:12),6,2);coef=reshape(p(13:30),9,2);logits=[bias+feat.'*coef,zeros(6,1,'single')];q=exp(logits-max(logits,[],2));target=q./sum(q,2);
    w=single(.65)*reshape(v(67:84),3,6).'+single(.35)*target;v(67:84)=reshape(w.',[],1);v(85)=d;
    mult=w(:,1).*exp(sc*a)+w(:,2).*exp(sc*b)+w(:,3);
    if sc>single(1e-7),act=log(max(single(1e-8),mult))/sc;else,act=zeros(6,1,'single');end
else,error('Unknown control mode');end
v(47:52)=exp(sc*max(-1,min(1,act)));
end
function [z,j]=infer(p,j,z)
for k=1:3
    n=double(p(j));m=double(p(j+1));j=j+2;W=reshape(p(j:j+n*m-1),n,m);j=j+n*m;b=p(j:j+n-1);j=j+n;z=W*z+b;
    if k<3,z=max(0,z);else,z=tanh(z);end
end
end
