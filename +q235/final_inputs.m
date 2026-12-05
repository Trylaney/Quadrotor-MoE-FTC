function [s,u,v0,r,rv]=final_inputs(b,i)
s=b.bank(i,:);r=reshape(b.ref(:,s(4),:),3,481);rv=reshape(b.vel(:,s(4),:),3,481);u=[(0:479)'*.025,(0:479)',double(b.t(1:480)).',double(r(:,1:480)).',double(rv(:,1:480)).',double(b.noise(:,:,i)).'];v0=double(q235.final_init(s,b.p));
end
