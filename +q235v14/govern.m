function [r,rv,scale]=govern(r,rv,x,eta,P,m,c,em)
% Capacity-aware heuristic reference governor; NOT a formal invariant-set guarantee.
% Only modifies horizontal reference; metrics always use original command.
scale=1;if em,return;end
lo=q235v14.clip(eta-c.uncertaintyK*sqrt(max(P,0)),0,1);
if all(eta==1),return;end
collective=c.fmax*sum(lo);level=2*c.fmax*(min(lo([1 4]))+min(lo([2 3])));
capacity=min(collective,level);scale=q235v14.clip((capacity-m*9.81)/(c.governorReserve*m*9.81),0,1);
r(1:2)=x(1:2)+scale*(r(1:2)-x(1:2));rv(1:2)=scale*rv(1:2);
end
