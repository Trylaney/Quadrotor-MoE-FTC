function [r,rv]=q235_v13_reference(t,r0,cfg)
% Same smooth reference family; independent held-out displacement.
u=max(0,min(1,(t-cfg.maneuverStart)/cfg.maneuverDuration));
s=10*u^3-15*u^4+6*u^5; sd=(30*u^2-60*u^3+30*u^4)/cfg.maneuverDuration;
r=r0(:)+cfg.delta(:)*s;rv=cfg.delta(:)*sd;
end
