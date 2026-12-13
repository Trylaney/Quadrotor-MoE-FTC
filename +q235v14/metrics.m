function m=metrics(s)
track=sqrt(s.trackse/max(1,s.trackn));tail=sqrt(s.tailse/max(1,s.tailn));rm=sqrt(s.faultse/max(1,s.faultn));
good=~s.bad&&~s.landed&&s.k>=s.c.decisions*s.c.sub&&s.maxTilt<=.35&&s.minZ>=.2&&track<=.25&&tail<=.2&&norm(s.x(4:6))<=.2;
m=struct('tracking',good,'landing',s.landed,'failure',s.bad,'faultRMSE',rm,'trackingRMSE',track,'tailRMSE',tail,'maxTilt',s.maxTilt,'minZ',s.minZ);
end
