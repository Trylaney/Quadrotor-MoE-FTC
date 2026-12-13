function a=auditTrace(R,loss,rotor)
% Independent stricter descent proxy, NOT evidence of physical ground contact.
% Thresholds intentionally frozen in this version. Preserve legacy results.
a=struct('faultTime',NaN,'firstNearTime',NaN,'preMinZ',NaN,'crossSpeed',NaN, ...
 'crossVerticalSpeed',NaN,'endFailedThrust',NaN,'endSpeed',NaN,'pass',false,'reason',"unclassified");
need={'time_s','pz','vx','vy','vz','roll','pitch','fault_nominal_loss'};
assert(all(ismember(need,R.Properties.VariableNames)),'Missing audit channels');
t=R.time_s;z=R.pz;v=R{:,{'vx','vy','vz'}};rp=abs(R{:,{'roll','pitch'}});nom=R.fault_nominal_loss;
if numel(t)<2||any(diff(t)<0)||~all(isfinite([t,z,v,rp,nom]),'all'),a.reason="invalid_trace";return;end
k0=find(nom>0,1);if isempty(k0)||loss<=0,a.reason="no_fault";return;end
a.faultTime=t(k0);knear=find((1:numel(t))'>=k0 & z<=.22,1);if ~isempty(knear),a.firstNearTime=t(knear);end
p=find((1:numel(t))'<k0 & t>=t(k0)-.5);a.endSpeed=norm(v(end,:));
fname=sprintf('prop%d_thrust',rotor);if ismember(fname,R.Properties.VariableNames),ft=R.(fname);a.endFailedThrust=ft(end);end
if isempty(p)||t(p(1))>t(k0)-.45,a.reason="insufficient_prefault_history";return;end
a.preMinZ=min(z(p));
if a.preMinZ<.32||z(k0)<.32,a.reason="not_airborne_at_fault";return;end
if any(abs(nom(k0:end)-loss)>1e-6),a.reason="fault_not_sustained";return;end
k=find((1:numel(t)-1)'>=k0 & t(2:end)>t(1:end-1) & z(1:end-1)>.22 & z(2:end)<=.22,1);
if isempty(k),a.reason="no_postfault_downward_crossing";return;end
k=k+1;a.firstNearTime=t(k);a.crossSpeed=norm(v(k,1:2));a.crossVerticalSpeed=v(k,3);
if t(k)<=t(k0)||v(k,3)>0.05||abs(v(k,3))>.5||a.crossSpeed>.5||max(rp(k,:))>.25||max(rp(k0:k,:),[],'all')>.5
 a.reason="crossing_limits_failed";return
end
last=t>=t(end)-.5;
if t(end)-t(k)<.5||any(z(last)>.22)||any(vecnorm(v(last,:),2,2)>.2)||any(rp(last,:)>.25,'all')
 a.reason="terminal_dwell_failed";return
end
a.pass=true;a.reason="descent_proxy_pass_no_contact_verified";
end
