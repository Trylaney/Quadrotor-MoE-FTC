function q235_v11_ftc_preflight(root)
% Local arithmetic and frozen-weight load smoke test, before model compilation.
if nargin<1,root=fileparts(mfilename('fullpath'));end
p=q235.final_load(fullfile(root,'runs','diagnostics','final235'));c=q235.config();s=zeros(8,1);s(5)=2.27534;v=q235.final_init(s,p);
L=c.arm/sqrt(2);ky=.02369403;B=[1 1 1 1;L -L L -L;-L -L L L;-ky ky ky -ky];w=[s(5)*c.g;0;0;0];
for eta={[1;1;1;1],[.9;1;1;1],[0;1;1;1]}
 e=eta{1};cmd=q235_v11_vendor_allocate(w,e,B,s(5),7,min(e)<=.43);assert(all(isfinite(cmd)&cmd>=0&cmd<=7+1e-8),'Invalid allocation.');
 if all(e>=.9),assert(norm(B*(cmd.*e)-w)<1e-5,'Feasible hover allocation not reproduced.');end
end
v(17)=.9;v(21)=.9;
for mode=1:3
 u=q235.final_schedule(v,4,[0;0;1],[0;0;0],p,mode);assert(all(isfinite(u))&&all(u(47:52)>0),'Policy inference invalid.');
end
fprintf('Preflight: allocation and frozen policy arithmetic passed (not a closed-loop validation).\n');
end
