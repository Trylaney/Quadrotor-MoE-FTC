function base = q235_upgrade_setup(source)
% Download the immutable public V13 baseline or use an existing local checkout.
% Never writes into the supplied checkout. Uses shipped Simscape integration.
root=fileparts(mfilename('fullpath')); addpath(root,'-begin');
pin='c32eef724cd95f03a3595e92295094c992878b21';
if nargin<1,source=[];end
if isempty(source)
 p=fullfile(root,'baseline_path.mat');
 if isfile(p), t=load(p,'base'); if isfield(t,'base')&&isfolder(t.base),source=t.base;end;end
 if isempty(source)
  source=fullfile(root,'baseline_v13');
  if ~isfolder(source)
   tmp=tempname;mkdir(tmp); cleanup=onCleanup(@()rmdir(tmp,'s')); %#ok<NASGU>
   z=fullfile(tmp,'base.zip');
   fprintf('Downloading pinned V13 source and assets from GitHub...\n');
   websave(z,['https://codeload.github.com/Trylaney/Quadrotor-MoE-FTC/zip/' pin],weboptions('Timeout',180));
   unzip(z,tmp); d=dir(fullfile(tmp,'Quadrotor-MoE-FTC-*'));assert(numel(d)==1&&d.isdir,'Unexpected archive structure');
   movefile(fullfile(d.folder,d.name),source);
  end
 end
end
assert(isfolder(source),'Baseline folder does not exist. Pass your extracted V13 repository path.');
[ok,info]=fileattrib(source);assert(ok);base=info.Name;
req={'q235_v13_case.m','q235_v13_sfun.m','q235_v13_allocate.m','q235_v13_reference.m','q235_v13_pack.m','+q235/config.m','td3/v13_calibration.json','results/training/TRAIN_COMPLETE.json','results/training/matlab_inference_probe.json','results/training/expert0/actor.json','results/training/expert1/actor.json','runs/diagnostics/final235/actor_v05.json','runs/diagnostics/v11_vendor/vendor_interface.csv'};
for i=1:numel(req),assert(isfile(fullfile(base,req{i})), 'Missing baseline asset: %s',req{i});end
% Guard exact patch points and original assets. Git blob SHA-1 from repository.
checks={'q235_v13_case.m','5be4268c64871a796d14954ccfd01fecc71e0c1b'; 'q235_v13_sfun.m','12097869b8fa9226db4174bee91338eddaf3c2aa'; 'q235_v13_allocate.m','b3f6d5d5bb8fc5beda709bff8297870e856ae72e'};
for i=1:size(checks,1)
 p=fullfile(base,checks{i,1}); sha=q235v14.gitBlob(p);
 if ~strcmp(sha,checks{i,2})
  % Windows checkouts may use CRLF. Normalize only the line endings for text hashes.
  f=fileread(p); f=strrep(f,sprintf('\r\n'),sprintf('\n'));
  sha=q235v14.gitBlobBytes(unicode2native(f,'UTF-8'));
 end
 assert(strcmp(sha,checks{i,2}),'Baseline does not match reviewed V13: %s. Use the pinned archive.',checks{i,1});
end
addpath(base,'-end');addpath(root,'-begin');
% The reviewed integration is shipped, with a metrics-only correction.
% Do not regenerate it from V13 (would discard the correction).
save(fullfile(root,'baseline_path.mat'),'base','pin');
end
