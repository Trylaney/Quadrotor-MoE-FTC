function out=main(command,varargin)
% One entry point: audited results, probe checks, diagnostic replays, training.
root=fileparts(mfilename('fullpath'));addpath(root,'-begin');out=[];
if nargin<1||isempty(command),command='view';end
switch lower(char(command))
 case 'view'
  q235_mw_view();
 case 'check'
  out=q235_mw_check();
  if ~isempty(varargin),base=q235_upgrade_setup(varargin{1});q235_upgrade_test(base);end
 case 'smoke'
  v=[];b=[];if numel(varargin)>=1,v=varargin{1};end
  if numel(varargin)>=2,b=varargin{2};end
  [~,out]=q235_mw_replay(v,'development',2,[1 4],b);
 case 'replay'
  assert(numel(varargin)>=3,'Use main(''replay'',vendorRoot,scenario,mode[,baselineRoot])');
  b=[];if numel(varargin)>=4,b=varargin{4};end
  [~,out]=q235_mw_replay(varargin{1},'holdout',varargin{2},varargin{3},b);
 case 'train'
  out=q235_upgrade_train(varargin{:});
 case 'validate'
  out=q235_upgrade_validate(varargin{:});
 otherwise
  error('Use main, main(''check''), main(''smoke'',...), main(''replay'',...), main(''train'',...) or main(''validate'',...).');
end
end
