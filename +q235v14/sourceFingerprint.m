function s=sourceFingerprint()
root=fileparts(fileparts(mfilename('fullpath')));d=dir(fullfile(root,'+q235v14','*.m'));[~,i]=sort({d.name});d=d(i);s='';
for k=1:numel(d),s=[s d(k).name ':' q235v14.sha256(fullfile(d(k).folder,d(k).name)) ';'];end %#ok<AGROW>
end
