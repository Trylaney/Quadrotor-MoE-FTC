function out=newRun(root,tag)
p=fullfile(root,'runs','v16');if ~isfolder(p),mkdir(p);end
[~,name]=fileparts(tempname(p));out=fullfile(p,[char(tag) '_' char(datetime('now','Format','yyyyMMdd_HHmmss')) '_' name]);
assert(~isfolder(out),'Output already exists');mkdir(out);
end
