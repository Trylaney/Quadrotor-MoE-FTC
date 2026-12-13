function s=gitBlob(path)
f=fopen(path,'rb');assert(f>=0);c=onCleanup(@()fclose(f)); %#ok<NASGU>
s=q235v14.gitBlobBytes(fread(f,Inf,'*uint8'));
end
