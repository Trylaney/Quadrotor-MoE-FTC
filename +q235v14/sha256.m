function s=sha256(path)
f=fopen(path,'rb');assert(f>=0,'Cannot read %s',path);c=onCleanup(@()fclose(f)); %#ok<NASGU>
h=java.security.MessageDigest.getInstance('SHA-256');
while ~feof(f),v=fread(f,1048576,'*uint8');h.update(typecast(v,'int8'));end
s=lower(reshape(dec2hex(typecast(h.digest(),'uint8'),2).',1,[]));
end
