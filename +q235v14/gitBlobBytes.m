function s=gitBlobBytes(bytes)
bytes=uint8(bytes(:));head=uint8([sprintf('blob %d',numel(bytes)) char(0)]);
h=java.security.MessageDigest.getInstance('SHA-1');h.update(typecast([head(:);bytes],'int8'));
s=lower(reshape(dec2hex(typecast(h.digest(),'uint8'),2).',1,[]));
end
