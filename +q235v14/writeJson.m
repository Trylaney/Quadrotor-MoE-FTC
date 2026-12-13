function writeJson(path,obj)
f=fopen([path '.tmp'],'w','n','UTF-8');assert(f>=0);fprintf(f,'%s\n',jsonencode(obj,'PrettyPrint',true));fclose(f);movefile([path '.tmp'],path,'f');
end
