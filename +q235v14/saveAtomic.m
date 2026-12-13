function saveAtomic(path,values)
% MAT checkpoint written fully before replacing the previous checkpoint.
tmp=[path '.tmp.mat'];save(tmp,'-struct','values','-v7.3');movefile(tmp,path,'f');
end
