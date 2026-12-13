function T=simEvaluate(vendor,out,bank,modes,c)
if ~isfolder(out),mkdir(out);end
R=struct([]);total=height(bank)*numel(modes);done=0;
for i=1:height(bank)
 for mode=modes
  done=done+1;fprintf('Simscape %d/%d | case %d | mode %d | loss %.0f%%\n',done,total,i,mode,100*bank.loss(i));
  r=q235v14.simCase(vendor,out,bank(i,:),mode,c);if isempty(R),R=r;else,R(end+1)=r;end
  T=struct2table(R);writetable(T,fullfile(out,'results.csv'));
 end
end
end
