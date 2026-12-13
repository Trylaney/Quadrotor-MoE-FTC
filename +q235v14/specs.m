function [o,a]=specs()
o=rlNumericSpec([33 1],'LowerLimit',-5*ones(33,1),'UpperLimit',5*ones(33,1));o.Name='observation';
a=rlNumericSpec([6 1],'LowerLimit',-ones(6,1),'UpperLimit',ones(6,1));a.Name='gain_action';
end
