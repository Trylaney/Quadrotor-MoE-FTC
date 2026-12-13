function y=actorReference(raw,z)
y=double(z);for j=1:3,y=double(raw.layers(j).weight)*y+double(raw.layers(j).bias(:));if j<3,y=max(0,y);else,y=tanh(y);end,end
end
