function [net,raw]=readActor(path)
raw=jsondecode(fileread(path));assert(raw.obs==33&&raw.act==6&&numel(raw.layers)==3,'Unsupported actor format');
w1=single(raw.layers(1).weight);w2=single(raw.layers(2).weight);w3=single(raw.layers(3).weight);
assert(size(w1,2)==33&&size(w2,2)==size(w1,1)&&size(w3,2)==size(w2,1)&&size(w3,1)==6);
l1=fullyConnectedLayer(size(w1,1),'Name','fc1');l1.Weights=w1;l1.Bias=single(raw.layers(1).bias(:));
l2=fullyConnectedLayer(size(w2,1),'Name','fc2');l2.Weights=w2;l2.Bias=single(raw.layers(2).bias(:));
l3=fullyConnectedLayer(6,'Name','fc3');l3.Weights=w3;l3.Bias=single(raw.layers(3).bias(:));
net=dlnetwork([featureInputLayer(33,'Normalization','none','Name','obs');l1;reluLayer('Name','relu1');l2;reluLayer('Name','relu2');l3;tanhLayer('Name','act')]);
end
