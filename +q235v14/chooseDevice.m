function device=chooseDevice(device)
device=char(device);assert(ismember(device,{'auto','cpu','gpu'}));
if strcmp(device,'auto'),device='cpu';try,if canUseGPU,device='gpu';end,catch,end,end
if strcmp(device,'gpu'),assert(canUseGPU,'No supported CUDA GPU / Parallel Computing Toolbox. Use cpu.');end
end
