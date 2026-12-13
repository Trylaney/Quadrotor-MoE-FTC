function actor=loadActor(path)
persistent paths actors stamps
if isempty(paths),paths={};actors={};stamps={};end
assert(isfile(path),'Trained agent missing: %s',path);d=dir(path);stamp=[d.datenum,d.bytes];idx=find(strcmp(paths,path),1);
if isempty(idx)||~isequal(stamps{idx},stamp)
 info=whos('-file',path); names={info.name};
 if ismember('actor',names)
  p=load(path,'actor');actor=p.actor;
 elseif ismember('agent',names)
  p=load(path,'agent');actor=getActor(p.agent);
 else,error('Expected a saved deterministic actor or TD3 agent: %s',path);end
 actor.UseDevice='cpu';
 if isempty(idx),idx=numel(paths)+1;end;paths{idx}=path;actors{idx}=actor;stamps{idx}=stamp;
else,actor=actors{idx};end
end
