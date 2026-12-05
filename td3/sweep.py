"""Sequential GPU sweep; each run has independent checkpoint and shared validation."""
import argparse, json, subprocess, sys, hashlib
from pathlib import Path

PRESETS = {'base': {}, 'slow_actor': {'actor_lr': 0.0001}, 'wide': {'width': 256}, 'low_noise': {'exploration_noise': 0.1}}

def atomic(path, obj):
    tmp = path.with_suffix('.tmp'); tmp.write_text(json.dumps(obj, indent=2)); tmp.replace(path)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--profile', choices=['smoke','full'], default='smoke'); p.add_argument('--device',default='auto'); p.add_argument('--envs',type=int); p.add_argument('--steps',type=int); p.add_argument('--output',required=True); p.add_argument('--resume',action='store_true'); a=p.parse_args()
    out=Path(a.output).resolve(); out.mkdir(parents=True,exist_ok=True)
    seeds=[2352026,2352027] if a.profile=='smoke' else [2352026,2352027,2352028]
    presets=['base'] if a.profile=='smoke' else list(PRESETS)
    jobs=[dict(name=f'{k}_{s}',seed=s,hp=PRESETS[k]) for k in presets for s in seeds]
    spec=dict(profile=a.profile,device=a.device,envs=a.envs or (4 if a.profile=='smoke' else 64),steps=a.steps or (240 if a.profile=='smoke' else 1500000),jobs=jobs,trainer_sha256=hashlib.sha256(Path(__file__).with_name('train.py').read_bytes()).hexdigest())
    manifest=out/'manifest.json'
    if manifest.exists():
        if not a.resume or json.loads(manifest.read_text())!=spec: raise RuntimeError('Existing sweep: use --resume with identical configuration')
    else: atomic(manifest,spec)
    status={}; digest=None
    for j in jobs:
        folder=out/j['name']; folder.mkdir(exist_ok=True); done=folder/'completed.json'
        if not done.exists():
            cmd=[sys.executable,str(Path(__file__).with_name('train.py')),'--profile',a.profile,'--device',a.device,'--envs',str(spec['envs']),'--steps',str(spec['steps']),'--seed',str(j['seed']),'--output',str(folder),'--selection-only']
            for k,v in j['hp'].items(): cmd.extend(['--'+k.replace('_','-'),str(v)])
            if (folder/'checkpoint.pt').exists(): cmd.append('--resume')
            print('Running',j['name'],flush=True)
            with (folder/'run.log').open('a') as log: subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
        result=json.loads((folder/'selection_summary.json').read_text())
        if result['holdout_evaluated'] or result['transitions']<spec['steps'] or result['run_seed']!=j['seed'] or not (folder/'actor.json').exists(): raise RuntimeError('Invalid result')
        if digest is None: digest=result['validation_sha256']
        if digest!=result['validation_sha256']: raise RuntimeError('Validation mismatch')
        atomic(done,{'complete':True}); status[j['name']]=result; atomic(out/'progress.json',status)
    print(f'Completed {len(status)}/{len(jobs)}; holdout untouched',flush=True)
if __name__=='__main__': main()
