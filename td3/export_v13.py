"""Export a portable MATLAB simulation product from completed experiment results.
Full-resolution variable-step logs are archived separately; exported CSVs are
downsampled for visualization. Evaluation metrics use the source logs.
The official vendor model is obtained separately."""
import argparse, csv, hashlib, json, math, os, shutil, tempfile, zipfile
from pathlib import Path
from collections import defaultdict
ROOT=Path(__file__).resolve().parents[1]
LABEL={0:'Uncompensated PID',1:'Compensated PID',2:'Transferred TD3 A',3:'Transferred TD3 B',4:'Transferred MoE',5:'Frozen legacy MoE comparator'}
def b(x):return str(x).lower() in ('1','true','yes')
def f(x):
    try:
        v=float(x)
        return v if math.isfinite(v) else None
    except (ValueError,TypeError):return None
def read(p):
    with open(p,encoding='utf-8-sig',newline='') as h:return list(csv.DictReader(h))
def dump(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as r:
        for chunk in iter(lambda:r.read(2**20),b''):h.update(chunk)
    return h.hexdigest()
def summary(rows):
    groups=defaultdict(list)
    for r in rows:groups[(float(r['payload_kg']),int(r['mode']),float(r['loss']))].append(r)
    ans=[]
    for (payload,mode,loss),rr in sorted(groups.items()):
        rm=[f(r['post_fault_rmse']) for r in rr if b(r['valid'])]
        rm=[v for v in rm if v is not None]
        ans.append(dict(payload_kg=payload,mode=mode,controller=LABEL[mode],loss=loss,scheduled=len(rr),completed=sum(b(r['completed']) for r in rr),valid=sum(b(r['valid']) for r in rr),tracking=sum(b(r['strict_pass']) for r in rr),landing=sum(b(r['landing_pass']) for r in rr),rated_power=sum(b(r['power_pass']) for r in rr),qualified_tracking=sum(b(r['qualified_tracking']) for r in rr),qualified_landing=sum(b(r['qualified_landing']) for r in rr),mean_fault_rmse_m=(sum(rm)/len(rm) if rm else None)))
    return ans
def downsample(src,dst):
    cols=['time_s','px','py','pz','vx','vy','vz','roll','pitch','yaw','ref_x','ref_y','ref_z','eta1','eta2','eta3','eta4','gain1','gain2','gain3','gain4','gain5','gain6']
    dst.parent.mkdir(parents=True,exist_ok=True)
    with src.open(encoding='utf-8-sig',newline='') as h,dst.open('w',encoding='utf-8',newline='') as o:
        rd=csv.DictReader(h);assert all(k in rd.fieldnames for k in cols);wr=csv.DictWriter(o,fieldnames=cols,extrasaction='ignore');wr.writeheader()
        last=-1e9;row=None
        for row in rd:
            t=float(row['time_s'])
            if t>=last+.025:
                wr.writerow(row);last=t
        if row and float(row['time_s'])>last:wr.writerow(row)
def copy(src,dst):
    dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
def publication_report(tr, sel, rows, dev, arms):
    lines = [
        '# Reinforcement Learning-Based Fault-Tolerant Control of a Quadrotor — Technical Report',
        '', '## 1. Research overview', '',
        'This project investigates reinforcement learning-based adaptive control for quadrotors experiencing rotor thrust loss. GPU-parallel training, pretrained policy transfer and dynamics parameter randomization are used to improve adaptation across physical parameters and fault conditions. Independent validation uses the official Simscape multibody model, with comparisons against compensated PID and legacy reinforcement learning policies. The deployment strategy is selected on development data and frozen before independent testing.',
        '', '## 2. Training and experimental scale', '',
        '| Metric | Value |', '|---|---:|',
        f"| Scheduled GPU decisions | {tr['scheduled']:,} |",
        f"| Active replay transitions | {tr['valid']:,} |",
        f"| Optimizer updates | {tr['updates']:,} |",
        f"| Expert A selected wave | {tr['experts'][0]['selected_wave']} |",
        f"| Expert B selected wave | {tr['experts'][1]['selected_wave']} |",
        f"| Simscape development cases | {len(dev)} |",
        f"| Scheduled independent cases | {len(rows)} |",
        f"| Completed independent cases | {sum(b(r['completed']) for r in rows)} |",
        f"| Valid independent cases | {sum(b(r['valid']) for r in rows)} |",
        f"| Final deployment | {LABEL[sel['deployed_mode']]} |",
        '', 'Wave 0 denotes the original weights.',
        '', '## 3. Independent validation results', '',
        '| Payload (kg) | Controller | Scheduled | Valid | Tracking | Landing | Tracking and rated power | Landing and rated power |',
        '|---:|---|---:|---:|---:|---:|---:|---:|']
    for payload in (1., .05):
        for m in arms:
            u = [r for r in rows if float(r['payload_kg']) == payload and int(r['mode']) == m]
            lines.append(f"| {payload:g} | {LABEL[m]} | {len(u)} | {sum(b(r['valid']) for r in u)} | {sum(b(r['strict_pass']) for r in u)} | {sum(b(r['landing_pass']) for r in u)} | {sum(b(r['qualified_tracking']) for r in u)} | {sum(b(r['qualified_landing']) for r in u)} |")
    valid = sum(b(r['valid']) for r in rows)
    land = sum(b(r['landing_pass']) for r in rows)
    lines += ['', f'{valid} of {len(rows)} independent cases were valid; {land} met the controlled-landing criterion.', '',
              '### Combined strict tracking results', '', '| Controller | Passed / scheduled | Pass rate |', '|---|---:|---:|']
    scores = {}
    for m in arms:
        u = [r for r in rows if int(r['mode']) == m]
        if u:
            scores[m] = (sum(b(r['strict_pass']) for r in u), len(u))
    for m, (n, total) in sorted(scores.items(), key=lambda x: -x[1][0]/x[1][1]):
        lines.append(f'| {LABEL[m]} | {n}/{total} | {100*n/total:.2f}% |')
    best_rate = max(n/total for n, total in scores.values())
    winners = [LABEL[m] for m, (n, total) in scores.items() if n/total == best_rate]
    lines += ['', f"The highest independent strict tracking pass rate was {100*best_rate:.2f}%, achieved by {', '.join(winners)}."]
    deployed = sel['deployed_mode']
    if deployed in scores and 1 in scores:
        n, total = scores[deployed]; pn, pt = scores[1]
        delta = 100*(n/total-pn/pt)
        lines.append(f'The selected deployment differed from compensated PID by {delta:+.2f} percentage points in strict tracking pass rate.')
    lines += ['', 'Tracking and controlled landing use separate criteria. Controlled landing is not equivalent to normal trajectory tracking. Invalid cases remain in the scheduled denominator; low trajectory error after a crash is not evidence of control success. Detailed fault-level statistics are in `results/holdout_summary.csv`.',
        '', '## 4. Reinforcement learning and control methods', '',
        'Two pretrained TD3 actors were fine-tuned in a GPU surrogate with randomized payload, inertia, damping, motor response, fault time, rotor and reference displacement. Four baseline gain sets and six fusion schedules were screened on the surrogate development set only.',
        'The control system uses a common calibrated mixer, bounded control allocation and degraded-mode yaw damping. Simscape development cases compare fixed-parameter control, transferred experts, transferred fusion and frozen legacy fusion. Model selection uses development performance and includes the initial network checkpoints as candidates.',
        f"The learned candidate selected on development was {LABEL[sel['learned_mode']]}. The final deployment was {LABEL[deployed]}, with parameters frozen before independent testing.",
        '', '## 5. Physical modeling and calibration', '',
        'Mass and thrust coefficient were obtained from existing simulation logs. Effective roll/pitch inertia and damping were approximated using variable-step trajectories. Yaw inertia was not reliably identifiable and was randomized during training. The 8.288 N per-rotor thrust cap is an estimated power-constrained command bound, not a measured hardware limit. See `docs/V13_CALIBRATION.md` for details.',
        '', '## 6. Study limitations', '',
        'The surrogate differs from Simscape in contact dynamics, propulsion, full multibody dynamics and timing. Training performance in the surrogate therefore cannot be equated directly with independent Simscape performance.',
        'Full rotor loss may make level hover impossible, and sustained flight or controlled landing under severe faults remains subject to physical constraints.',
        'Faults in the official simulation model are implemented as idealized command attenuation with simulated thrust feedback. No real flight or safety certification was performed, and the results do not constitute a guarantee of general stability or real-flight safety.',
        'Historical v1.2 experiments are retained separately as development evidence and are not pooled with the v1.3 independent results. Exported visualization trajectories are downsampled. Metrics are calculated from full-resolution variable-step source logs, archived separately and referenced by hashes.',
        '', '## 7. Reproducibility', '',
        'Open the project directory in MATLAB R2025b and run `main` to launch the saved-result viewer. For live reproduction, select a stored scenario and load the separately obtained official Simscape project. See `README.md` for details. The product includes original training source, transfer-training scripts, model weights, controller configuration and independent validation results.']
    return '\n'.join(lines) + '\n'


def export(res):
    tr=json.loads((res/'training/TRAIN_COMPLETE.json').read_text());sel=json.loads((res/'selection_lock.json').read_text())
    assert not tr['spec']['smoke'] and tr['scheduled']==294912000,'Full training required'
    for i in range(2):
        assert sha(res/f'training/expert{i}/actor.json')==tr['experts'][i]['actor_sha'],'Actor hash mismatch'
    rows=read(res/'holdout.csv');dev=read(res/'development.csv');arms=sel['holdout_modes']
    if isinstance(arms,int):arms=[arms]
    assert len(rows)==42*len(arms) and len(dev)==30
    assert len({(r['scenario'],r['mode']) for r in rows})==len(rows)
    assert set(int(r['mode']) for r in rows)==set(arms)
    for mode in arms:
        assert len([r for r in rows if int(r['mode'])==mode])==42
    out=ROOT/'dist';out.mkdir(exist_ok=True);tmpzip=out/'Project235_v1.3_Product.tmp.zip';final=out/'Project235_v1.3_Product.zip'
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        p=Path(tmp)/'Project235_v1.3_Product';p.mkdir();rr=p/'results';rr.mkdir()
        for q in ROOT.glob('q235_v13_*.m'):copy(q,p/q.name)
        copy(ROOT/'q235_v11_ftc_preflight.m',p/'q235_v11_ftc_preflight.m')
        shutil.copytree(ROOT/'+q235',p/'+q235')
        for q in (ROOT/'td3').glob('*.py'):copy(q,p/'td3'/q.name)
        copy(ROOT/'td3/v13_calibration.json',p/'td3/v13_calibration.json')
        for name in ('LICENSE',):copy(ROOT/name,p/name)
        copy(ROOT/'docs/V13_CALIBRATION.md',p/'docs/V13_CALIBRATION.md')
        (p/'.gitignore').write_text('live_runs/\nruns/diagnostics/v13_final/\ndist/\n__pycache__/\n*.asv\nslprj/\n*.slxc\n',encoding='utf-8')
        for name in ('actor_v05.json','actor_v084.json','fusion.json','fixture.json'):
            copy(ROOT/'runs/diagnostics/final235'/name,p/'runs/diagnostics/final235'/name)
        copy(ROOT/'runs/diagnostics/v11_vendor/vendor_interface.csv',p/'runs/diagnostics/v11_vendor/vendor_interface.csv')
        for name in ('holdout.csv','development.csv','selection_lock.json','deployment_config.mat'):copy(res/name,rr/name)
        for name in ('TRAIN_COMPLETE.json','base_selection.json','fusion_selection.json','training_lock.json','matlab_inference_probe.json'):
            copy(res/'training'/name,rr/'training'/name)
        for i in range(2):
            for name in ('actor.json','completed.json','history.json'):
                copy(res/f'training/expert{i}'/name,rr/f'training/expert{i}'/name)
        # Preserve v1.2 aggregate evidence without including its multi-GB raw log set.
        for name in ('RESULTS.md','validation_summary.csv','validation_results.csv','calibration.csv','frozen_policy_selection.csv'):
            hist=ROOT/'runs/diagnostics/v12_evidence'/name
            if not hist.is_file():hist=ROOT/'results/historical_v12'/name
            copy(hist,rr/'historical_v12'/name)
        hashes=[]
        for r in rows+dev:
            rel=Path(r['trace'].replace('\\','/'));assert not rel.is_absolute() and '..' not in rel.parts
            src=res/rel
            if b(r['valid']):
                assert src.is_file(),'Missing valid raw trace'
                downsample(src,rr/rel);hashes.append(dict(raw_path=rel.as_posix(),raw_sha256=sha(src),raw_bytes=src.stat().st_size,viewer_trace=(rr/rel).relative_to(p).as_posix()))
            js=src.with_name(src.stem+'_summary.json')
            if js.is_file():copy(js,(rr/rel).with_name(js.name))
        dump(rr/'raw_trace_manifest.json',hashes)
        groups=summary(rows);dump(rr/'holdout_summary.json',groups)
        with (rr/'holdout_summary.csv').open('w',encoding='utf-8',newline='') as h:
            wr=csv.DictWriter(h,fieldnames=list(groups[0]));wr.writeheader();wr.writerows(groups)
        # SVG comparison chart uses actual aggregate counts, no plotting dependency.
        sv=['<svg xmlns="http://www.w3.org/2000/svg" width="950" height="540" viewBox="0 0 950 540"><rect width="950" height="540" fill="white"/><text x="35" y="35" font-size="22" fill="#162a42">Independent Simscape holdout — strict tracking passes</text>']
        colors=['#486b8a','#21968d','#b27742','#775e9f']
        for j,payload in enumerate((1.,.05)):
            y=85+220*j;sv.append(f'<text x="35" y="{y}" font-size="17">Payload {payload:g} kg — 21 cases per controller</text>')
            for k,m in enumerate(arms):
                u=[r for r in rows if float(r['payload_kg'])==payload and int(r['mode'])==m];n=sum(b(r['strict_pass']) for r in u);yy=y+20+36*k
                sv.append(f'<text x="35" y="{yy+19}" font-size="13">{LABEL[m]}</text><rect x="300" y="{yy}" width="540" height="25" fill="#e8edf2"/><rect x="300" y="{yy}" width="{540*n/21:.2f}" height="25" fill="{colors[k]}"/><text x="850" y="{yy+19}" font-size="14">{n}/21</text>')
        sv.append('</svg>');(rr/'holdout_pass_rates.svg').write_text(''.join(sv),encoding='utf-8')
        (p/'TECHNICAL_REPORT.md').write_text(publication_report(tr, sel, rows, dev, arms),encoding='utf-8')
        (p/'README.md').write_text('# Reinforcement Learning-Based Fault-Tolerant Control of a Quadrotor\n\n**MathWorks Challenge Project 235 · v1.3**\n\nThis project investigates reinforcement learning-based fault-tolerant control for quadrotors under varying payloads and rotor thrust losses. It combines pretrained TD3 policy transfer, mixture-of-experts strategies, dynamics parameter randomization and bounded control allocation. Modeling and validation use MATLAB, Simulink and Simscape; reinforcement learning uses a GPU-parallel environment.\n\n## Getting started\n\nOpen the project folder in MATLAB R2025b and run:\n\n```matlab\nmain\n```\n\nThe interactive application displays trajectories, attitude responses and controller performance from the independent tests. Live reproduction requires the separately obtained official Quadcopter-Drone-Model-Simscape v25.2.1.7 project and its Simscape dependencies.\n\nViewing saved results and performing MATLAB network inference require neither Python nor retraining.\n\n## Experimental results\n\nSee [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md) for experimental results, controller comparisons, calibration methods and study limitations. Full-resolution source logs and training checkpoints are archived separately.\n\nThis is a simulation research application, not a standalone executable or a real-flight control system.\n',encoding='utf-8')
        (p/'main.m').write_text('function main\nq235_v13_product;\nend\n',encoding='utf-8')
        (p/'AI_DISCLOSURE.md').write_text('# AI Assistance\n\nGenerative AI assistance was used in architecture discussion, Python/MATLAB implementation, experimental design, debugging, data analysis and documentation.\n\nThe human project author selected the research goal and ran the local MATLAB and GPU experiments.\n',encoding='utf-8')
        manifest=[]
        for q in sorted(p.rglob('*')):
            if q.is_file():manifest.append(f'{sha(q)}  {q.relative_to(p).as_posix()}')
        (p/'SHA256SUMS.txt').write_text('\n'.join(manifest)+'\n',encoding='utf-8')
        with zipfile.ZipFile(tmpzip,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
            for q in p.rglob('*'):
                if q.is_file():z.write(q,q.relative_to(p.parent))
        with zipfile.ZipFile(tmpzip) as z:assert z.testzip() is None
        os.replace(tmpzip,final)
    print('PRODUCT:',final,flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--results',required=True);a=ap.parse_args();export(Path(a.results).resolve())
