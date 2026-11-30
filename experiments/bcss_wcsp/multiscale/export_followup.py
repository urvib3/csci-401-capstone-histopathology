"""Export compact BCSS evidence and a presentation table after the batch runs."""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess

REPO = Path(__file__).resolve().parents[3]
OUT = REPO/'experiments/bcss_wcsp/results/full512_20261129'


def export():
    OUT.mkdir(parents=True, exist_ok=True)
    roots = dict(corrections_dev=REPO/'data/fullres_corrections_20261122',
                 validation=REPO/'data/fullres_followup_val_20261129')
    summaries = {}
    for name, root in roots.items():
        source = root/'summary.json'
        if not source.exists():
            raise ValueError(f'Run the frozen {name} report before export')
        summaries[name] = json.loads(source.read_text())
        shutil.copyfile(source, OUT/f'{name}.json')
        shutil.copyfile(root/'protocol.json', OUT/f'{name}_protocol.json')
    for name, root in roots.items():
        path=root/'confusions.npz'
        if path.exists(): shutil.copyfile(path,OUT/f'{name}_confusions.npz')
    runtime=REPO/'data/runtime/bcss_20261122/runtime.json'
    shutil.copyfile(runtime,OUT/'runtime.json')
    shutil.copyfile(REPO/'data/fullres_multiscale_20261115/summary.json', OUT/'original_mu_sweep.json')
    jobs=REPO/'data/fullres_followup_val_20261129/jobs.json'
    if jobs.exists(): shutil.copyfile(jobs,OUT/'jobs.json')
    export_info=dict(exported_at=datetime.now(timezone.utc).isoformat(),
        git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),
        completed={name:sum(r['status']=='Complete' for r in summary['results'])
                   for name,summary in summaries.items()})
    dev={r['name']:r for r in summaries['corrections_dev']['results']}
    val={r['name']:r for r in summaries['validation']['results']}
    def score(row):
        return f"{row['metrics']['mIoU']:.6f}" if row and row['status']=='Complete' else 'Pending'
    methods=[('Pixel WCSP, uncapped','temp1_mu0'),('Multiscale WCSP, uncapped','temp1_mu1'),
             ('Presence + multiscale, gamma=4000','presence4000_mu1'),
             ('Connected-region moves, mu=0','regions_components_mu0')]
    lines=['# BCSS full-resolution results for the presentation','',
           'One frozen full-512 U-Net; development: 185 tiles / 14 ROIs; validation: 4,028 tiles / 45 ROIs, of which 3,229 are scored and 799 wholly ignored. Scores are pooled mIoU.','',
           '| Method | Dev | Full validation |', '|---|---:|---:|',
           f"| U-Net | {summaries['corrections_dev']['baseline']['mIoU']:.6f} | {summaries['validation']['baseline']['mIoU']:.6f} |"]
    for label,name in methods:
        lines.append(f'| {label} | {score(dev.get(name))} | {score(val.get(name))} |')
    validation_lines=['', '## Full-validation checks', '',
        'Paired 95% intervals resample the 45 tissue ROIs (2,000 draws, seed 0). Gains are mIoU differences. The presence control is uncapped multiscale WCSP (mu=1); the region-move control is uncapped pixel WCSP (mu=0).', '',
        '| Candidate | Gain over U-Net | Gain over matched control | 95% interval vs control |',
        '|---|---:|---:|---|']
    for label,name in methods[2:]:
        row=val[name]
        if row['status']=='Complete' and 'vs_control' in row:
            pair=row['vs_control']
            validation_lines.append(f"| {label} | {row['vs_unet']['delta_mIoU']:+.6f} | {pair['delta_mIoU']:+.6f} | [{pair['ci_low']:+.6f}, {pair['ci_high']:+.6f}] |")
        else:
            validation_lines.append(f'| {label} | Pending | Pending | Pending |')
    validation_lines += ['', '| Method | Mean hierarchy rounds | Mean ICM sweeps/tile | Mean solver seconds/tile |',
                         '|---|---:|---:|---:|']
    for label,name in methods:
        row=val[name]
        if row['status']=='Complete':
            validation_lines.append(f"| {label} | {row['mean_rounds']:.2f} | {row['icm_sweeps']/row['samples']:.1f} | {row['mean_seconds']:.1f} |")
        else:
            validation_lines.append(f'| {label} | Pending | Pending | Pending |')
    validation_lines += ['', 'ICM sweep counts include pixel-block and coarse-grid calls. Hierarchy-round totals include cleanup after accepted region moves. These are actual recorded counts; no iteration limit is inferred from elapsed time.', '',
        '| Full-validation method | Tumor | Inflammatory | Stroma | Necrosis | Other |',
        '|---|---:|---:|---:|---:|---:|']
    keys=['neoplastic','inflammatory','connective','dead','healthy']
    baseline=summaries['validation']['baseline']
    validation_lines.append('| U-Net | '+' | '.join(f"{baseline['IoU_'+key]:.4f}" for key in keys)+' |')
    for label,name in methods:
        row=val[name]
        cells=([f"{row['metrics']['IoU_'+key]:.4f}" for key in keys]
               if row['status']=='Complete' else ['Pending']*5)
        validation_lines.append('| '+label+' | '+' | '.join(cells)+' |')
    development_lines=['', '## Complete development study', '',
        'Each row below selects the best completed setting within that family on the same 185 dev tiles. Intervals resample 14 ROIs and are not adjusted for selecting settings or testing multiple families. These are development comparisons, not extra validation runs.', '',
        '| Family | Best dev setting | mIoU | Gain vs matched control | 95% interval |',
        '|---|---|---:|---:|---|']
    for family,label in [('temperature','Temperature'),('block_fidelity','Block fidelity'),
                         ('presence','Class presence'),('region_moves','Region moves'),
                         ('image_boundary','Stain-aware boundaries'),
                         ('regional_evidence','Added appearance evidence'),
                         ('appearance_control','Appearance alone')]:
        candidates=[r for r in dev.values() if r['family']==family and r['status']=='Complete']
        if not candidates:continue
        row=max(candidates,key=lambda r:r['metrics']['mIoU']);pair=row.get('vs_control')
        change=f"{pair['delta_mIoU']:+.6f}" if pair else 'Pending'
        interval=f"[{pair['ci_low']:+.6f}, {pair['ci_high']:+.6f}]" if pair else 'Pending'
        development_lines.append(f"| {label} | `{row['name']}` | {row['metrics']['mIoU']:.6f} | {change} | {interval} |")
    expanded=json.loads((REPO/'experiments/bcss_wcsp/results/full512_20261123/expanded_dev.json').read_text())['results']
    four=next(r for r in expanded if r['name']=='outer_curve_mu1' and r['checkpoint']=='rounds_4')
    converged=next(r for r in expanded if r['name']=='outer_curve_mu1' and r['checkpoint']=='converged')
    best=max((r for r in expanded if r['mode']=='full' and r['status']=='Complete'),key=lambda r:r['metrics']['mIoU'])
    development_lines += ['',
        f"At lambda=8, mu=1, extending the historical four outer rounds to stationarity changed dev mIoU from {four['metrics']['mIoU']:.6f} to {converged['metrics']['mIoU']:.6f}. The fully uncapped grid's best dev setting was lambda={best['lam']:g}, mu={best['mu']:g}, at {best['metrics']['mIoU']:.6f}.", '',
        'The separate 17-treatment lambda/mu and convergence study is preserved in the [optimization snapshot](../full512_20261123/expanded_dev.json). The original 18-treatment ICM/Toulbar2/hybrid mu sweep is in `original_mu_sweep.json`. The independent appearance classifier is much weaker by itself; its small combined gain has an interval including zero.', '']
    complete_dev=sum(r['status']=='Complete' for r in summaries['corrections_dev']['results'])
    complete_val=sum(r['status']=='Complete' for r in summaries['validation']['results'])
    lines += ['', f'Exported {export_info["exported_at"]}. Completion: **{complete_dev}/40 dev settings; {complete_val}/4 validation arms**. Pending entries are not accuracy estimates.', '',
        '![Development and validation gains](comparison.png)']
    lines += validation_lines
    lines += development_lines
    lines += ['',
        '## Method and interpretation', '',
        'The pipeline is full-resolution U-Net probabilities → a pixel/coarse-grid WCSP → final pixel labels. Pixel WCSP smooths nearby labels; the hierarchy adds 4/8/16-pixel blocks. Mu penalizes disagreement between a child and its parent, scaled by child area; it is not an exponential decay factor. Presence chooses an allowed tissue-class set using frozen training-derived priors before spatial solving. Region moves propose one label for a whole connected prediction region, accept only energy-lowering changes, and then relax pixels and coarse labels again.', '',
        'All settings were selected on development data before the new validation runs. This validation cohort was previously inspected; the follow-up is exploratory confirmation, not a new unseen test set. No additional settings are selected using these validation scores.', '',
        'The new controls remove all iteration caps. Their results can differ from the historical four-round full-validation result (0.673607), which remains preserved in the November 23 snapshot. A zero-improvement single-variable audit establishes local stationarity, not global optimality. Region moves use at most two passes over the 32 largest eligible connected regions (at least 64 pixels).', '',
        '## Qualitative examples', '',
        '![Region moves: development improvement and failure](../../../../deliverables/figures_20261123/bcss_full512_region_examples.png)', '',
        'These are the median improvement and median failure among development tiles with a score change versus pixel WCSP, selected after inspecting the dev results. Green edits fix errors, red edits break correct labels, and orange edits remain wrong. These illustrate behavior; they are not independent validation examples.', '',
        'Files: `corrections_dev.json` (all 40 dev settings, with incomplete settings explicitly withheld), `validation.json` (four fixed arms, per-class metrics, actual iteration counts and ROI-bootstrap intervals), the two frozen protocols, `runtime.json` (exact source hashes), `original_mu_sweep.json` (the original 18 ICM/Toulbar2/hybrid results), and `validation_confusions.npz` (completed per-tile matrices and IDs). The [November 23 folder](../full512_20261123/README.md) retains the expanded 17-treatment study, original full-validation result, fit-only priors/appearance parameters, and qualitative examples. `scores.csv`, `comparison.png` and `comparison.pdf` are ready to use in slides.', '',
        'Reproduce: build `frozen_runtime.py`, verify the runtime, then use the follow-up SLURM scripts. Recover the same cached validation inputs from the original cache identified by its protocol hashes; the validation probability maps and raw image data are not included. The 185 dev inputs are shared with Git LFS. The checkpoint is at `models/bcss_fullres_unet/best.pt`, also using Git LFS.', '',
        'The final report job exports these files automatically. Publish the finished bundle with `bash experiments/bcss_wcsp/slurm/publish_followup.sh` from an ordinary terminal with Git LFS and GitHub authentication. That helper refuses to commit until all 40 dev settings and all four validation arms are complete; a partial batch never receives full-population metrics.', '']
    (OUT/'README.md').write_text('\n'.join(lines))
    with (OUT/'scores.csv').open('w',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['method','split','status','tiles','mIoU','gain_vs_unet','matched_control_gain','control_ci_low','control_ci_high','mean_seconds','mean_rounds','icm_sweeps'])
        for split,rows,summary in [('dev',dev,summaries['corrections_dev']),('val',val,summaries['validation'])]:
            for label,name in methods:
                row=rows[name];metric=row.get('metrics',{}).get('mIoU')
                paired=row.get('vs_control',{})
                writer.writerow([label,split,row['status'],row['samples'],metric,
                    metric-summary['baseline']['mIoU'] if metric is not None else '',
                    paired.get('delta_mIoU'),paired.get('ci_low'),paired.get('ci_high'),
                    row.get('mean_seconds'),row.get('mean_rounds'),row.get('icm_sweeps')])
    figure(summaries,methods)
    marker=OUT/'export.partial.json'
    marker.write_text(json.dumps(export_info,indent=2)+'\n')
    marker.replace(OUT/'export.json')
    print(json.dumps(export_info,indent=2),flush=True)


def figure(summaries,methods):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    labels=['Pixel WCSP','Multiscale WCSP','Presence + multiscale','Connected-region moves']
    fig,axes=plt.subplots(1,2,figsize=(10,3.4),sharey=True)
    limits=[]
    for ax,key,title,color in zip(axes,['corrections_dev','validation'],
             ['Development · 185 tiles','Validation · 3,229 scored tiles'],['#2879bd','#25876a']):
        summary=summaries[key];rows={r['name']:r for r in summary['results']}
        ax.axvline(0,color='#777777',linewidth=.8)
        for i,(_,name) in enumerate(methods):
            row=rows[name]
            if row['status']=='Complete':
                gain=100*(row['metrics']['mIoU']-summary['baseline']['mIoU'])
                ax.barh(i,gain,color=color,height=.58)
                ax.annotate(f'{gain:+.2f}',(gain,i),xytext=(4 if gain>=0 else -4,0),
                            textcoords='offset points',ha='left' if gain>=0 else 'right',va='center',fontsize=9)
                limits.append(gain)
            else:
                ax.text(.05,i,'Pending',color='#777777',va='center',fontsize=9)
        ax.set_title(title,fontsize=11)
        ax.set_yticks(np.arange(len(labels)),labels)
        ax.set_xlabel('mIoU gain over U-Net (percentage points)',fontsize=9)
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
    axes[0].invert_yaxis()
    lower=min([0]+limits)-.1;upper=max([.5]+limits)+.3
    for ax in axes:ax.set_xlim(lower,upper)
    fig.text(.5,.01,'Fixed choices; previously inspected validation cohort. See JSON for ROI-paired intervals.',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.06,1,1))
    for suffix in ['png','pdf']:fig.savefig(OUT/f'comparison.{suffix}',dpi=180,bbox_inches='tight')
    plt.close(fig)


if __name__=='__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    export()
