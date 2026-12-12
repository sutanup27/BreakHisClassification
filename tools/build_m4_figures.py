"""Saved-data M4 figures and interpretation addendum; no training or inference."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from tools.run_m4 import OUT,read,require,save,e
from tools.organize_experiments import write_text
from tools.m3_analysis import correlation


def main():
    require(6)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows=read('review.json')['rows'];plan=read('config.json');figures=OUT/'figures';figures.mkdir(exist_ok=True)
    colors=dict(zip(plan['variants'],plt.get_cmap('tab10').colors))
    fig,axes=plt.subplots(1,2,figsize=(12,5),layout='constrained')
    references={}
    for parent in plan['parents']:
        key=parent['run_id'];path=f"parents/{parent['model']}-s{parent['seed']}"
        references[key]=dict(read(path+'/reference.json'),final=read(path+'/final_reference.json'))
    for ax,family in zip(axes,('resnet18','vgg')):
        for parent in plan['parents']:
            if parent['model']!=family:continue
            ref=references[parent['run_id']]
            ax.scatter(ref['final']['cpu']['median_ms'],ref['metrics']['image']['accuracy'],c='black',marker='X',s=90,label=f"Dense / s{parent['seed']}")
        for r in rows:
            if r['model']!=family or r['status']!='recovered':continue
            ax.scatter(r['cpu']['median_ms'],r['metrics']['image']['accuracy'],color=colors[r['variant']],
                marker='o' if r['seed']==102 else '^',s=80 if r['variant']=='D' else 45,label=r['variant']+f" / s{r['seed']}")
        ax.set_title(family);ax.set_xlabel('CPU median forward latency (ms; lower is better)')
        ax.set_ylabel('Validation image accuracy (%)');ax.grid(alpha=.2);ax.legend(fontsize=6,ncol=2)
    fig.suptitle('M4 recovered physical models; infeasible searches are not plotted as pruned models')
    fig.savefig(figures/'accuracy_latency.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for ax,parent in zip(axes.flat,plan['parents']):
        for r in rows:
            if r['parent']!=parent['run_id'] or r['status']!='recovered':continue
            history=e.read_json(Path(r['history_path']))
            ax.plot([h['epoch'] for h in history],[h['metrics']['image']['accuracy'] for h in history],
                color=colors[r['variant']],label=r['variant'],alpha=.8)
        ax.axhline(references[parent['run_id']]['metrics']['image']['accuracy'],color='black',ls='--',label='Dense')
        ax.set_title(parent['model']+f" / s{parent['seed']}");ax.set_xlabel('Full-recovery epoch');ax.set_ylabel('Validation accuracy (%)');ax.legend(fontsize=7,ncol=3);ax.grid(alpha=.2)
    fig.suptitle('Full recovery: all ten epochs, with dense references')
    fig.savefig(figures/'recovery_curves.png',dpi=160);plt.close(fig)
    at_ceiling=all(ref['metrics']['group']['sensitivity']==1 and ref['metrics']['group']['specificity']==1 for ref in references.values())
    short_full=[]
    for result in rows:
        if result['status']!='recovered':continue
        matches=[p for p in (OUT/'candidates').glob(result['model']+f"-s{result['seed']}-*.json") if e.read_json(p)['id']==result['candidate']]
        if len(matches)!=1:raise ValueError('Selected short-adaptation result missing')
        short=e.read_json(matches[0])
        short_full.append(dict(parent=result['parent'],variant=result['variant'],candidate=result['candidate'],
            short_image_accuracy=short['metrics']['image']['accuracy'],full_image_accuracy=result['metrics']['image']['accuracy'],
            image_accuracy_delta=result['metrics']['image']['accuracy']-short['metrics']['image']['accuracy'],
            group_sensitivity_delta=result['metrics']['group']['sensitivity']-short['metrics']['group']['sensitivity'],
            full_selected_epoch=result['selected_epoch'],full_class_constraints_met=result['eligible_class_constraints']))
    stability=[]
    for parent in plan['parents']:
        subset=[r for r in short_full if r['parent']==parent['run_id']]
        stability.append(dict(parent=parent['run_id'],recovered_variants=len(subset),
            selected_variant_accuracy_rank_rho=correlation([r['short_image_accuracy'] for r in subset],[r['full_image_accuracy'] for r in subset]),
            note='Descriptive selected-variant ranks only; shared candidates/ties and short-stage rejections limit interpretation'))
    save('recovery_analysis.json',dict(short_full=short_full,ranking_stability=stability))
    text=['# M4 interpretation addendum', '',
        f'Dense group sensitivity and specificity are at 100% for all four parents: **{at_ceiling}**.', '',
        'With nine malignant groups and four benign groups, one error changes group sensitivity by 11.11 percentage points or specificity by 25 points. '
        'The frozen 1/2-point margins therefore permit no group errors. Feasible constrained models cannot improve those already-perfect group rates on this fold; '
        'the relevant development distinctions are whether a method reaches a latency target while preserving quality, image metrics/loss, and achieved latency.', '',
        'A no-feasible-candidate result means the bounded short-stage search failed its criteria. Rejected candidates were not fully recovered; '
        'this does not demonstrate irrecoverable harm or that a larger/different search would fail. '
        'A fixed-versus-recomputed-ranking ablation is uninformative in cells that stop before a second iteration. '
        'No held-out-test superiority, statistical significance or established novelty is claimed.', '',
        'Encoded model filenames use `pNNNNbp` for the removed fraction of dependency-group channel widths in basis points, '
        'not parameter sparsity. Actual topology, parameter count and selected epoch are saved separately. '
        'Rows retaining the dense reference after an infeasible search are not trained/pruned-method performance.', '',
        'Short/full recovery changes and descriptive selected-variant ranking stability are saved in [recovery_analysis.json](recovery_analysis.json). '
        'These comparisons concern the recovered shortlist, not the untrained rejected candidates.', '',
        '[Accuracy versus latency](figures/accuracy_latency.png) · [Recovery curves](figures/recovery_curves.png)']
    write_text(OUT/'interpretation.md','\n'.join(text)+'\n')
    files=['interpretation.md','recovery_analysis.json',*[str(p.relative_to(OUT)) for p in figures.glob('*.png')]]
    save('verification/figures.json',dict(status='verified',source_review_sha256=e.digest(OUT/'review.json'),
        outputs={n:e.digest(OUT/n) for n in files},saved_data_only=True))
    doc=ROOT/'docs/research/M4_RESULTS_REVIEW.md';content=doc.read_text(encoding='utf-8')
    if '## Interpretation addendum and figures' not in content:
        prefix='../../../experiment/'+OUT.name+'/'
        supplement='\n'.join(text[2:-1]).replace('(recovery_analysis.json)','('+prefix+'recovery_analysis.json)')
        content+='\n## Interpretation addendum and figures\n\n'+supplement+'\n\n'
        content+='![Accuracy and latency]('+prefix+'figures/accuracy_latency.png)\n\n![Recovery curves]('+prefix+'figures/recovery_curves.png)\n'
        write_text(doc,content)
    print('M4 saved-data figures and ceiling-effect interpretation verified')


if __name__=='__main__':main()
