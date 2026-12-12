"""Final M5 saved-data report. No inference, training or model selection."""
import csv
import io
import statistics
from pathlib import Path


def build(plan):
    from tools.run_m5 import OUT,ROOT,read,save,results,proof,require,e,now
    from tools.organize_experiments import write_text
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for step in range(1,6):require(step)
    all_results=results();timing=read('timing.json');uncertainty=read('uncertainty.json');robust=read('robustness.json')
    figures=OUT/'figures';figures.mkdir(exist_ok=True)
    fig,axes=plt.subplots(1,3,figsize=(15,5),layout='constrained')
    for ax,family in zip(axes,('resnet18','vgg','mobilenet_v3_small')):
        for entry in plan['models']:
            if entry['family']!=family:continue
            key=entry['id'];r=all_results[key];t=timing['models'][key]['cpu']
            marker='X' if entry['method']=='dense' else '^' if entry['method']=='D' else 'o'
            color='black' if entry['method']=='dense' else 'crimson' if entry['method']=='D' else 'steelblue'
            ax.scatter(t['median_of_session_medians_ms'],r['metrics']['image']['accuracy'],marker=marker,c=color,s=70 if marker!='o' else 30)
            ax.annotate(entry['method']+'/s'+str(entry['seed']),(t['median_of_session_medians_ms'],r['metrics']['image']['accuracy']),xytext=(3,3),textcoords='offset points',fontsize=6)
        ax.set_title(family);ax.set_xlabel('CPU median across sessions (ms)');ax.set_ylabel('Test image accuracy (%)');ax.grid(alpha=.2)
    fig.suptitle('Frozen final evaluation: descriptive accuracy–latency results')
    fig.savefig(figures/'test_accuracy_latency.png',dpi=160);plt.close(fig)
    primary=uncertainty['paired'][0];metrics=['group_sensitivity','group_specificity','group_balanced_accuracy','image_accuracy']
    fig,ax=plt.subplots(figsize=(9,4),layout='constrained')
    for i,key in enumerate(metrics):
        point=100*primary['point_difference'][key];ci=primary['intervals'][key]
        ax.plot([100*ci['low'],100*ci['high']],[i,i],color='steelblue',lw=3);ax.scatter([point],[i],c='crimson',s=45,zorder=3)
    ax.set_yticks(range(4),['Group sensitivity','Group specificity','Group balanced accuracy','Image accuracy'])
    ax.axvline(0,color='black',ls='--');ax.set_xlabel('D minus B (percentage points), paired 95% group-bootstrap CI')
    ax.set_title('ResNet18 seed 103: proposed versus constrained magnitude');ax.grid(axis='x',alpha=.2)
    fig.savefig(figures/'proposed_paired_uncertainty.png',dpi=160);plt.close(fig)
    rows=[]
    for entry in plan['models']:
        key=entry['id'];r=all_results[key];m=r['metrics'];t=timing['models'][key];ci=uncertainty['intervals'][key]
        row=dict(experiment=key,model=entry['family'],seed=entry['seed'],method=entry['method'],role=entry['role'],
            image_accuracy_percent=m['image']['accuracy'],image_sensitivity=m['image']['sensitivity'],image_specificity=m['image']['specificity'],
            image_macro_f1=m['image']['macro']['f1'],image_roc_auc=m['image']['roc_auc'],image_average_precision=m['image']['malignant_pr_auc_average_precision'],
            image_brier=m['image']['brier_score'],image_ece=m['image']['ece_10_equal_width_bins'],image_loss=m['image']['loss'],
            group_accuracy_percent=m['group']['accuracy'],group_sensitivity=m['group']['sensitivity'],group_specificity=m['group']['specificity'],group_balanced_accuracy=m['group']['balanced_accuracy'],
            group_false_negatives=m['group']['confusion_matrix'][1][0],group_false_positives=m['group']['confusion_matrix'][0][1],
            cpu_ms=t['cpu']['median_of_session_medians_ms'],gpu_ms=t['gpu']['median_of_session_medians_ms'],
            cpu_min_session_ms=t['cpu']['min_median_ms'],cpu_max_session_ms=t['cpu']['max_median_ms'],
            gpu_min_session_ms=t['gpu']['min_median_ms'],gpu_max_session_ms=t['gpu']['max_median_ms'],
            cpu_end_to_end_ms_per_image=t['cpu']['median_end_to_end_ms_per_image'],gpu_end_to_end_ms_per_image=t['gpu']['median_end_to_end_ms_per_image'],
            parameters=r['parameters'],conv_linear_macs=r['conv_linear_macs'],inference_artifact_bytes=r['inference_artifact_bytes'],
            checkpoint=entry['checkpoint']['path'],checkpoint_sha256=entry['checkpoint']['sha256'],configuration=entry['configuration']['path'],inference_artifact=r['inference_artifact']['path'])
        for metric,value in ci.items():row[metric+'_ci_low']=value['low'];row[metric+'_ci_high']=value['high']
        rows.append(row)
    stream=io.StringIO(newline='');writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows);write_text(OUT/'results.csv',stream.getvalue())
    save('summary.json',dict(rows=rows,primary_comparison=primary,completed_at=now(),scope=plan['replication_scope'],no_test_tuning=True))
    lines=['# M5 — final BreaKHis validation and research conclusions','',
        f"Frozen final matrix: **{len(rows)} model/configuration records**, **{plan['test_support']['images']} test images**, **{plan['test_support']['groups']} filename/duplicate groups**. Three randomized-order CPU/GPU timing sessions per model. Final predictions were generated after the evaluation list and analysis code were locked.",'',
        'This is a single grouped BreaKHis holdout, not multi-fold out-of-fold evaluation or external-dataset replication. Results describe this university pilot.','',
        '## Final results','',
        '| Experiment | Test accuracy | Group sensitivity | Group specificity | Group FN / FP | CPU median | GPU median |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for r in rows:lines.append(f"| {r['experiment']} | {r['image_accuracy_percent']:.2f}% | {100*r['group_sensitivity']:.2f}% | {100*r['group_specificity']:.2f}% | {r['group_false_negatives']} / {r['group_false_positives']} | {r['cpu_ms']:.2f} ms | {r['gpu_ms']:.2f} ms |")
    lines+=['','CPU/GPU values are medians of three session medians, batch one, resident float32 forward only. Raw samples, per-session p95, session ranges, memory measurements and separately measured end-to-end subset timings are saved in timing records. “M2” controls have their original M2 topology/training budgets; they are contextual controls, not scratch retraining of each M4 topology.','',
        '## O1 — vulnerability evidence','',
        'M3 found no clear persistent malignant-group vulnerability after its short recovery intervention. The final evaluation does not retroactively establish that mechanism.','',
        '## O2 — proposed-method evidence','',
        'The proposed D model was available for only ResNet18 seed 103; the other three backbone/seed searches were infeasible under the frozen bounded M4 rule. Its paired comparison with B is therefore one available setting, not replicated superiority.','',
        '| D minus B, ResNet18 seed 103 | Difference | Paired 95% CI |','| --- | ---: | --- |']
    for metric in metrics:
        ci=primary['intervals'][metric];lines.append(f"| {metric} | {100*primary['point_difference'][metric]:.2f} pp | [{100*ci['low']:.2f}, {100*ci['high']:.2f}] pp |")
    lines+=['',f"The declared sensitivity-improvement rule is met: **{primary['sensitivity_improvement_supported']}**. No repeatable proposed-method advantage or established novelty is demonstrated. A zero paired difference can reflect identical predictions; it does not validate a distinct useful mechanism.",'',
        '## O3 — practical value and robustness','',
        '| Frozen comparison | CPU reduction across sessions | 5% reduction in every session | Group preservation supported by paired CI |',
        '| --- | --- | --- | --- |']
    for comparison in timing['paired']:
        matching=next(r for r in uncertainty['paired'] if r['left']==comparison['left'] and r['right']==comparison['right'])
        values=comparison['speedup_fractions']['cpu']
        lines.append(f"| {comparison['left']} versus {comparison['right']} | {min(values)*100:.1f}% to {max(values)*100:.1f}% | {comparison['cpu_target_5_percent_all_sessions']} | {matching['preservation_supported']} |")
    lines+=['','These checks separate measured speed from quality preservation. Passing one does not imply passing the other. Bootstrap intervals are conditional on fitted models; no pooled-seed independent-patient claim or multiplicity-adjusted confirmatory superiority claim is made.','',
        '### Existing seed repeats','',
        '| Model / method | Seed 102 accuracy | Seed 103 accuracy | Difference |','| --- | ---: | ---: | ---: |']
    for r in robust['existing_seed_repeats']:lines.append(f"| {r['family']} / {r['method']} | {r['image_accuracy'][0]:.2f}% | {r['image_accuracy'][1]:.2f}% | {r['image_accuracy_range_pp']:.2f} pp |")
    lines+=['','Per-magnification and subtype metrics, class confusion matrices and support are in `robustness.json`. These are exploratory subgroup descriptions, not independent tests.','',
        '## Limits and conclusion','',
        '- One filename/duplicate-group-separated holdout; group identifiers are dataset surrogates, not independently verified clinical patient identifiers.',
        '- Only 11 test groups. Class-stratified bootstrap intervals can be degenerate at perfect observed rates; this cannot establish population-perfect sensitivity or specificity.',
        '- Existing two-seed repeats are available for dense models and magnitude A, but D has only one feasible recovered setting. No extra folds, new training seeds or external dataset were run.',
        '- Published Taylor/CATRO comparators were adapted, as disclosed in M4; they are not full original-paper reproductions.',
        '- Separate-process timing sessions share one host and power environment. CPU RSS is a snapshot, not peak inference memory. GPU allocator peaks exclude other processes. End-to-end timing uses a fixed four-image cached-filesystem-sensitive workload.',
        '- No exported-runtime, energy, clinical safety or cross-dataset generalization claim.',
        '- No training, threshold adjustment, compression selection or configuration replacement was performed using these test results. All frozen results are retained, including unfavorable ones.','',
        '**Conclusion:** physical pruning has measurable deployment tradeoffs, but the proposed group-aware method has not shown a repeatable incremental advantage. The defensible research outcome is an empirical evaluation with a negative mechanism finding; further method development would require new development experiments and a new untouched evaluation design.','',
        '## Reproduction and artifacts','',
        'Run `python -B tools/run_m5.py --verify-only` to audit all six completed steps. The frozen source/configuration/checkpoint hashes are in `plan.json`; predictions and inference-only model files are under `results/<experiment>/`. Do not use test results to replace the frozen configurations.','',
        '[Frozen plan](plan.json) · [All metrics/configuration/model paths (CSV)](results.csv) · [Paired uncertainty](uncertainty.json) · [Repeated timing](timing.json) · [Robustness](robustness.json)','',
        '![Test accuracy and CPU latency](figures/test_accuracy_latency.png)','',
        '![Proposed-method paired differences](figures/proposed_paired_uncertainty.png)']
    text='\n'.join(lines)+'\n';write_text(OUT/'RESULTS.md',text)
    doc=text
    prefix='../../../experiment/'+OUT.name+'/'
    for name in ('plan.json','results.csv','uncertainty.json','timing.json','robustness.json','figures/test_accuracy_latency.png','figures/proposed_paired_uncertainty.png'):
        doc=doc.replace('('+name+')','('+prefix+name+')')
    write_text(ROOT/'docs/research/M5_RESULTS_REVIEW.md',doc)
    proof(6,['RESULTS.md','results.csv','summary.json','figures/test_accuracy_latency.png','figures/proposed_paired_uncertainty.png'],
        dict(results=len(rows),all_objectives_reviewed=True,negative_results_retained=True,no_novelty_or_external_generalization_claim=True))
    for step in range(1,7):require(step)
    save('completion.json',dict(completed=True,verified_steps=list(range(1,7)),models=len(rows),test_images=plan['test_support']['images'],
        test_groups=plan['test_support']['groups'],timing_sessions=3,scope=plan['replication_scope'],report=str(OUT/'RESULTS.md')))
