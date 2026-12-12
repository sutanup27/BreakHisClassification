"""Audit all required cases of the model-specific M2.4 cohort without inference."""
import argparse
from datetime import datetime,timezone,timedelta
import json
import re
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from breakhis import experiments as e,phase_artifacts as a,experiment_io as io


def audit(root):
    policy=e.read_json(root/'policy.json');ledger=e.read_json(root/'execution/ledger.json');jobs=e.read_json(root/'jobs.json')['fit_jobs']
    expected=set()
    for model in ('vgg','resnet18'):
        primary,repeat=policy.get('model_seeds',{}).get(model,[policy['primary_seed'],policy['repeat_seed']])
        for seed,ratios in ((primary,policy['ratios']),(repeat,[policy['repeat_ratio']])):
            for ratio in ratios:
                for kind in ('l1_channel','random_channel','l1_mask','narrow_scratch'):expected.add((model,seed,kind,ratio))
            expected.add((model,seed,'dense_continue',None))
    completed={};missing=[];parents={};unknown=[]
    for job in jobs:
        case=(job['model'],job['seed'],job['kind'],job.get('ratio'))
        if case not in expected:continue
        record=ledger['jobs'][job['job_id']]
        if record['status']!='completed':continue
        run=Path(record['run']);config,state,inputs,selection=a.development(run)
        if e.digest(run/'development/results.json')!=record['results_sha256']:raise ValueError('Changed completed result')
        recipe=ledger['choices'][job['model']]['recipe'];B=recipe['epochs'];F=policy['recovery_epochs'][job['model']]
        for k in ('optimizer','learning_rate','weight_decay','scheduler'):
            if config['training'][k]!=recipe[k]:raise ValueError('Unmatched recipe '+k)
        kind=job['kind'];epochs=B+F if kind=='narrow_scratch' else F if kind=='dense_continue' else B
        if config['training']['epochs']!=epochs:raise ValueError('Unmatched fit allowance')
        if config['pruning'] and config['pruning']['finetune_epochs']!=F:raise ValueError('Unmatched recovery allowance')
        if config['data']['magnification']!='all' or config['data']['source']!='cancer_binary':raise ValueError('Unexpected main data scope')
        binding=config['baseline']['parent_selection'];key=(job['model'],job['seed'])
        if key in parents and parents[key]!=binding:raise ValueError('Different parent within a matched family/seed')
        parents[key]=binding;completed[case]=job['job_id']
        if record.get('cost',{}).get('unknown_work'):unknown.append(job['job_id'])
    missing=[dict(model=m,seed=s,kind=k,ratio=r) for m,s,k,r in sorted(expected-set(completed),key=str)]
    for model in ('vgg','resnet18','mobilenet_v3_small'):
        choice=ledger['choices'].get(model)
        if not choice:missing.append(dict(model=model,kind='selected_primary_parent'));continue
        a.development(Path(ledger['jobs'][choice['run_id']]['run']))
    for binding in parents.values():a.development(Path(binding).parent.parent)
    quality={m:c['quality'] for m,c in ledger['choices'].items()}
    result=dict(at=datetime.now(timezone.utc).isoformat(),execution_complete=not missing,expected_control_cases=len(expected),completed_control_cases=len(completed),
        matched_parent_bindings={m+'-s'+str(seed):path for (m,seed),path in parents.items()},missing=missing,unknown_cost_jobs=unknown,primary_quality_screens=quality,
        all_primary_screens_passed=len(quality)==3 and all(q['passed'] for q in quality.values()),
        choices=ledger['choices'],note='Real validation-only execution/lineage audit. M2.5 must interpret strength/stability/frontier; no held-out test or research superiority claim.')
    io.write_json(root/'development/completion.json',result,root=root)
    return result


def update_tracker(root,result):
    stamp=datetime.now(timezone(timedelta(hours=5,minutes=30))).strftime('%d %B %Y %H:%M IST')
    review=root/'development/m2_review_completion.json'
    reviewed=False
    if review.exists():
        saved=e.read_json(review)
        reviewed=saved.get('completed',False) and all(Path(v['path']).exists() and e.digest(Path(v['path']))==v['sha256'] for v in saved.get('outputs',{}).values()) and bool(saved.get('outputs'))
    status=('Execution complete; M2.5 quality/frontier review complete' if reviewed else 'Execution complete; M2.5 quality/frontier review pending') if result['execution_complete'] else 'Execution incomplete; inspect completion diagnostics'
    text=("<!-- M2_RECIPE_EXECUTION_STATUS -->\n\n## Automated model-specific M2.4 execution audit\n\n"
          +stamp+". **"+status+".**\n\n"
          +str(result['completed_control_cases'])+" / "+str(result['expected_control_cases'])+" required matched control cases verified, with selected primary parents and repeat-parent lineage. "
          +"Primary screening checks passed: "+str(result['all_primary_screens_passed'])+". Unknown cost records: "+str(len(result['unknown_cost_jobs']))+". "
          +"This records real validation-only execution, not test generalization or research superiority. "
          +"Source: `artifacts/baselines/"+root.name+"/development/completion.json`.\n\n<!-- END_M2_RECIPE_EXECUTION_STATUS -->\n")
    for relative in ('docs/research/MILESTONE_TRACKER.md','docs/specs/m2/M2_4_EXECUTION_BUDGETS.md','docs/specs/m2/README.md'):
        path=ROOT/relative;original=path.read_text(encoding='utf-8')
        pattern=r'<!-- M2_RECIPE_EXECUTION_STATUS -->.*?<!-- END_M2_RECIPE_EXECUTION_STATUS -->\n?'
        updated=re.sub(pattern,text,original,flags=re.S) if re.search(pattern,original,flags=re.S) else original.rstrip()+"\n\n"+text
        io.publish(path,updated.encode('utf-8'),root=ROOT)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--study-directory',type=Path,required=True);p.add_argument('--update-tracker',action='store_true',default=True);p.add_argument('--no-update-tracker',dest='update_tracker',action='store_false');args=p.parse_args();result=audit(args.study_directory.resolve());print(json.dumps(result,indent=2))
    if args.update_tracker:update_tracker(args.study_directory.resolve(),result)
    if not result['execution_complete']:raise SystemExit(1)


if __name__=='__main__':main()
