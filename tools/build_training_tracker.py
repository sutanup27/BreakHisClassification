"""Offline training-configuration ledger, for showcased completed research runs."""
import html
import hashlib
import csv
from io import StringIO
import json
import tempfile
from pathlib import Path
from datetime import datetime,timezone


def experiment_label(row):
    """Short design label; the separate run ID identifies each experiment."""
    cfg=json.loads(row.get('configuration_json') or '{}')
    baseline=cfg.get('baseline',{});pruning=cfg.get('pruning') or {}
    kind=row.get('situation','');ratio=row.get('ratio')
    if ratio is None:ratio=pruning.get('sparsity')
    if baseline.get('kind')=='narrow_scratch':kind='narrow_scratch'
    elif baseline.get('kind')=='dense_continue':kind='dense_continue'
    elif pruning:kind='random_channel' if baseline.get('ranking')=='random' else 'l1_channel' if pruning.get('method')=='channel' else 'l1_mask'
    names={'l1_channel':('L1 channels','Retrained'),'random_channel':('Random channels','Retrained'),'l1_mask':('L1 masks','Retrained'),'narrow_scratch':('Narrow scratch','Trained'),'dense_continue':('Dense continuation','Retrained'),'repeat_parent':('Baseline repeat','Trained')}
    method,stage=names.get(kind,('Baseline','Trained'))
    if row.get('status') in ('pending','not_needed'):stage='Not trained'
    model={'vgg':'VGG','resnet18':'ResNet18','resnet':'ResNet18','mobilenet_v3_small':'MobileNetV3 Small'}.get(row['model'],row['model'])
    percentage=f'{ratio*100:g}%' if ratio is not None else 'Matched width' if kind=='narrow_scratch' else '0%'
    return ' · '.join([model,method,percentage,stage])



def build(output,records,runs):
    entries={};choices={};policies=[]
    allowed={r['run'] for r in records}
    pointer=runs.parent/'baselines/active_study.json'
    active=json.loads(pointer.read_text(encoding='utf-8'))['study_id'] if pointer.exists() else None
    for directory in sorted((runs.parent/'baselines').glob('*')):
        if active and directory.name!=active:continue
        file=directory/'development/configuration_tracker.json'
        if not file.exists():continue
        jobs_file=directory/'jobs.json'
        jobs={j['job_id']:j for j in json.loads(jobs_file.read_text(encoding='utf-8')).get('fit_jobs',[])} if jobs_file.exists() else {}
        payload=json.loads(file.read_text(encoding='utf-8'));policies.append(payload.get('policy',{}));choices.update(payload.get('choices',{}))
        ledger_file=directory/'execution/ledger.json'
        ledger=json.loads(ledger_file.read_text(encoding='utf-8')) if ledger_file.exists() else {}
        for row in payload['rows']:
            if active:
                if row.get('status') not in ('completed','running','failed','interrupted'):continue
            elif row['run_id'] not in allowed or row.get('status')!='completed':continue
            row=dict(row);row['ratio']=jobs.get(row['run_id'],{}).get('ratio',row.get('ratio'));record=ledger.get('jobs',{}).get(row['run_id'],{})
            cfg=record.get('config')
            row['decision_reason']=record.get('reason')
            row['selected_primary_parent']=any(c.get('run_id')==row['run_id'] for c in payload.get('choices',{}).values())
            row['quality_screen_json']=json.dumps(record.get('quality'))
            if cfg:
                row.update(configuration_json=json.dumps(cfg,sort_keys=True),batch_size=cfg['training'].get('batch_size'),num_workers=cfg['training'].get('num_workers'),deterministic=cfg['training'].get('deterministic'),initialization=cfg.get('baseline',{}).get('kind','standard'))
                row['weights_initialization']='ImageNet1K_V1' if cfg['training'].get('pretrained') else 'Random / inherited as declared'
            entries[row['run_id']]=row
    priority={'development':0,'legacy':1,'final':2}
    chosen={}
    for r in records:
        if r['category']!='real':continue
        cfg=r['config'];baseline=cfg.get('baseline',{});role='finetuned' if cfg.get('pruning') or baseline.get('kind')=='dense_continue' else 'dense'
        if r['role']!=role:continue
        if r['run'] not in chosen or priority[r['phase']]<priority[chosen[r['run']]['phase']]:chosen[r['run']]=r
    for key,r in chosen.items():
        cfg=r['config'];t=cfg['training'];m=r['metrics'];im=m.get('image_metrics',{});g=m.get('group_metrics',{})
        base=dict(run_id=key,model=t['model'],situation=r['stage_label']+' / '+r['treatment_label']+' / '+r['role_label'],status='report saved',seed=t.get('seed'),magnification=cfg['data']['magnification'],optimizer=t.get('optimizer'),learning_rate=t.get('learning_rate'),weight_decay=t.get('weight_decay'),scheduler=t.get('scheduler'),epochs_planned=t.get('epochs'),epochs_executed=len(r['history']),selected_epoch=None,recovery_epochs=(cfg.get('pruning') or {}).get('finetune_epochs'),image_accuracy=im.get('accuracy'),image_balanced_accuracy=im.get('balanced_accuracy'),sensitivity=im.get('sensitivity'),specificity=im.get('specificity'),group_balanced_accuracy=g.get('balanced_accuracy'),phase=r['phase'],split=r['split'],report_uri=r['report_uri'])
        base.update(entries.get(key,{}))
        base.update(manifest_sha256=m.get('manifest_sha256'),config_sha256=m.get('config_sha256'),checkpoint_sha256=m.get('checkpoint_sha256'),preprocessing=m.get('preprocessing'))
        base.update(configuration_json=json.dumps(cfg,sort_keys=True),batch_size=t.get('batch_size'),num_workers=t.get('num_workers'),deterministic=t.get('deterministic'),initialization=cfg.get('baseline',{}).get('kind','standard'),history_json=json.dumps(r['history']))
        base['weights_initialization']='ImageNet1K_V1' if t.get('pretrained') else 'Random / inherited as declared'
        inputs=runs/key/'inputs.json'
        if inputs.exists():
            checkpoint=json.loads(inputs.read_text(encoding='utf-8')).get('checkpoint_directory')
            command='finetune' if cfg.get('pruning') or cfg.get('baseline',{}).get('kind')=='dense_continue' else 'train'
            actual=Path(checkpoint)/(command+'.config.json') if checkpoint else None
            if actual and actual.exists():
                settings=json.loads(actual.read_text(encoding='utf-8'));base['fit_settings_json']=json.dumps(settings,sort_keys=True)
                base['optimizer_momentum']=(settings.get('optimizer') or {}).get('momentum')
        entries[key]=base
    for row in entries.values():
        label=experiment_label(row)
        row['experiment_label']=label
    esc=lambda x:html.escape(str(x if x is not None else 'Not recorded'))
    pct=lambda x,factor=1:'Not recorded' if x is None else f'{x*factor:.2f}%'
    cards=[]
    for model,choice in choices.items():
        recipe=choice['recipe'];cards.append(f'<section class="card"><h2>{esc(model)}</h2><p>{esc(recipe["optimizer"])} / LR {esc(recipe["learning_rate"])} / {esc(recipe["scheduler"])}</p><p>{esc(recipe["epochs"])} planned epochs; selected epoch {esc(choice["selected_epoch"])}</p><p>Screen: {"passed" if choice["quality"]["passed"] else "needs review"}</p><small>{esc(choice["run_id"])}</small></section>')
    table=[]
    for key,row in sorted(entries.items(),key=lambda pair:(pair[1]['model'],pair[1].get('situation',''),pair[0])):
        values=[row['model'],row['experiment_label'],row['status'],str(row.get('phase','development'))+' / '+str(row.get('split','validation')),row.get('epochs_planned'),row.get('epochs_executed'),row.get('selected_epoch'),row.get('recovery_epochs'),row.get('weights_initialization'),row.get('optimizer'),row.get('learning_rate'),row.get('weight_decay'),row.get('scheduler'),row.get('batch_size'),row.get('optimizer_momentum'),row.get('seed'),row.get('magnification'),pct(row.get('image_accuracy')),pct(row.get('image_balanced_accuracy'),100),pct(row.get('sensitivity'),100),pct(row.get('specificity'),100),pct(row.get('group_balanced_accuracy'),100),row.get('decision_reason') or row.get('quality_failures') or row.get('error') or '',key]
        table.append('<tr data-model="'+esc(row['model'])+'">'+''.join('<td>'+esc(v)+'</td>' for v in values)+'</tr>')
    headers=['Model','Experiment label','Status','Phase / split','Planned epochs','Executed epochs','Selected epoch','Recovery epochs','Weight initialization','Optimizer','Learning rate','Weight decay','Schedule','Batch size','SGD momentum','Seed','Magnification','Image accuracy','Image balanced','Sensitivity','Specificity','Group balanced','Screen / failure notes','Original run ID']
    text='''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>BreaKHis training configurations</title><style>body{font:15px Segoe UI,system-ui,sans-serif;background:#f3f6f9;color:#183248;margin:0;padding:32px}header,main{max-width:1600px;margin:auto}h1{font-size:32px}.cards{display:flex;gap:16px;flex-wrap:wrap}.card,.panel{background:white;border:1px solid #dbe4ed;padding:20px;border-radius:10px;margin:20px 0}.card{flex:1;min-width:240px}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:12px}td,th{padding:12px;border-bottom:1px solid #e6edf4;text-align:left;vertical-align:top}th{background:#edf3fa;white-space:nowrap}td:last-child{min-width:240px;overflow-wrap:anywhere}input{padding:12px;width:min(500px,90%);border:1px solid #cbd7e5;border-radius:6px}a{color:#175ce5}small{overflow-wrap:anywhere}p{line-height:1.6}.note{padding:16px;background:#fff5db;border-left:4px solid #c89322}</style></head><body><header><a href="results.html">Open full results and every recorded metric</a><h1>Training configurations and recipe decisions</h1><p>One row per showcased completed research experiment. Parameters, outcome and context stay together; multiple report roles do not become extra independent fits.</p></header><main>'''
    text+='<div class="note">Validation-only model selection. Screening thresholds are project choices, not clinical performance requirements. Execution checks, pilots, software tests and unexecuted proposals are excluded from this showcase. Original and revised recovery budgets are separate cohorts. For pruning controls the screen is a damage diagnostic; it does not trigger per-ratio retuning. Missing values are not zero; legacy test reports are historical and excluded from tuning.</div>'
    text+='<div class="cards">'+(''.join(cards) or '<section class="card">Model-specific search is registered; selected recipes will appear as trials complete.</section>')+'</div>'
    text+='<p><a href="training_configurations.csv">Download complete configuration/outcome CSV</a> (includes full configuration, effective fitting settings and epoch history JSON columns).</p>'
    text+='<label for="model">Model </label><select id="model" aria-label="Model type">'+''.join('<option value="'+esc(m)+'">'+esc({'vgg':'VGG','resnet18':'ResNet18','mobilenet_v3_small':'MobileNetV3 Small'}.get(m,m))+'</option>' for m in sorted({r['model'] for r in entries.values()}))+'<option value="all">All models</option></select><input id="filter" aria-label="Filter configurations" placeholder="Filter model, optimizer, learning rate, context or status"><section class="panel scroll"><table><thead><tr>'+''.join('<th>'+esc(h)+'</th>' for h in headers)+'</tr></thead><tbody id="rows">'+''.join(table)+'</tbody></table></section>'
    text+='<details class="panel"><summary>Registered search policies, limits and source references</summary><pre>'+esc(json.dumps(policies,indent=2))+'</pre></details><p>Snapshot: '+esc(datetime.now(timezone.utc).isoformat())+'</p></main><script>const model=document.getElementById("model"),search=document.getElementById("filter");function filterRows(){const q=search.value.toLowerCase();for(const row of document.querySelectorAll("#rows tr"))row.hidden=(model.value!=="all"&&row.dataset.model!==model.value)||!row.textContent.toLowerCase().includes(q)}search.addEventListener("input",filterRows);model.addEventListener("change",filterRows);if([...model.options].some(o=>o.value==="vgg"))model.value="vgg";filterRows();</script></body></html>'
    csv_text=StringIO();all_keys=list(dict.fromkeys(k for row in entries.values() for k in row))
    if all_keys:
        writer=csv.DictWriter(csv_text,fieldnames=all_keys);writer.writeheader();writer.writerows(entries.values())
        csv_output=output.with_suffix('.csv');csv_output.write_text(csv_text.getvalue(),encoding='utf-8',newline='')
    else:output.with_suffix('.csv').write_text('run_id,model,experiment_label,status\n',encoding='utf-8')
    temporary=None
    try:
        with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',dir=output.parent,prefix=output.name+'.',suffix='.tmp',delete=False) as stream:
            temporary=Path(stream.name);stream.write(text)
        temporary.replace(output)
    finally:
        if temporary is not None:temporary.unlink(missing_ok=True)
