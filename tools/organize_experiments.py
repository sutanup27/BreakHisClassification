"""Publish completed experiments with coded names and encoded model filenames."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT.parent/'experiment'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    write_text(path, json.dumps(value, indent=2, ensure_ascii=False)+'\n')


def write_text(path, value):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',dir=path.parent,delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(value)
        for attempt in range(8):
            try:
                temporary.replace(path)
                break
            except PermissionError as error:
                if getattr(error, 'winerror', None) not in (32, 33) or attempt == 7:
                    raise
                time.sleep(min(.1 * 2**attempt, 2))
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def coded_name(run_id, config, job):
    baseline = config.get('baseline', {})
    pruning = config.get('pruning') or {}
    method = {'standard':'base', 'narrow_scratch':'scratch',
              'dense_continue':'continue'}.get(baseline.get('kind', 'standard'))
    if pruning:
        method = 'l1mask' if pruning['method']=='unstructured' else 'randch' if baseline.get('ranking')=='random' else 'l1ch'
    if job.get('kind')=='repeat_parent':
        method = 'base-repeat'
    ratio = pruning.get('sparsity', job.get('ratio')) or 0
    training = config['training']
    identity = hashlib.sha256((run_id+json.dumps(config, sort_keys=True)).encode()).hexdigest()[:10]
    code = f"bh-bin-{config['data']['magnification'].lower()}-{training['model']}-{method}-p{round(ratio*100):03d}-s{training['seed']}-c{identity}"
    if not re.fullmatch(r'[A-Za-z0-9_-]+',code):
        raise ValueError('Invalid coded experiment name')
    return code


def publish(records, runs, output=DEFAULT_OUTPUT):
    runs, output = Path(runs).resolve(), Path(output).absolute()
    for parent in (output, *output.parents):
        if parent.is_symlink() or parent.is_junction():
            raise ValueError('Experiment output traverses a linked path')
    output.mkdir(parents=True, exist_ok=True)
    if not records:
        return
    pointer = runs.parent/'baselines/active_study.json'
    jobs = {}
    if pointer.exists():
        study = read(pointer)['study_id']
        if Path(study).name!=study or '/' in study or '\\' in study:
            raise ValueError('Invalid active study name')
        job_file = runs.parent/'baselines'/study/'jobs.json'
        if job_file.exists():
            jobs = {j['job_id']:j for j in read(job_file)['fit_jobs']}
    grouped = {}
    for record in records:
        grouped.setdefault(record['run'], []).append(record)
    codes = {key:coded_name(key, rows[0]['config'], jobs.get(key, {})) for key,rows in grouped.items()}
    if len(set(codes.values()))!=len(codes):
        raise ValueError('Coded experiment name collision')
    index = []
    for key, rows in grouped.items():
        code = codes[key]
        directory = output/code
        if directory.is_symlink() or directory.is_junction():
            raise ValueError('Linked experiment directory')
        directory.mkdir(exist_ok=True)
        identity_file = directory/'experiment.json'
        if identity_file.exists() and read(identity_file)['source_run_id']!=key:
            raise ValueError('Coded directory belongs to another run')
        run = runs/key
        config = rows[0]['config']
        inputs = read(run/'inputs.json')
        selection = read(run/'development/selection.json')
        roots = dict(run=run, checkpoint=Path(inputs['checkpoint_directory']))
        roots.update({name:Path(path) for name,path in inputs.get('initialization', {}).get('roots', {}).items()})
        designated = selection['designated_role']
        models, results = {}, {}
        model_directory = directory/'models'
        if model_directory.is_symlink() or model_directory.is_junction():
            raise ValueError('Linked models directory')
        model_directory.mkdir(exist_ok=True)
        for row in rows:
            role = row['role']
            binding = selection['roles'][role]['checkpoint']
            root = roots[binding['root']].resolve()
            relative = Path(binding['path'])
            if relative.is_absolute() or '..' in relative.parts:
                raise ValueError('Unsafe checkpoint reference')
            source = (root/relative).resolve()
            if not source.is_relative_to(root) or digest(source)!=binding['sha256']:
                raise ValueError('Checkpoint binding changed')
            target = model_directory/f'{code}--{role}.pth'
            if target.exists():
                if target.is_symlink() or digest(target)!=binding['sha256']:
                    raise ValueError('Published checkpoint differs')
            else:
                # Same-volume hard links share the existing checkpoint bytes.
                # Original bindings remain available to the phase verifier.
                try:
                    os.link(source, target)
                except FileExistsError:
                    if target.is_symlink() or digest(target)!=binding['sha256']:
                        raise ValueError('Concurrent checkpoint publication differs')
            models[role] = dict(path=str(target),relative_path=target.relative_to(directory).as_posix(),
                source_path=str(source),sha256=binding['sha256'],selected_epoch=selection['roles'][role]['epoch'])
            results[role] = dict(phase=row['phase'],split=row['split'],metrics=row['metrics'],
                                 gpu_metrics=row.get('gpu_metrics'))
        parent_selection = config.get('baseline', {}).get('parent_selection')
        parent_id = Path(parent_selection).parent.parent.name if parent_selection else None
        write(directory/'experiment.json', dict(code=code,source_run_id=key,source_run_path=str(run),
            model=config['training']['model'],seed=config['training']['seed'],method=jobs.get(key,{}).get('kind',config.get('baseline',{}).get('kind','standard')),
            parent_experiment=codes.get(parent_id),parent_source_run_id=parent_id,designated_role=designated,
            manifest_path=config['data']['manifest'],manifest_sha256=inputs['identity']['manifest_sha256'],
            runtime=inputs['identity'].get('runtime'),preprocessing=rows[0]['metrics'].get('preprocessing_config')))
        write(directory/'config.json', config)
        write(directory/'results.json', results)
        write(directory/'model_paths.json', models)
        table = ['# '+code, '', '## Configuration', '', '| Parameter | Value |', '| --- | --- |']
        table.extend(f'| {name} | {value} |' for name,value in config['training'].items())
        table += ['', '## Evaluated results', '', '| Stage | Image accuracy | Balanced accuracy | Sensitivity | Specificity | CPU ms | GPU ms | Selected epoch |',
                  '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
        for row in rows:
            metric = row['metrics'];image = metric['image_metrics']
            gpu = row.get('gpu_metrics')
            gpu_latency = f"{gpu['benchmark']['latency_ms']['median']:.2f}" if gpu else 'Unavailable'
            table.append(f"| {row['role']} | {image['accuracy']:.2f}% | {image['balanced_accuracy']*100:.2f}% | {image['sensitivity']*100:.2f}% | {image['specificity']*100:.2f}% | {metric['benchmark']['latency_ms']['median']:.2f} | {gpu_latency} | {models[row['role']]['selected_epoch']} |")
        table += ['', '## Model files', '']
        table.extend(f"- [{role}]({model['relative_path']})" for role,model in models.items())
        table += ['', '[Configuration](config.json) · [All saved metrics](results.json) · [Model paths and hashes](model_paths.json)',
                  '', 'Checkpoint filenames are hard links to the original immutable model files.',
                  'The source run path in experiment.json locates the phase verification, histories and prediction records.']
        write_text(directory/'README.md', '\n'.join(table)+'\n')
        selected = next(r for r in rows if r['role']==designated)
        index.append(dict(code=code,source_run_id=key,model=config['training']['model'],seed=config['training']['seed'],
            accuracy=selected['metrics']['image_metrics']['accuracy'],model_path=models[designated]['path']))
    write(output/'index.json', dict(experiments=sorted(index,key=lambda r:r['code'])))
    text = ['# Experiments', '',
            'Names encode dataset, binary task, magnification, model, method, pruning percentage, seed and configuration identity.',
            '', 'Methods: base = dense baseline; base-repeat = seed repeat; l1ch = L1 channels; randch = random channels; l1mask = weight masks; scratch = fresh narrow model; continue = dense continuation.',
            '', 'Each directory contains config.json, results.json, model_paths.json, experiment.json, a readable README and encoded model filenames under models/.',
            '', '| Experiment | Model | Seed | Validation accuracy |', '| --- | --- | ---: | ---: |']
    text.extend(f"| [{r['code']}]({r['code']}/README.md) | {r['model']} | {r['seed']} | {r['accuracy']:.2f}% |" for r in sorted(index,key=lambda r:r['code']))
    write_text(output/'INDEX.md', '\n'.join(text)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    sys.path.insert(0,str(ROOT/'tools'))
    from build_results import collect,showcase
    runs = ROOT/'artifacts/experiments'
    records,warnings = collect(runs)
    if warnings:
        raise ValueError('Resolve report read errors before publication: '+str(warnings))
    records = showcase(records,runs)
    publish(records,runs,args.output)
    print(f'Organized {len({r["run"] for r in records})} experiments in {args.output}')


if __name__=='__main__':
    main()
