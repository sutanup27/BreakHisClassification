"""Build an offline results snapshot from saved reports; never fits/evaluates models."""
import argparse
from datetime import datetime, timezone
import json
import re
import tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def study_records(root):
    """Read study metadata only; never import the training/execution package."""
    found = {}
    for directory in sorted((root.parent / "baselines").glob("*")):
        if not (directory / "jobs.json").exists():
            continue
        try:
            jobs = read(directory / "jobs.json")["fit_jobs"]
            ledger = read(directory / "execution/ledger.json") if (directory / "execution/ledger.json").exists() else {}
            for job in jobs:
                entry = dict(job=job, cost=ledger.get("jobs", {}).get(job["job_id"], {}), study_id=directory.name)
                profile = entry["cost"].get("cuda_profile", {}).get("path")
                if profile and Path(profile).exists():
                    entry["gpu_report"] = read(Path(profile))
                entry['gpu_reports']={role:read(Path(value['path'])) for role,value in entry['cost'].get('cuda_profiles',{}).items() if Path(value['path']).exists()}
                found[job["job_id"]] = entry
        except (ValueError, KeyError, TypeError, OSError):
            continue
    return found


def identity(config, run_id, role, phase, split, category, study):
    training=config["training"]; baseline=config.get("baseline", {}); pruning=config.get("pruning") or {}
    model={"vgg":"VGG", "resnet":"ResNet18", "resnet18":"ResNet18", "mobilenet_v3_small":"MobileNetV3-Small"}.get(training["model"],training["model"])
    job=study.get("job",{}); kind=baseline.get("kind","standard")
    stage="Verification" if category=="verification" else "Recipe search" if job.get("kind") in ("recipe_trial","recipe_reference") else "Pilot" if job.get("kind")=="pilot" else "Main study" if job.get("scope")=="main" else "Execution check" if phase=="legacy" else "Unassigned study"
    ranking=baseline.get("ranking") or "l1"
    if kind=="narrow_scratch":treatment="Narrow scratch"+(" (matched "+format(job["ratio"]*100,"g")+"%)" if job.get("ratio") is not None else " (custom widths)")
    elif kind=="dense_continue":treatment="Dense continuation"
    elif pruning:
        treatment=("Random channels" if ranking=="random" else "L1 channels") if pruning["method"]=="channel" else "L1 weight masks"
        treatment+=" "+format(pruning["sparsity"]*100,"g")+"%"
    else:treatment="Compact baseline" if training["model"]=="mobilenet_v3_small" else "Dense baseline"
    role_label={"dense":"Dense reference", "pruned":"Pruned before recovery", "finetuned":"Recovered pruned model"}.get(role,role)
    if role=="dense" and kind=="narrow_scratch":role_label="Scratch-trained narrow model"
    elif role=="dense" and training["model"]=="mobilenet_v3_small":role_label="Compact trained model"
    elif role=="finetuned" and kind=="dense_continue":role_label="Continued dense model"
    elif role=="dense" and pruning:role_label="Dense reference before pruning"
    mag="Pooled" if config["data"].get("magnification")=="all" else config["data"].get("magnification","Unknown")
    recipe=f"{training.get('optimizer','unknown')} / {training.get('scheduler','unknown')} / LR {training.get('learning_rate','unknown')}"
    label=" · ".join([model,stage,treatment,role_label,mag,"S"+str(training.get("seed","?")),phase.title()+" / "+split,recipe,"B="+str(training.get("epochs","?"))+" F="+str(pruning.get("finetune_epochs",0)),"Run "+run_id])
    method='Narrow scratch' if kind=='narrow_scratch' else 'Dense continuation' if kind=='dense_continue' else ('Random channels' if ranking=='random' else 'L1 channels') if pruning.get('method')=='channel' else 'L1 masks' if pruning else 'Baseline'
    ratio=pruning.get('sparsity',job.get('ratio') if kind=='narrow_scratch' else 0)
    percentage=format(ratio*100,'g')+'%' if ratio is not None else 'Matched width'
    state='Pruned' if role=='pruned' else 'Retrained' if role=='finetuned' else 'Trained'
    if role=='dense' and pruning:method='Baseline';percentage='0%'
    if job.get('kind')=='repeat_parent':method='Baseline repeat'
    short_label=' · '.join([model,method,percentage,state])
    return dict(experiment_label=short_label,display_name=label,model_label=model,stage_label=stage,treatment_label=treatment,role_label=role_label,recipe_label=recipe,
        readable_id=re.sub(r"[^a-zA-Z0-9_.-]+","-","__".join([model,stage,treatment,role_label,mag,"S"+str(training.get("seed","?")),phase,split,run_id[-12:]])).lower())


def collect(root):
    records, warnings = [], []
    studies = study_records(root)
    for run in sorted(root.glob("*")):
        if not run.is_dir() or not (run / "config.json").exists():
            continue
        try:
            config = read(run / "config.json")
            data = config["data"]
            # Classify by the configured data path, not an attractive run name.
            path = (data.get("data_root") or "").replace("\\", "/").lower()
            category = "verification" if "/artifacts/" in path else "real" if path else "unknown"
            for phase, folder in (("legacy", run), ("development", run / "development"), ("final", run / "final")):
                for report in sorted(folder.glob("*.metrics.json")):
                    try:
                        m = read(report)
                        im, gm = m.get("image_metrics", {}), m.get("group_metrics", {})
                        benchmark = m.get("benchmark", {})
                        history = []
                        for name in ("train", "finetune"):
                            h = run / (name + ".history.json")
                            if h.exists():
                                history.extend(dict(row, stage=name) for row in read(h).get("epochs", []))
                        rel = str(report.relative_to(root)).replace("\\", "/")
                        role=report.name.removesuffix(".metrics.json")
                        study=studies.get(run.name,{})
                        gpu=study.get('gpu_reports',{}).get(role,study.get("gpu_report"))
                        # Never attach another role/checkpoint's GPU measurement.
                        if gpu and (gpu.get("checkpoint_sha256")!=m.get("checkpoint_sha256") or gpu.get("split")!=m.get("split")):
                            gpu=None
                        inputs=read(run/"inputs.json") if (run/"inputs.json").exists() else {}
                        resource_files={}
                        checkpoint_dir=inputs.get("checkpoint_directory")
                        if checkpoint_dir:
                            for name in ("train","finetune"):
                                resource=Path(checkpoint_dir)/(name+".resources.json")
                                if resource.exists():resource_files[name]=read(resource)
                        phase_result=read(folder/"results.json") if (folder/"results.json").exists() else {}
                        labels=identity(config,run.name,role,phase,m.get("split","unknown"),category,study)
                        prediction=folder/(role+".predictions.json")
                        records.append(dict(id=run.name + "/" + phase + "/" + report.stem,
                            run=run.name, category=category, phase=phase, role=report.name.removesuffix(".metrics.json"),
                            split=m.get("split", "unknown"), model=config["training"]["model"],
                            magnification=data.get("magnification"), baseline=config.get("baseline", {}).get("kind", "standard"),
                            ranking=config.get("baseline", {}).get("ranking"), seed=config["training"].get("seed"),
                            accuracy=im.get("accuracy", m.get("accuracy")), sensitivity=im.get("sensitivity"),
                            specificity=im.get("specificity"), group_balanced=gm.get("balanced_accuracy"),
                            samples=im.get("samples"), groups=gm.get("samples"), matrix=im.get("confusion_matrix"),
                            classes=im.get("classes", ["benign", "malignant"]),
                            latency=benchmark.get("latency_ms", {}).get("median"),
                            device=benchmark.get("runtime", {}).get("device"),
                            macs=benchmark.get("conv_linear_macs_per_image"),
                            config=config, history=history, report=rel, **labels,
                            metrics=m, gpu_metrics=gpu, resources=resource_files,
                            study_id=study.get("study_id"), study_job=study.get("job"), study_cost=study.get("cost"),
                            baseline_budget=phase_result.get("baseline_budget"),
                            report_uri=report.resolve().as_uri(), predictions_uri=prediction.resolve().as_uri() if prediction.exists() else None))
                    except (ValueError, KeyError, TypeError, OSError) as error:
                        warnings.append(str(report) + ": " + str(error))
        except (ValueError, KeyError, TypeError, OSError) as error:
            warnings.append(str(run) + ": " + str(error))
    return records, warnings


def showcase(records, runs):
    """Publish reviewed research points, excluding pilots and software checks."""
    pointer=runs.parent/'baselines/active_study.json'
    if pointer.exists():
        study_id=read(pointer)['study_id']
        if Path(study_id).name!=study_id or '/' in study_id or '\\' in study_id:raise ValueError('Invalid active study')
        ledger_file=runs.parent/'baselines'/study_id/'execution/ledger.json'
        ledger=read(ledger_file) if ledger_file.exists() else {'jobs':{}}
        eligible={k for k,r in ledger['jobs'].items() if r['status']=='completed'}
        return [r for r in records if r['run'] in eligible and r['phase']=='development'
                and r['role'] in (('pruned','finetuned') if r['config'].get('pruning') else
                                 ('finetuned',) if r['config'].get('baseline',{}).get('kind')=='dense_continue' else ('dense',))]
    return reviewed_records(records, runs, allow_unreviewed=True)


def reviewed_records(records, runs, *, allow_unreviewed=False):
    eligible=set()
    for file in sorted((runs.parent/'baselines').glob('*/development/baselines.json')):
        document=read(file)
        for row in document.get('rows',[]):
            if row.get('run_id') and row.get('role') and row.get('phase')=='development':
                eligible.add((row['run_id'],row['role'],row['phase']))
    if eligible or not allow_unreviewed:
        return [r for r in records if (r['run'],r['role'],r['phase']) in eligible]
    return [r for r in records if r['category']=='real' and r['phase']!='legacy' and r['stage_label'] not in ('Pilot','Execution check')]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT / "artifacts/experiments")
    parser.add_argument("--output", type=Path, default=ROOT / "docs/results.html")
    args = parser.parse_args()
    if not args.runs.is_dir():
        parser.error("Saved runs directory does not exist: " + str(args.runs))
    collected, warnings = collect(args.runs)
    records = showcase(collected, args.runs)
    payload = dict(generated=datetime.now(timezone.utc).isoformat(), records=records, warnings=warnings)
    # Keep even hostile report text inside an inert JSON block.
    data = json.dumps(payload, allow_nan=False).replace("<", "\\u003c").replace("&", "\\u0026")
    template = (ROOT / "tools/results_template.html").read_text(encoding="utf-8")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    script=(ROOT / "tools/results_ui.js").read_text(encoding="utf-8")
    content=template.replace("__RESULTS_DATA__", data).replace("__RESULTS_SCRIPT__",script)
    temporary=None
    try:
        with tempfile.NamedTemporaryFile(mode="w",encoding="utf-8",dir=args.output.parent,prefix=args.output.name+".",suffix=".tmp",delete=False) as stream:
            temporary=Path(stream.name)
            stream.write(content)
        temporary.replace(args.output)
    finally:
        if temporary is not None:temporary.unlink(missing_ok=True)
    import sys
    sys.path.insert(0,str(ROOT/"tools"))
    from build_training_tracker import build
    build(args.output.parent/"training_configurations.html",records,args.runs)
    if args.runs.resolve()==(ROOT/'artifacts/experiments').resolve():
        from organize_experiments import publish
        publish(records,args.runs)
    print(f"Built {args.output}: {len(records)} saved reports; {len(warnings)} warnings")


if __name__ == "__main__":
    main()
