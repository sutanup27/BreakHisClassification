"""Public fresh-process M2 controls on generated images, never research data."""
import copy
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from breakhis import experiments as e
from breakhis.checkpoints import read_checkpoint
from tools.smoke_experiments import unavailable_images


def main():
    from PIL import Image
    prefix='m25-smoke-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'-'+uuid.uuid4().hex[:4]
    work=ROOT/'artifacts'/prefix;work.mkdir();data=work/'Dataset';images=data/'dataset_cancer_v1/classificacao_binaria'
    for label,code,offset in [('benign','B_A',1000),('malignant','M_DC',2000)]:
        directory=images/'40X'/label;directory.mkdir(parents=True)
        for i in range(6):
            image=Image.new('RGB',(28,20));image.putdata([((p*11+i*17+offset)%256,(p*3+i*23+offset//10)%256,(p*7+i*31+offset//20)%256) for p in range(560)])
            image.save(directory/f'SOB_{code}-14-{offset+i}-40-001.png')
    env=dict(os.environ,PYTHONUTF8='1',CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2');commands=[]
    def execute(label,args):
        result=subprocess.run([sys.executable,*map(str,args)],cwd=ROOT,env=env,capture_output=True,text=True,encoding='utf-8',timeout=240)
        (work/(label+'.log')).write_text(result.stdout+'\n'+result.stderr,encoding='utf-8')
        commands.append(dict(label=label,argv=list(map(str,args)),returncode=result.returncode))
        e.write_json(work/'commands.json',commands)
        if result.returncode:raise RuntimeError('Failed '+label+'; '+str(work))
        print('PASS '+label,flush=True)
    manifest=work/'data/manifest.json'
    execute('prepare',['-m','breakhis','prepare-data','--dataset-root',data,'--sources','cancer_binary','--output',manifest.parent,'--seed','101','--workers','1'])
    template=e.load_config(ROOT/'configs/experiments/vgg_baseline.json',device='cpu')
    template.update(schema_version=2,baseline=dict(kind='standard',parent_selection=None,channels=None,topology_checkpoint=None,ranking=None,ranking_seed=None))
    template['data'].update(manifest=str(manifest),data_root=str(images))
    template['training'].update(epochs=1,batch_size=2);template['evaluation'].update(warmup=0,repeats=2)
    rows=e.read_json(manifest)['rows'];runs={}
    def fit(kind,cfg):
        key=prefix+'-'+kind;file=work/(kind+'.json');e.write_json(file,cfg)
        execute(kind,['run_experiment.py','--config',file,'--run-id',key]);runs[kind]=e.RUNS/key
        return runs[kind]
    with unavailable_images(images,[r for r in rows if r['split']=='test'],work/'held-test'):
        parent=fit('parent',copy.deepcopy(template));selection=parent/'development/selection.json'
        cfg=copy.deepcopy(template);cfg['training']['model']='mobilenet_v3_small';fit('compact',cfg)
        for kind,ranking,method in [('l1','l1','channel'),('random','random','channel'),('mask','l1','unstructured')]:
            cfg=copy.deepcopy(template);cfg['baseline'].update(kind='prune_from_parent',parent_selection=str(selection),ranking=ranking,ranking_seed=202 if ranking=='random' else None)
            cfg['pruning']=dict(method=method,sparsity=.5,finetune_epochs=1);fit(kind,cfg)
        topology=Path(e.read_json(runs['l1']/'inputs.json')['checkpoint_directory'])/'prune.pth'
        payload=read_checkpoint(topology)
        cfg=copy.deepcopy(template);cfg['baseline'].update(kind='narrow_scratch',parent_selection=str(selection),channels=payload['architecture_config']['channels'],topology_checkpoint=str(topology));cfg['training']['epochs']=2;fit('scratch',cfg)
        cfg=copy.deepcopy(template);cfg['baseline'].update(kind='dense_continue',parent_selection=str(selection));fit('continue',cfg)
    with unavailable_images(images,[r for r in rows if r['split']!='test'],work/'held-fitting'):
        for kind,run in runs.items():execute('final-'+kind,['run_experiment.py','--run-id',run.name,'--phase','final'])
    e.write_json(work/'summary.json',dict(status='passed',generated_images=True,research_accuracy_claim=False,public_fresh_process=True,
        runs={k:str(v) for k,v in runs.items()},test_unavailable_during_development=True,fitting_unavailable_during_final=True))
    print('Evidence: '+str(work),flush=True)


if __name__=='__main__':main()
