"""M4.1: freeze comparison rules and verify physical candidates on saved parents."""
from datetime import datetime,timezone
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from breakhis import experiments as e,experiment_io as io
from breakhis.checkpoints import load_checkpoint
from tools.m3_analysis import mean
from tools.run_m3 import require as require_m3
from tools.m4_candidates import candidate_groups,physical_candidate

OUT=ROOT.parent/'experiment/m4-method-20261206'
REGISTRY=ROOT/'artifacts/baselines/baseline-confirmed-20261201/development/retained_baselines.json'


def frozen(name,value):
    path=OUT/name
    if path.exists():
        if e.read_json(path)!=value:raise ValueError('M4.1 frozen input differs: '+name)
    else:io.write_json(path,value,root=OUT,overwrite=False)


def main():
    import torch
    torch.set_num_threads(2)
    for step in range(1,8):require_m3(step)
    OUT.mkdir(parents=True,exist_ok=True)
    models=e.read_json(REGISTRY)['models'];parents=[]
    for family in ('vgg','resnet18'):
        item=models[family]
        for seed,entry in [(102,item),(103,item['confirmation'])]:
            parents.append(dict(model=family,seed=seed,run_id=entry['run_id'],checkpoint=entry['checkpoint'],
                                checkpoint_sha256=entry['checkpoint_sha256']))
    plan=dict(stage='M4.1',status='comparison_protocol_and_initial_candidate_engine',parents=parents,
        phase='development',scoring_split='training',selection_split='validation',final_test_inference=False,
        deployment_target='CPU resident batch-one forward; CUDA profiled separately',
        variants={
            'A':dict(channel_ranking='magnitude',selection='highest validation accuracy at latency target'),
            'B':dict(channel_ranking='same magnitude candidates as A',selection='same accuracy rule with sensitivity/specificity constraints'),
            'C':dict(channel_ranking='malignant-weighted training gradient; positive-class weight 2',selection='same constraints and accuracy rule as B'),
            'D':dict(channel_ranking='magnitude',allocation_score='training-group mean malignant + worst-quarter malignant + mean benign signed loss damage',selection='lowest training damage among candidates satisfying B constraints and latency target'),
            'E':dict(channel_ranking='first-order activation Taylor reference',selection='latency-aware greedy adaptation with B constraints',implementation_status='reference design; implementation and fidelity review pending'),
            'D_mean':dict(channel_ranking='same magnitude candidates as D',allocation_score='same as D without tail',selection='same constraints as D')},
        constraints=dict(maximum_sensitivity_drop=.01,maximum_specificity_drop=.02,minimum_cpu_speedup=.05,
                         infeasible='Record no feasible candidate; never relax constraints silently'),
        score=dict(malignant_mean_weight=1,malignant_tail_weight=1,benign_mean_weight=1,tail_fraction=.25,
                   aggregation='within magnification, within filename group, across groups; signed deltas retained'),
        proposed_pilot=dict(initial_groups={'vgg':['backbone.conv1','backbone.conv3','backbone.conv5','backbone.conv7'],
                                            'resnet18':['stage1','stage2','stage3','stage4']},fractions=[.125,.25],
                            candidate_budget_per_variant_per_parent=8,short_adaptation_steps=16,full_recovery_epochs=10,
                            seed_policy='Same training order, reset parent and optimizer per candidate; repeat 102/103',
                            calibration_policy='Disjoint training images for adaptation and scoring; no validation gradients',
                            additional_latency_targets=[.15,.25],
                            status='Execution pending measured cost pilot and iterative candidate support'),
        limitations=['M3 did not establish persistent patient-specific vulnerability after recovery',
                     'Initial candidate engine accepts dense parents only; iterative narrow-parent support is pending',
                     'Image/group, uniform/adaptive and fixed/recomputed ablations remain required M4 work',
                     'Published class-aware comparator/fidelity assessment remains required before novelty claims',
                     'These checks establish valid surgery and selection rules, not predictive superiority'],
        sources=[dict(title='Importance Estimation for Neural Network Pruning',url='https://openaccess.thecvf.com/content_CVPR_2019/html/Molchanov_Importance_Estimation_for_Neural_Network_Pruning_CVPR_2019_paper.html'),
                 dict(title='NetAdapt: Platform-Aware Neural Network Adaptation',url='https://www.ecva.net/papers/eccv_2018/papers_ECCV/html/Tien-Ju_Yang_NetAdapt_Platform-Aware_Neural_ECCV_2018_paper.php')])
    frozen('config.json',plan)
    frozen('implementation.json',dict(controller_sha256=e.digest(Path(__file__)),candidate_sha256=e.digest(ROOT/'tools/m4_candidates.py'),
        baseline_registry_sha256=e.digest(REGISTRY),m3_completion_sha256=e.digest(ROOT.parent/'experiment/m3-vulnerability-20261206/completion.json')))
    results=[]
    for parent in parents:
        path=Path(parent['checkpoint'])
        if e.digest(path)!=parent['checkpoint_sha256']:raise ValueError('Changed M4 parent')
        model,payload=load_checkpoint(path,'cpu');model.eval()
        source={k:v.clone() for k,v in model.state_dict().items()}
        generator=torch.Generator().manual_seed(202)
        x=torch.randn((2,3,224,224),generator=generator)
        for group in candidate_groups(model,parent['model']):
            candidate,metadata=physical_candidate(model,parent['model'],group,.125)
            candidate.eval()
            output=candidate(x)
            if tuple(output.shape)!=(2,2) or not torch.isfinite(output).all():raise ValueError('Invalid physical forward')
            # Backward verifies dependency paths remain trainable, not just shape compatible.
            output.sum().backward()
            if not all(p.grad is None or torch.isfinite(p.grad).all() for p in candidate.parameters()):
                raise ValueError('Nonfinite physical-candidate gradients')
            if any(not torch.equal(v,model.state_dict()[k]) for k,v in source.items()):raise ValueError('Dense parent mutated')
            results.append(dict(parent=parent['run_id'],seed=parent['seed'],**metadata,
                                forward_shape=list(output.shape),backward_finite=True,parent_unchanged=True))
            del candidate,output
        if e.digest(path)!=parent['checkpoint_sha256']:raise ValueError('Parent checkpoint changed on disk')
        del model,payload,source
    if len(results)!=40:raise ValueError('Expected 40 dependency-group checks across four parents')
    io.write_json(OUT/'physical_verification.json',dict(checks=results,images='synthetic tensors only',real_data_inference=False),root=OUT)
    io.write_json(OUT/'verification/M4_1.json',dict(status='verified',verified_at=datetime.now(timezone.utc).isoformat(),
        parents=4,physical_candidates=40,source_unchanged=True,final_test_inference=False,
        outputs={n:e.digest(OUT/n) for n in ('config.json','implementation.json','physical_verification.json')}),root=OUT)
    io.write_json(OUT/'progress.json',dict(stage='M4.1',status='verified',next='M4.2 measured pilot and iterative narrow-parent candidate support'),root=OUT)
    print('M4.1 VERIFIED: four frozen parents, 40 physical candidates, forward/backward and source-preservation checks',flush=True)


if __name__=='__main__':main()
