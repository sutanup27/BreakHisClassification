"""Explicit ImageNet feature transfer into the repository's custom VGG.

Its eight Conv/BN widths match VGG11-BN; its pooling layout and classifier do not.
Only Conv/BN states are adapted. Bias-free custom convolutions fold source biases
into BN running means, preserving the corresponding evaluation block function.
"""
import torch
from torch import nn


def initialize_vgg_features(model, state=None):
    if state is None:
        from torchvision.models import VGG11_BN_Weights
        state=VGG11_BN_Weights.IMAGENET1K_V1.get_state_dict(progress=True,check_hash=True)
    source=[i for i in range(40) if f'features.{i}.weight' in state and state[f'features.{i}.weight'].ndim==4]
    convs=[m for m in model.backbone if isinstance(m,nn.Conv2d)]
    norms=[m for m in model.backbone if isinstance(m,nn.BatchNorm2d)]
    if len(source)!=len(convs) or len(convs)!=len(norms):raise ValueError('VGG ImageNet block count differs')
    with torch.no_grad():
        for index,conv,bn in zip(source,convs,norms):
            weight=state[f'features.{index}.weight']
            if conv.weight.shape!=weight.shape:raise ValueError('VGG pretrained channel widths differ')
            conv.weight.copy_(weight)
            # Official older VGG checkpoints predate num_batches_tracked.
            # It is a fresh non-learned counter, not missing learned weights.
            values={k:state.get(f'features.{index+1}.{k}',torch.zeros_like(v))
                    if k=='num_batches_tracked' else state[f'features.{index+1}.{k}']
                    for k,v in bn.state_dict().items()}
            bn.load_state_dict(values)
            bn.running_mean.sub_(state[f'features.{index}.bias'])
    return model
