#!/usr/bin/env python
"""train_pretrained.py -- Ext1: run the authors' training.py, but start ResNet-18 from ImageNet weights.

training.py builds the network and then calls initialise_network (He init). Here we wrap that one function
so that the ImageNet weights (torchvision IMAGENET1K_V1) are loaded right after it, for every layer except
the last one (fc). fc keeps its He init, since ISIC has 2 classes and ImageNet has 1000.
Everything else stays as in Part I: data, splits, optimiser, epochs and the ISIC normalisation, so the only
difference from the scratch models is the starting weights. training.py itself is not changed.

Takes the same arguments as training.py. Normally called by run_fold_training.py --pretrained.
Note: the model registry row still says initialisation 'he', because training.py writes it from the config;
train_summary_<tag>.json records pretrained: true.
"""
import runpy
import sys

from torchvision.models import ResNet18_Weights, resnet18

import source.util.training_utils as training_utils

_he_init = training_utils.initialise_network


def init_then_load_imagenet(net, initialisation_method='he'):
    net = _he_init(net, initialisation_method=initialisation_method)
    weights = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1).state_dict()
    weights = {k: v for k, v in weights.items() if not k.startswith('fc.')}
    missing, unexpected = net.load_state_dict(weights, strict=False)
    # only fc should be left out; anything else means the network is not a plain torchvision ResNet-18
    assert not unexpected and all(k.startswith('fc.') for k in missing), (missing, unexpected)
    print('| Loaded ImageNet weights (IMAGENET1K_V1) for every layer except fc', flush=True)
    return net


training_utils.initialise_network = init_then_load_imagenet
sys.argv[0] = 'training.py'
runpy.run_path('training.py', run_name='__main__')
