# Adapted from Pytorch_Retinaface, https://github.com/biubug6/Pytorch_Retinaface
# Copyright (c) 2019 biubug6. Licensed under the MIT License (see THIRD_PARTY_NOTICES.md).
# config.py

cfg_mnet = {
    'name': 'mobilenet0.25',
    'pretrain': True,
    'return_layers': {'stage1': 1, 'stage2': 2, 'stage3': 3},
    'in_channel': 32,
    'out_channel': 64
}

cfg_re50 = {
    'name': 'Resnet50',
    'pretrain': True,
    'return_layers': {'layer2': 1, 'layer3': 2, 'layer4': 3},
    'in_channel': 256,
    'out_channel': 256
}

