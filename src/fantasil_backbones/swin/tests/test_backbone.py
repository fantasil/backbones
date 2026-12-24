from fantasil_backbones.swin.backbone import Swin

import torch
import torch.nn as nn

def test_backbone():

    B,C,H,W=2,3,31,63

    x=torch.randn([B,C,H,W],requires_grad=True)
    valid_mask=torch.ones([B,H,W],dtype=torch.bool)

    backbone=Swin(num_stage=4,patch_size=2,in_channels=3,embed_dim=64,
                num_head=[2,4,8,16],window_size=[4,4,4,4],shift_size=[(2,2),(2,2),(2,2),(2,2)],
                block_depth=[2,2,6,2],dropout=0.1)

    features=backbone.forward(x,valid_mask)

    output_shape=[
        (2,16,32,64),
        (2,8,16,128),
        (2,4,8,256),
        (2,2,4,512)
    ]

    output_valid_mask_shape=[
        (2,16,32),
        (2,8,16),
        (2,4,8),
        (2,2,4)
    ]

    for i,(state,valid_mask) in enumerate(features):
        assert state.shape==output_shape[i]
        assert valid_mask.shape==output_valid_mask_shape[i]

    last_state:torch.Tensor=features[-1][0]

    loss=last_state.square().mean()

    loss.backward()

    assert x.grad is not None

    for name,param in backbone.named_parameters():
        assert param.requires_grad,name
        assert param.grad is not None,name
        assert torch.isfinite(param.grad).all(),name