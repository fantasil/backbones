from fantasil_backbones.swin.patch import (PatchEmbed,PatchMerging)

import torch
import torch.nn as nn


def test_patch_embed():
    B,C,H,W=2,32,31,45

    pe=PatchEmbed(in_channels=C,out_channels=2*C,patch_size=2)

    x=torch.randn([B,C,H,W],requires_grad=True)

    valid_mask=torch.zeros([B,H,W],dtype=torch.bool)
    valid_mask[:,:(H-1),:(W-1)]=True

    output,valid_mask=pe.forward(x,valid_mask)

    assert output.shape==(2,16,23,64)
    
    excepted_valid_mask=torch.zeros([B,16,23],dtype=torch.bool)
    excepted_valid_mask[:,:-1,:-1]=True

    assert excepted_valid_mask.equal(valid_mask)

    loss=output.square().mean()

    print(output.requires_grad)
    print(output.grad_fn)

    print(pe.conv.weight.requires_grad)
    print(pe.conv.weight.grad_fn)
    loss.backward()

    assert pe.conv.weight.grad is not None
    assert pe.conv.bias.grad is not None
    assert x.grad is not None
    
    for name, param in pe.named_parameters():
        assert param.requires_grad, name
        assert param.grad is not None, name
        assert torch.isfinite(param.grad).all(), name



def test_regular_patch_merge():
    B,H,W,C=2,32,64,16

    x=torch.randn([B,H,W,C],requires_grad=True)
    valid_mask=torch.ones([B,H,W],dtype=torch.bool)

    pm=PatchMerging(C)

    output,next_mask=pm.forward(x,valid_mask)

    assert output.shape==(2,16,32,32) and next_mask.shape==(2,16,32)

    assert next_mask.bool().all()

    loss=output.square().mean()

    loss.backward()

    assert x.grad is not None
    assert torch.isfinite(x.grad).all()

    for name,param in pm.named_parameters():
        assert param.requires_grad,name
        assert param.grad is not None,name
        assert torch.isfinite(param.grad).all(),name

def test_non_regular_patch_merge():

    B,H,W,C=2,31,45,16
    x=torch.randn([B,H,W,C],requires_grad=True)
    valid_mask=torch.zeros([B,H,W],dtype=torch.bool)
    valid_mask[:,:(H-1),:(W-1)]=True

    pm=PatchMerging(C)

    output,next_mask=pm.forward(x,valid_mask)

    assert output.shape==(2,16,23,32) and next_mask.shape==(2,16,23)

    assert next_mask[:,:-1,:-1].bool().all()
    assert not next_mask[:,-1:,:].bool().any()
    assert not next_mask[:,:,-1:].bool().any()

    loss=output.square().mean()

    loss.backward()

    assert x.grad is not None

    for name,param in pm.named_parameters():
        assert param.requires_grad,name
        assert param.grad is not None,name
        assert torch.isfinite(param.grad).all(),name