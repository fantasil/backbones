from fantasil_backbones.swin.stage import Stage

import torch
import torch.nn as nn

import random
def test_stage():

    B,C,H,W=2,32,31,65

    x=torch.randn([B,H,W,C],requires_grad=True)
    valid_mask=torch.ones([B,H,W],dtype=torch.bool)
    stage=Stage(32,num_head=8,window_size=4,shift_size=(2,2),depth=2)

    output,output_valid_mask=stage.forward(x,valid_mask=valid_mask)

    assert output.shape==(2,31,65,32) 
    assert output_valid_mask.shape==(2,31,65)
    assert output_valid_mask.equal(valid_mask)

    loss=output.square().mean()

    loss.backward()

    assert x.grad is not None

    for name,param in stage.named_parameters():
        assert param.requires_grad,name
        assert param.grad is not None,name
        assert torch.isfinite(param.grad).all(),name

def test_stage_2():

    B,C,H,W=2,32,4,4

    x=torch.randn([B,H,W,C],requires_grad=True)
    valid_mask=torch.ones([B,H,W],dtype=torch.bool)
    stage=Stage(32,num_head=8,window_size=4,shift_size=(2,2),depth=2)

    output,output_valid_mask=stage.forward(x,valid_mask=valid_mask)

    assert output.shape==(2,4,4,32) 
    assert output_valid_mask.shape==(2,4,4)
    assert output_valid_mask.equal(valid_mask)

    loss=output.square().mean()

    loss.backward()

    assert x.grad is not None

    for name,param in stage.named_parameters():
        assert param.requires_grad,name
        assert param.grad is not None,name
        assert torch.isfinite(param.grad).all(),name


def test_pad_crop():

    B,H,W,C=2,53,27,32

    x=torch.randn([B,H,W,C],requires_grad=True)
    valid_mask=torch.zeros([B,H,W],dtype=torch.bool)

    random.seed(42)
    i=random.randint(0,H)
    j=random.randint(0,W)

    valid_mask[:,:i,:j]=True

    stage=Stage(32,8,4,(2,2),2)

    pad_x,pad_mask=stage._pad(x,valid_mask)

    assert pad_x.shape==(2,56,28,32) and pad_mask.shape==(2,56,28)

    crop_x=stage._crop(pad_x,H,W)

    crop_mask=pad_mask[:,:H,:W]

    assert crop_x.equal(x)
    assert crop_mask.equal(valid_mask)