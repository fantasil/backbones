from fantasil_backbones.swin.block import (WMsa,SWMsa)
import torch
import torch.nn as nn

from fantasil_backbones.swin.functional.position import build_relative_position_index

def test_msa_with_single_window():
    """
    单window下的表现
    """

    x=torch.randn([2,4,4,16],requires_grad=True)

    w_msa=WMsa(
        embed_dim=16,num_head=4,window_size=4,dropout=0.0
    )

    indices=build_relative_position_index(window_size=4)

    w_out:torch.Tensor=w_msa(x,atten_mask=None,relative_position_index=indices)

    assert w_out.shape==x.shape

    sw_msa=SWMsa(
        embed_dim=16,num_head=4,window_size=4,shift_size=(2,2),dropout=0.0
    )

    sw_msa.load_state_dict(w_msa.state_dict())

    sw_out:torch.Tensor=sw_msa(x,atten_mask=None,relative_position_index=indices)

    assert sw_out.shape==x.shape #
    assert w_out.allclose(sw_out) #相同的参属下，结果是否一致

    loss=sw_out.square().mean()
    loss.backward()

    assert x.grad is not None # x可以收到梯度
    assert torch.isfinite(x.grad).all() #梯度不应该含有nan,inf

    for name, param in sw_msa.named_parameters(): #对于sw_msa中组件的梯度同样如此
        assert param.grad is not None, name
        assert torch.isfinite(param.grad).all(), name


def test_w_msa():

    x=torch.randn([2,32,32,16],requires_grad=True)
    
    w_msa=WMsa(
        embed_dim=16,num_head=4,window_size=4,dropout=0.0
    )

    indices=build_relative_position_index(4)
    out=w_msa.forward(x,atten_mask=None,relative_position_index=indices)

    assert x.shape==out.shape
    
    loss=out.square().mean()
    loss.backward()

    assert x.grad is not None
    assert torch.isfinite(x.grad).all() 

    for name,param in w_msa.named_parameters():
        assert param.grad is not None,name
        assert torch.isfinite(param.grad).all(),name

def test_sw_msa():

    x=torch.randn([2,32,32,16],requires_grad=True)
    
    sw_msa=SWMsa(
        embed_dim=16,num_head=4,window_size=4,shift_size=(2,2),dropout=0.0
    )

    indices=build_relative_position_index(4)
    out=sw_msa.forward(x,atten_mask=None,relative_position_index=indices)

    assert x.shape==out.shape
    
    loss=out.square().mean()
    loss.backward()

    assert x.grad is not None
    assert torch.isfinite(x.grad).all() 

    for name,param in sw_msa.named_parameters():
        assert param.grad is not None,name
        assert torch.isfinite(param.grad).all(),name