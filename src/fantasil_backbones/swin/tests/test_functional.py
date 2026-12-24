
from fantasil_backbones.swin.functional.window import (window_partition,window_reserve)
from fantasil_backbones.swin.functional.shift import build_cyclic_shift_mask
from fantasil_backbones.swin.functional.position import build_relative_position_index

import torch
import torch.nn as nn


def test_window():
    x=torch.randn([2,32,64,8])
    out=window_partition(x,window_size=8)

    assert out.shape==(64,64,8)
    rx=window_reserve(out,batch_size=2,height=32,width=64,window_size=8)
    assert (x.shape==rx.shape)
    assert (x.equal(rx))

def test_cyclic_shift_mask():
    device="cpu"
    cyclic_mask_1=build_cyclic_shift_mask(height=4,width=4,window_size=4,shift_size=(2,2),device="cpu")
    assert cyclic_mask_1 is None
    

    cyclic_mask_2=build_cyclic_shift_mask(height=8,width=8,window_size=4,shift_size=(2,2),device="cpu")

    x1=torch.zeros([4,4],dtype=torch.int8,device=device).flatten(0) #[16]
    mask1=(x1[:,None]==x1[None,:]).unsqueeze(0) #[1,16,16]
    assert mask1.shape==(1,16,16)

    x2=torch.full([4,4],fill_value=1,dtype=torch.int8,device=device) #[4,4]
    x2[:,2:]=2
    x2=x2.flatten(start_dim=0,end_dim=-1)
    mask2=(x2[:,None]==x2[None,:]).unsqueeze(0) #[1,16,16]
    assert mask2.shape==(1,16,16)

    x3=torch.full([4,4],fill_value=3,dtype=torch.int8,device=device) #[4,4]
    x3[2:,:]=6
    x3=x3.flatten(start_dim=0,end_dim=-1) #[16]
    mask3=(x3[:,None]==x3[None,:]).unsqueeze(0) #[1,16,16]
    assert mask3.shape==(1,16,16)

    x4=torch.full([4,4],fill_value=4,dtype=torch.int8,device=device) #[4,4]
    x4[:2,2:]=5
    x4[2:,:2]=7
    x4[:2,:2]=8
    x4=x4.flatten(start_dim=0,end_dim=-1) #[16]
    mask4=(x4[:,None]==x4[None,:]).unsqueeze(0) #[1,16,16]
    assert mask4.shape==(1,16,16)

    cyclic_mask_3=torch.cat([mask1,mask2,mask3,mask4],dim=0) #[4,16,16]
    assert cyclic_mask_3.shape==(4,16,16)

    assert cyclic_mask_2.equal(cyclic_mask_3)

def test_cyclic_shift():

    x=torch.randn([2,32,64,8])
    roll_x=torch.roll(x,shifts=(-4,-4),dims=(1,2))
    reverse_x=torch.roll(roll_x,shifts=(4,4),dims=(1,2))
    assert x.equal(reverse_x)
    assert x.equal(torch.roll(x,shifts=(0,0),dims=(1,2)))

def test_relative_position_index():

    indices=build_relative_position_index(window_size=4)
    #
    ys=torch.tensor(data=[0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3],dtype=torch.int8) 
    xs=torch.tensor(data=[0,1,2,3,0,1,2,3,0,1,2,3,0,1,2,3],dtype=torch.int8)
    assert xs.shape==(16,) and ys.shape==(16,)

    y_combine=(ys[:,None]-ys[None,:])
    y_combine+=3
    y_combine*=(2*4-1)
    assert y_combine.shape==(16,16)

    x_combine=(xs[:,None]-xs[None,:])
    x_combine+=3
    assert x_combine.shape==(16,16)

    table=x_combine+y_combine

    assert table.shape==(16,16)
    assert indices.equal(table)

    assert torch.all(indices.diag() == (4-1)*(2*4-1+1))
    assert indices.min() == 0
    assert indices.max() == (2*4-1)**2-1
    assert torch.all(indices + indices.T == 48)

    



