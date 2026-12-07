from src.fantasil_backbones import Cifar10_CNN_Net
from src.fantasil_backbones import ConvNeXt

import torch


def test_shape():
    x=torch.rand([1,3,32,32],dtype=torch.float,device="cpu")
    channels=[96,256,384,768]
    kernel_size=[3,3,3,3]
    block_depth=[3,3,9,3]
    backbone=ConvNeXt(channels,kernel_size,block_depth,patch_kernel_size=2,patch_stride=2)
    logits:torch.Tensor=backbone(x)
    print(logits.shape)

test_shape()