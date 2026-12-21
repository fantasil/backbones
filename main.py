from src.fantasil_backbones import Cifar10_CNN_Net
from src.fantasil_backbones import ConvNeXt
from src.fantasil_backbones import Resnet
import torch
from typing import List

def test_shape():
    x=torch.rand([1,3,32,32],dtype=torch.float,device="cpu")
    # channels=[96,256,384,768]
    # kernel_size=[3,3,3,3]
    # block_depth=[3,3,9,3]
    # backbone=ConvNeXt(channels,kernel_size,block_depth,patch_kernel_size=2,patch_stride=2)
    # logits:torch.Tensor=backbone(x)
    # print(logits.shape)
    patch_size=2
    in_channels=3
    kernel_sizes=[3,3,3]
    embed_dims=[64,128,256,256]
    block_depth=[3,6,3]
    down_strides=[2,2,2]
    use_down_samples=[True,True,False]

    conv_next=ConvNeXt(
        channels=[3,64,128,256,256],
        kernel_size=[3,3,3],
        block_depth=[3,9,6],
        down_strides=[2,2,2],
        use_down_samples=[True,True,False],
        patch_stride=2
    )

    fts:List[torch.Tensor]=conv_next(x)

    print(fts[-1].shape)


test_shape()