from src.fantasil_backbones import Cifar10_CNN_Net
from src.fantasil_backbones import ConvNeXt
from src.fantasil_backbones import Resnet
import torch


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

    resnet=Resnet(
        patch_size=patch_size,
        in_channels=in_channels,
        kernel_sizes=kernel_sizes,
        embed_dims=embed_dims,
        block_depth=block_depth,
        down_strides=down_strides,
        use_down_smaples=use_down_samples
    )

    ft:torch.Tensor=resnet(x)

    print(ft.shape)


test_shape()