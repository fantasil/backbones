from ..block import Block

import torch
import torch.nn as nn

class Stage(nn.Module):

    def __init__(self, in_channels,out_channels,kernel_size,depth,down_stride,use_down_sample=True,*args, **kwargs):
        super().__init__(*args, **kwargs)

        self.blks=nn.ModuleList(
            [
                Block(embed_dim=in_channels,kernel_size=kernel_size) for _ in range(depth)
            ]
        )
        self.down_sample=(nn.Conv2d(in_channels=in_channels,out_channels=out_channels,
                                    kernel_size=down_stride,
                                    stride=down_stride,
                                    padding=0) 
                                    if use_down_sample else nn.Identity())
        self.down_stride=down_stride
        self.use_down_sample=use_down_sample

    def forward(self,x:torch.Tensor):

        for blk in self.blks:
            x=blk(x)

        if self.use_down_sample:
            _,_,H,W=x.shape
            K=self.down_stride
            pad_h=(K-H%K)%K
            pad_w=(K-W%K)%K

            if pad_h or pad_w:
                x=torch.nn.functional.pad(x,(0,pad_w,0,pad_h))

        x=self.down_sample(x)
        return x