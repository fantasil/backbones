from ..block import Block
import torch
import torch.nn as nn

class Stage(nn.Module):

    def __init__(self, channels,kernel_size,depth,*args, **kwargs):
        super().__init__(*args, **kwargs)
        self.blks=nn.ModuleList(
            [
                Block(channels,kernel_size) for _ in range(depth)
            ]
        )

    def forward(self,x:torch.Tensor)->torch.Tensor:
        """
        x:[B,H,W,C]
        """
        for blk in self.blks:
            x=blk(x)
        return x

