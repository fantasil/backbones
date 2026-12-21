from ..block import Block
import torch
import torch.nn as nn

class Stage(nn.Module):

    def __init__(self, in_channels,out_channels,kernel_size,depth,down_stride=2,use_down_sample=True,*args, **kwargs):
        super().__init__(*args, **kwargs)
        self.blks=nn.ModuleList(
            [
                Block(channels=in_channels,kernel_size=kernel_size) for _ in range(depth)
            ]
        )

        self.down_sample=(nn.Conv2d(in_channels=in_channels,out_channels=out_channels,
                                   kernel_size=down_stride,stride=down_stride,
                                   padding=0,dilation=1) if use_down_sample else nn.Identity())

        self.use_down_sample=use_down_sample
        self.down_stride=down_stride

        if not use_down_sample:
            assert in_channels==out_channels,f"[Stage]:Use Down Sample but in_channels!=out_channels not allowed"

    def forward(self,x:torch.Tensor)->torch.Tensor:
        """
        x:[B,H,W,C]
        """
        for blk in self.blks:
            x=blk(x)

        x=x.permute(0,3,1,2).contiguous() #[B,C,H,W]
        if self.use_down_sample:
            K=self.down_stride
            B,C,H,W=x.shape
            pad_h=(K-H%K)%K
            pad_w=(K-W%K)%K
            if pad_h or pad_w:
                x=torch.nn.functional.pad(x,(0,pad_w,0,pad_h))
        x=self.down_sample(x)
        x=x.permute(0,2,3,1).contiguous()
        return x

