import torch
import torch.nn as nn


class PatchEmbedding(nn.Module):

    def __init__(self, patch_size:int,in_channels,out_channels,*args, **kwargs):
        super().__init__(*args, **kwargs)

        self.conv=nn.Conv2d(in_channels=in_channels,out_channels=out_channels,kernel_size=patch_size,stride=patch_size,padding=0,dilation=1)
        self.patch_size=patch_size


    def forward(self,x:torch.Tensor):
        """
        x:[B,C,H,W]
        """
        _,_,H,W=x.shape
        K=self.patch_size
        pad_h=(K-H%K)%K
        pad_w=(K-W%K)%K

        if pad_h or pad_w:
            x=nn.functional.pad(x,(0,pad_w,0,pad_h))

        x=self.conv(x)
        return x