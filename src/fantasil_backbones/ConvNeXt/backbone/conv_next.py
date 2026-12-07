
from ..stage import Stage
from typing import List
import torch
import torch.nn as nn


class DownSample(nn.Module):
    def __init__(self,in_channels,out_channels, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.norm=nn.LayerNorm(in_channels)
        self.conv=nn.Conv2d(in_channels=in_channels,out_channels=out_channels,kernel_size=2,stride=2)
        


    def forward(self,x:torch.Tensor)->torch.Tensor:
        """
        x:[B,H,W,C]
        """
        x=self.norm(x)
        x=x.permute(0,3,1,2).contiguous()
        x=self.conv(x)
        x=x.permute(0,2,3,1).contiguous()
        return x


class ConvNeXt(nn.Module):

    def __init__(self, channels:List[int],kernel_size:List[int],block_depth:List[int],patch_kernel_size=4,patch_stride=4,*args, **kwargs):
        super().__init__(*args, **kwargs)

        assert len(channels)==len(kernel_size) and len(channels)==len(block_depth),f"[ConvNeXt] bad parameters"
        stage_depth=len(channels)

        self.stages=nn.ModuleList(
            [
                Stage(channels[i],kernel_size[i],block_depth[i]) for i in range(stage_depth)
            ]
        )

        in_channels=channels[:-1]
        out_channels=channels[1:]
        self.downsample=nn.ModuleList(
            [
                DownSample(in_channels[i],out_channels[i]) for i in range(stage_depth-1)
            ]
        )

        self.patch_conv=nn.Conv2d(3,channels[0],kernel_size=patch_kernel_size,stride=patch_stride)
        self.patch_norm=nn.LayerNorm(channels[0])

    

    def forward(self,x:torch.Tensor)->torch.Tensor:
        """
        x:[B,C,H,W]
        """
        x=self._preprocess(x)
        for stage ,downsample in zip(self.stages[:-1],self.downsample):
            x=stage(x)
            x=downsample(x)
        x=self.stages[-1](x)
        return [x]
            



    def _preprocess(self,x:torch.Tensor)->torch.Tensor:
        return self._patch_embedding(x)

    def _patch_embedding(self,x:torch.Tensor)->torch.Tensor:
        """
        [B,C,H,W]
        """
        x=self.patch_conv(x)  #[B,C,H/4,W/4]
        x=x.permute(0,2,3,1).contiguous() #[B,H',W',C]
        x=self.patch_norm(x)  #
        return x
        

   