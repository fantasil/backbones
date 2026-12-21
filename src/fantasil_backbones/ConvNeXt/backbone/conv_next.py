
from ..stage import Stage
from ..patch import PatchEmbedding
from typing import List
import torch
import torch.nn as nn





class ConvNeXt(nn.Module):

    def __init__(self, channels:List[int],kernel_size:List[int],block_depth:List[int],
                 down_strides:List[int],use_down_samples:List[int],patch_stride=4,*args, **kwargs):
        super().__init__(*args, **kwargs)
        self.tag="ConvNext"
        assert len(channels)>=2,f"[{self.tag}]:bad channels depth"
        num_stage=len(channels)-2
        assert len(kernel_size)==num_stage,f"[{self.tag}]:bad kernel_size depth"
        assert len(block_depth)==num_stage,f"[{self.tag}]:bad block depth"
        assert len(down_strides)==num_stage,f"[{self.tag}]:bad down_stride depth"
        assert len(use_down_samples)==num_stage,f"[self.tag]:bad use_down_samples depth"

        in_channels=channels[1:-1]
        out_channels=channels[2:]

        self.stages=nn.ModuleList(
            [
                Stage(in_channels=in_channels[i],out_channels=out_channels[i],
                      kernel_size=kernel_size[i],depth=block_depth[i],
                      down_stride=down_strides[i],use_down_sample=use_down_samples[i]) for i in range(num_stage)
            ]
        )
        

        self.patch_embed=PatchEmbedding(patch_size=patch_stride,in_channels=channels[0],out_channels=channels[1],)

    

    def forward(self,x:torch.Tensor)->torch.Tensor:
        """
        x:[B,C,H,W]
        """
        x=self._preprocess(x)
        for stage in self.stages:
            x=stage(x)
        return [x] #[B,H,W,C]
            



    def _preprocess(self,x:torch.Tensor)->torch.Tensor:
        """
        x:[B,C,H,W]
        """
        x= self.patch_embed(x)
        return x.permute(0,2,3,1).contiguous() #[B,H,W,C]


        

   