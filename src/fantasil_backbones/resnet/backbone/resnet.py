from ..stage import Stage
from ..patch import PatchEmbedding

import torch
import torch.nn as nn

from typing import List



class Resnet(nn.Module):

    def __init__(self, patch_size,in_channels,kernel_sizes:List[int],embed_dims:List[int],block_depth:List[int],down_strides:List[int],use_down_smaples:List[bool],*args, **kwargs):
        super().__init__(*args, **kwargs)

        num_stage=len(block_depth)
        assert len(embed_dims)==num_stage+1,f"bad config"
        assert len(kernel_sizes)==num_stage,f"bad config"
        assert len(down_strides)==num_stage,f"bad config"
        assert len(use_down_smaples)==num_stage,f"bad config"

        self.patch_embed=PatchEmbedding(patch_size=patch_size,in_channels=in_channels,out_channels=embed_dims[0])

        self.stages=nn.ModuleList(
            [
                Stage(in_channels=embed_dims[i],out_channels=embed_dims[i+1],
                      kernel_size=kernel_sizes[i],
                      depth=block_depth[i],
                      down_stride=down_strides[i],
                      use_down_sample=use_down_smaples[i]
                ) for i in range(num_stage)
            ]
        )


        

    def forward(self,x:torch.Tensor):
        x=self.patch_embed(x)

        
        for stage in self.stages:
            x=stage(x)

        return [x]