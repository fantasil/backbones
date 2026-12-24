from ..stage import Stage
from ..patch import (PatchEmbed,PatchMerging)

from typing import List

import torch
import torch.nn as nn


class Swin(nn.Module):

    def __init__(self, num_stage:int,patch_size,in_channels:int,embed_dim:int,num_head:List[int],
                 window_size:List[int],shift_size:List[int],block_depth:List[int],
                 dropout=0.1,*args, **kwargs):
        super().__init__(*args, **kwargs)

        
        assert len(num_head)==num_stage,f"[Swin] bad num_head length"
        assert len(window_size)==num_stage,f"[Swin] bad window_size length"
        assert len(shift_size)==num_stage,f"[Swin] bad shift_size length"
        assert len(block_depth)==num_stage,f"[Swin] bad block_depth length"

        self.patch_embed=PatchEmbed(in_channels=in_channels,out_channels=embed_dim,patch_size=patch_size)

        stage_channels=[embed_dim*2**i for i in range(num_stage)]

        self.stages=nn.ModuleList(
            [
                Stage(embed_dim=stage_channels[i],num_head=num_head[i],
                      window_size=window_size[i],shift_size=shift_size[i],
                      depth=block_depth[i],dropout=dropout
                     ) for i in range(num_stage)
            ]
        )

        merge_channels=stage_channels[0:-1]

        self.patch_merges=nn.ModuleList(
            [
                PatchMerging(in_dim=merge_channels[i]) for i in range(num_stage-1) 
            ]
        )


    def forward(self,x:torch.Tensor,valid_mask:torch.Tensor=None):
        fetures=[]
        x,valid_mask=self.patch_embed(x,valid_mask)
        x,valid_mask=self.stages[0](x,valid_mask)
        fetures.append((x,valid_mask))
        for merge,stage in zip(self.patch_merges,self.stages[1:]):
            x,valid_mask=merge(x,valid_mask)
            x,valid_mask=stage(x,valid_mask)
            fetures.append((x,valid_mask))
        return fetures
        
