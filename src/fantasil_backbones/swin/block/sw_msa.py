import torch
import torch.nn as nn

from fantasil_libs.attentions.attens import PytorchAttentionWrapper
from fantasil_backbones.swin.functional.window import (window_partition,window_reserve)


class SWMsa(nn.Module):

    def __init__(self, embed_dim,num_head,window_size,shift_size,dropout=0.1,*args, **kwargs):
        super().__init__(*args, **kwargs)
        self.norm_1=nn.LayerNorm(embed_dim)
        self.atten=PytorchAttentionWrapper(embed_dim,num_head,dropout)
        self.norm_2=nn.LayerNorm(embed_dim)
        self.mlp=nn.Sequential(
            nn.Linear(embed_dim,4*embed_dim),
            nn.GELU(),
            nn.Linear(4*embed_dim,embed_dim)
        )
        self.relative_position_bias_table=nn.Parameter(
            torch.zeros((2*window_size-1)**2,num_head)
        )
        self.window_size=window_size
        self.shift_size=shift_size
        self.num_head=num_head
        self._init_weight()

    def forward(self,x:torch.Tensor,atten_mask:torch.Tensor,relative_position_index:torch.Tensor):
        B,H,W,C=x.shape
        x=self._preprocess(x)
        atten_bias=self._build_relative_position_bias(relative_position_index)

        residual=x
        x=residual+self.atten(query=self.norm_1(x),atten_mask=atten_mask,atten_bias=atten_bias)

        residual=x
        x=residual+self.mlp(self.norm_2(x))

        x=self._postprocess(x,B,H,W)
        return x        


    def _preprocess(self,x:torch.Tensor):
        """
        roll
        window-partition
        """
        _,H,W,_=x.shape
        M=self.window_size
        SH,SW=self.shift_size
        if H>M or W>M: #至少有一个维度>M，才进行roll
            x=torch.roll(x,(-SH,-SW),dims=(1,2))
        x=window_partition(x,window_size=self.window_size)
        return x

    def _postprocess(self,x:torch.Tensor,B,H,W):
        """
        window-reparition
        re-roll
        """
        M=self.window_size
        SH,SW=self.shift_size
        x=window_reserve(x,batch_size=B,height=H,width=W,window_size=self.window_size)
        if H>M or W>M:
            x=torch.roll(x,(SH,SW),dims=(1,2))
        return x

    def _build_relative_position_bias(self,relative_position_index:torch.Tensor)->torch.Tensor:
        """
        relative_position_index:[M^2,M^2]
        """
        M=self.window_size
        H=self.num_head
        bias=self.relative_position_bias_table[
            relative_position_index
        ] #[M^2,M^2,H]
        bias=bias.view(M**2,M**2,H).permute(2,0,1).contiguous() #[H,M^2,M^2]
        return bias

    def _init_weight(self,):
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

        for m in [self.norm_1,self.norm_2]:
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

        for m in self.mlp:
            if isinstance(m,nn.Linear):
                nn.init.trunc_normal_(m.weight,std=0.02)
                nn.init.zeros_(m.bias)