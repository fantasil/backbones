from fantasil_libs.utils.mlp import MLP

import torch
import torch.nn as nn


class Block(nn.Module):

    def __init__(self,channels,kernel_size, dropout=0.0,*args, **kwargs):
        super().__init__(*args, **kwargs)
        padding=kernel_size//2
        self.depthwise_conv=nn.Conv2d(in_channels=channels,out_channels=channels,kernel_size=kernel_size,padding=padding,groups=channels)
        self.norm=nn.LayerNorm(channels)
        self.mlp=nn.Sequential(
            nn.Linear(channels,4*channels),
            nn.ReLU(),
            nn.Linear(4*channels,channels),
        )
        self.layer_scale=nn.Parameter(torch.full([channels],fill_value=1e-6,dtype=torch.float))
        self.dropout=nn.Dropout(dropout)
        
    def forward(self,x:torch.Tensor)->torch.Tensor:
        """
        x:[B,H,W,C]
        """
        residual=x
        x=self.norm(x)
        x=x.permute(0,3,1,2).contiguous() #[B,C,H,W]
        x=self.depthwise_conv(x)
        x=x.permute(0,2,3,1).contiguous() #[B,H,W,C]
        x=self.mlp(x)
        x=residual+self.dropout(self.layer_scale*x)
        return x

    # class Block(nn.Module):

    #     def __init__(self, channels,kernel_size,dropout=0.1,*args, **kwargs):
    #         super().__init__(*args, **kwargs)
    #         assert kernel_size%2==1,f"[Block]:back kernel_size:{kernel_size}"
    #         padding=kernel_size//2
    #         self.depthwise_conv=nn.Conv2d(in_channels=channels,out_channels=channels,kernel_size=kernel_size,padding=padding,groups=channels)
    #         self.norm=nn.LayerNorm(channels)
    #         self.mlp=nn.Sequential(
    #             nn.Linear(channels,4*channels),
    #             nn.ReLU(),
    #             nn.Linear(4*channels,channels),
    #             nn.Dropout(dropout)
    #         )
    #         self.dropout=nn.Dropout(dropout)
    #         self.layer_scale=nn.Parameter(torch.full([channels],fill_value=1e-6,dtype=torch.float))

    #     def forward(self,x:torch.Tensor)->torch.Tensor:
    #         """
    #         x:[B,C,H,W]
    #         """
    #         residual=x
    #         x=x.permute(0,2,3,1).contiguous() #[B,H,W,C]
    #         x=self.norm(x)
    #         x=x.permute(0,3,1,2).contiguous() #[B,C,H,W]
    #         x=self.depthwise_conv(x)
    #         x=residual+self.dropout(self.layer_scale(self.mlp(x)))
    #         return x


