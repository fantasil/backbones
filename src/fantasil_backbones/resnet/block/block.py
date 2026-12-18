import torch
import torch.nn as nn

class Block(nn.Module):

    def __init__(self, embed_dim,kernel_size,*args, **kwargs):
        super().__init__(*args, **kwargs)
        assert kernel_size%2==1,"[Block]:bad kernel size"
        padding=kernel_size//2
        self.norm_1=nn.LayerNorm(embed_dim)
        self.conv_1=nn.Conv2d(in_channels=embed_dim,out_channels=embed_dim,kernel_size=kernel_size,stride=1,padding=padding,dilation=1)
        self.act=nn.ReLU()
        self.norm_2=nn.LayerNorm(embed_dim)
        self.conv_2=nn.Conv2d(in_channels=embed_dim,out_channels=embed_dim,kernel_size=kernel_size,stride=1,padding=padding,dilation=1)

    def forward(self,x:torch.Tensor):
        """
        x:[B,C,H,W]
        """
        residual=x
        x=x.permute(0,2,3,1).contiguous() #[B,H,W,C]
        x=self.norm_1(x)
        x=x.permute(0,3,1,2).contiguous() #[B,C,H,W]
        x=residual+self.act(self.conv_1(x))
        residual=x
        x=x.permute(0,2,3,1).contiguous()
        x=self.norm_2(x)
        x=x.permute(0,3,1,2).contiguous()
        x=residual+self.conv_2(x)
        return x

