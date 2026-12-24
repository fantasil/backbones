
import torch
import torch.nn as nn

class PatchMerging(nn.Module):
    def __init__(self, in_dim:int,*args, **kwargs):
        super().__init__(*args, **kwargs)
        self.norm=nn.LayerNorm(4*in_dim)
        self.proj=nn.Linear(4*in_dim,2*in_dim)
        self._init_weight()
        
    def forward(self,x:torch.Tensor,valid_mask):
        """
        x:[B,H,W,C]
        """
        x,valid_mask=self._pad(x,valid_mask)
        x=self._merge_data(x)
        if valid_mask is not None:
            valid_mask=self._merge_mask(valid_mask)
        x=self.proj(self.norm(x))
        return  x,valid_mask

    def _pad(self,x:torch.Tensor,valid_mask:torch.Tensor):

        B,H,W,C=x.shape

        pad_h=H%2
        pad_w=W%2

        x=torch.nn.functional.pad(x,(0,0,0,pad_w,0,pad_h))
        if valid_mask is not None:
            valid_mask=torch.nn.functional.pad(valid_mask,(0,pad_w,0,pad_h),value=False)
        return x,valid_mask

    def _merge_data(self,x:torch.Tensor):
        x0 = x[:, 0::2, 0::2,...]  # Top-Left
        x1 = x[:, 1::2, 0::2,...]  # Bottom-Left
        x2 = x[:, 0::2, 1::2,...]  # Top-Right
        x3 = x[:, 1::2, 1::2,...]  # Bottom-Right
        x = torch.cat([x0, x1, x2, x3], dim=-1)
        return x

    def _merge_mask(self,valid_mask:torch.Tensor):
        m0 = valid_mask[:, 0::2, 0::2]  # Top-Left
        m1 = valid_mask[:, 1::2, 0::2]  # Bottom-Left
        m2 = valid_mask[:, 0::2, 1::2]  # Top-Right
        m3 = valid_mask[:, 1::2, 1::2]  # Bottom-Right
        mask= m0|m1|m2|m3
        return mask

    def _init_weight(self,):
        nn.init.ones_(self.norm.weight)
        nn.init.zeros_(self.norm.bias)

        nn.init.trunc_normal_(self.proj.weight,std=0.02)
        nn.init.zeros_(self.proj.bias)