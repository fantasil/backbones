import torch
import torch.nn as nn


class PatchEmbed(nn.Module):

    def __init__(self,in_channels:int,out_channels:int, patch_size=2,*args, **kwargs):
        super().__init__(*args, **kwargs)

        self.patch_size=patch_size

        self.conv=nn.Conv2d(in_channels=in_channels,out_channels=out_channels,
                            kernel_size=patch_size,stride=patch_size,padding=0,dilation=1)
        

    def forward(self,x:torch.Tensor,valid_mask:torch.Tensor=None):
        """
        x:[B,C,H,W]
        valid_mask:[B,H,W]
        """
        x,valid_mask=self._pad(x,valid_mask)
        x=self.conv(x)
        valid_mask=torch.nn.functional.max_pool2d(
            valid_mask.float().unsqueeze(1),kernel_size=self.patch_size,stride=self.patch_size
        ).squeeze(1).bool()
        x=x.permute(0,2,3,1).contiguous()
        return x,valid_mask

    def _pad(self,x:torch.Tensor,valid_mask:torch.Tensor=None):
        """
        pad到patch_size的整数倍
        """
        B,C,H,W=x.shape
        K=self.patch_size
        pad_h=(K-H%K)%K
        pad_w=(K-W%K)%K
        x=torch.nn.functional.pad(x,(0,pad_w,0,pad_h))
        if valid_mask is not None:
            valid_mask=torch.nn.functional.pad(valid_mask,(0,pad_w,0,pad_h))
        else:
            valid_mask=torch.zeros([B,H+pad_h,W+pad_w],dtype=torch.bool,device=x.device)
            valid_mask[:,:H,:W]=1
        return x,valid_mask

    