
import torch
import torch.nn as nn

from fantasil_backbones.swin.block import (WMsa,SWMsa)

from fantasil_backbones.swin.functional import (build_relative_position_index,build_cyclic_shift_mask)
from fantasil_backbones.swin.functional import (window_partition,window_reserve)


class Stage(nn.Module):

    def __init__(self, embed_dim:int,num_head:int,window_size:int,shift_size:int,depth:int,dropout=0.1,*args, **kwargs):
        super().__init__(*args, **kwargs)
        assert depth%2==0,f"[Stage]:bad depth"
        self.window_size=window_size
        self.shift_size=shift_size

        self.blks=nn.ModuleList()

        for _ in range(depth//2):
        
            self.blks.append(
                    WMsa(embed_dim=embed_dim,num_head=num_head,window_size=window_size,dropout=dropout),
            )

            self.blks.append(
                    SWMsa(embed_dim=embed_dim,num_head=num_head,window_size=window_size,shift_size=shift_size,dropout=dropout)
            )

        self.register_buffer("relative_position_index",build_relative_position_index(window_size))
        
        

    def forward(self,x:torch.Tensor,valid_mask:torch.Tensor=None):
        """
        x:[B,H,W,C]
        valid_mask:[B,H,W]
        """
        _,H,W,_=x.shape
        residual_valid_mask=valid_mask
        
        # 将H,W padding到M的整数倍
        x,valid_mask=self._pad(x,valid_mask)
        # 构造mask
        w_msa_mask=self._build_w_msa_mask(valid_mask)
        sw_msa_mask=self._build_sw_msa_mask(valid_mask)
        # 合并mask
        for i,blk in enumerate(self.blks):
            if i%2==0:
                x=blk(x,w_msa_mask,self.relative_position_index)
            else:
                x=blk(x,sw_msa_mask,self.relative_position_index)
        #裁剪至原本的大小
        x=self._crop(x,H,W)
        return x,residual_valid_mask



    def _build_atten_valid_mask(self,valid_mask:torch.Tensor,roll_flag=False):
        """
        valid_mask:[B,H,W]
        """
        B,H,W=valid_mask.shape
        M=self.window_size
        if roll_flag:
            #同步进行roll
            S=self.shift_size
            valid_mask=torch.roll(valid_mask,shifts=S,dims=(1,2))
        #window-partition
        valid_mask=valid_mask.view(B,H//M,M,W//M,M).permute(0,1,3,2,4).contiguous().reshape(-1,M**2)
        #根据key的有效性定义atten cell的有效性
        query_mask=torch.ones_like(valid_mask,dtype=torch.bool) #定义的query的可观察能力，所有query都可以进行观察
        key_mask=valid_mask #定义key的可被观察性，它由valid_mask定义
        atten_mask=query_mask[:,:,None]&key_mask[:,None,:] #定义scores_table计算图中的cell的有效性
        #valid_mask=valid_mask[:,:,None]&valid_mask[:,None,:] #[-1,M**2,M**2]
        atten_mask=atten_mask[:,None,:,:]
        return atten_mask #[B*nW,1,M**2,M**2]

    def _build_w_msa_mask(self,valid_mask:torch.Tensor):
        """
        valid_mask:[B,H,W]
        """
        return self._build_atten_valid_mask(valid_mask)


    def _build_sw_msa_mask(self,valid_mask:torch.Tensor):
        """
        valid_mask:[B,H,W]
        """
        B,H,W=valid_mask.shape
        M=self.window_size
        S=self.shift_size

        roll_flag= (H>M or W>M)

        if not roll_flag: 
            #此时退化成w_msa_atten_mask
            return self._build_atten_valid_mask(valid_mask=valid_mask)

        #定义由于roll操作定义产生的cell有效性
        cyclic_shift_mask=build_cyclic_shift_mask(height=H,width=W,window_size=M,shift_size=S,device=valid_mask.device) #[nW,M**2,M**2]
        #定义key_valid带来的窗口内的cell有效性
        atten_valid_mask=self._build_atten_valid_mask(valid_mask=valid_mask,roll_flag=True) #[B*nW,1,M**2,M**2]
        # 融合两个mask
        T=cyclic_shift_mask.size(-1)
        cyclic_shift_mask=cyclic_shift_mask[None,:,None,:,:].expand(B,-1,-1,-1,-1).reshape(-1,1,T,T) #[nW,M**2,M**2]->[1,nW,1,M**2,M**2]->[B,nW,1,M**2,M**2]->[B*nW,1,M**2,M**2]
        atten_mask=atten_valid_mask&cyclic_shift_mask
        return atten_mask

            





    def _pad(self,x:torch.Tensor,valid_mask:torch.Tensor=None):
        """
        x:[B,H,W,C]
        window:int
        valid_mask:[B,H,W]
        """
        B,H,W,_=x.shape
        M=self.window_size
        H_new=((H+M-1)//M)*M
        W_new=((W+M-1)//M)*M
        pad_h=(-H)%M
        pad_w=(-W)%M
        x_pad=torch.nn.functional.pad(x,(0,0,0,pad_w,0,pad_h))
        if valid_mask is not None:
            valid_mask=torch.nn.functional.pad(valid_mask,(0,pad_w,0,pad_h),value=False)
        else:
            valid_mask=torch.ones((B,H_new,W_new),dtype=torch.bool,device=x.device)
            valid_mask[:,H:,:]=False
            valid_mask[:,:,W:]=False
        return x_pad,valid_mask

    def _crop(self,x:torch.Tensor,H:int,W:int):
        return x[:,:H,:W,:]