import torch
import torch.nn as nn

def build_cyclic_shift_mask(height,width,window_size,shift_size,device):
        """
        构造roll之后的区域
        """

        H,W,M=height,width,window_size
        SH,SW=shift_size

        assert H%M==0 and W%M==0,f"[CyclicShiftMask]:assert H%M=0 or W%M=0 failed with [H:{H},W:{W},M:{M}]"
        assert 0<=SH<M and 0<=SW<M ,f"[CyclicShiftMask]:assert 0<=S<M failed with [SH:{SH},,SW:{SW},M:{M}]"

        if H==M and W==M:
            return None
        # 模拟画布 
        canvas=torch.zeros([H,W],dtype=torch.int8,device=device) #[H,W]
        # 手动切分
        canvas[:H-M, :W-M] = 0
        canvas[:H-M, W-M:W-SW] = 1
        canvas[:H-M, W-SW:] = 2

        canvas[H-M:H-SH, :W-M] = 3
        canvas[H-M:H-SH, W-M:W-SW] = 4
        canvas[H-M:H-SH, W-SW:] = 5

        canvas[H-SH:, :W-M] = 6
        canvas[H-SH:, W-M:W-SW] = 7
        canvas[H-SH:, W-SW:] = 8
        # roll
        # canvas=torch.roll(canvas,shifts=(-SH,-SW),dims=(0,1))
        # window-partition
        canvas=canvas.view(H//M,M,W//M,M).permute(0,2,1,3).contiguous().view(-1,M**2) #[HW//M**2,M**2]

        mask=(canvas[:,:,None]==canvas[:,None,:]) #[HW//M**2,M**2,M**2]

        return mask

