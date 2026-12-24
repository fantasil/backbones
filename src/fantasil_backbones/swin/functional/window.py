import torch
import torch.nn as nn





def window_partition(x:torch.Tensor,window_size:int):
    B,H,W,C=x.shape
    M=window_size
    x=x.view(B,H//M,M,W//M,M,C).permute(0,1,3,2,4,5).contiguous().view(-1,M**2,C)
    return x
    


def window_reserve(x:torch.Tensor,batch_size:int,height:int,width:int,window_size:int):
    B,H,W=batch_size,height,width
    M=window_size
    C=x.size(-1)
    x=x.view(B,H//M,W//M,M,M,C).permute(0,1,3,2,4,5).contiguous().view(B,H,W,C)
    return x