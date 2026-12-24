
import torch
import torch.nn as nn

def build_relative_position_index(window_size:int):
        """
        构造相对位置索引,仅依赖于M
        """
        M=window_size
        coord_h=torch.arange(M)
        coord_w=torch.arange(M)

        coord=torch.stack(
            torch.meshgrid(coord_h,coord_w,indexing="ij")
        ) # [2,M,M] 其中[0,M,M]表达x值，[1,M,M]表达y值，共同表达窗口坐标

        coord=coord.flatten(1) #[2,m^2]

        relative_coord=(
            coord[:,:,None]-coord[:,None,:]
        ) #[2,M**2,M**2] 表达所有的相对关系

        relative_coord=relative_coord.permute(1,2,0).contiguous()

        relative_coord[:,:,0]+=M-1 # delta_x平移
        relative_coord[:,:,1]+=M-1 # delta_y平移
        relative_coord[:,:,0]*=2*M-1 #加上行偏置
        relative_position_index=relative_coord.sum(-1) #求和得到一维索引
        return relative_position_index