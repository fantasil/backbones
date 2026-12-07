import torch
import torch.nn as nn

class Cifar10_CNN_Net(nn.Module):

    def __init__(self,num_class=10,*args, **kwargs):
        super().__init__(*args, **kwargs)

        self.pipeline=nn.Sequential(
            nn.Conv2d(in_channels=3,out_channels=96,kernel_size=3,padding=1),nn.ReLU(), 
            nn.MaxPool2d(kernel_size=2,stride=2), #[16,16,96]
            nn.Conv2d(in_channels=96,out_channels=256,kernel_size=3,padding=1),nn.ReLU(), 
            nn.MaxPool2d(kernel_size=2,stride=2), #[8,8,256]
            nn.Conv2d(in_channels=256,out_channels=384,kernel_size=3,padding=1),nn.ReLU(), 
            nn.MaxPool2d(kernel_size=2,stride=2), #[4,4,384]
            nn.Conv2d(in_channels=384,out_channels=384,kernel_size=3,padding=1),nn.ReLU(), 
            nn.MaxPool2d(kernel_size=2,stride=2), #[2,2,384]
            nn.Flatten(start_dim=1,end_dim=-1),
            nn.Linear(in_features=1536,out_features=1536),nn.ReLU(),nn.Dropout(p=0.5),
            nn.Linear(in_features=1536,out_features=1536),nn.ReLU(),nn.Dropout(p=0.5),
            nn.Linear(in_features=1536,out_features=num_class)
        )
        self._init_weight()

    def forward(self,x:torch.Tensor):
        return self.pipeline(x)

    def _init_weight(self,):
        for m in self.pipeline:
            if isinstance(m,nn.Linear):
                nn.init.trunc_normal_(m.weight,std=0.02)
                nn.init.zeros_(m.bias)