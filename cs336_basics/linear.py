import torch
from torch import nn
from einops import einsum, rearrange

class LinearModule(nn.Module):

    def __init__(self, in_features, out_features, device=None, dtype=None):
        super().__init__()
        
        std = (2 / (in_features + out_features))**0.5
        self.weight = nn.Parameter(nn.init.trunc_normal_(torch.empty(out_features, in_features, device=device, dtype=dtype), 
                                                    mean=0, 
                                                    std=std,
                                                    a=-3 * std,
                                                    b=3 * std))
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:

        return x @ self.weight.T



