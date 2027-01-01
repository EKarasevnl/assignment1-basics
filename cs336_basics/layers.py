import torch
from torch import nn
from einops import einsum, rearrange


class Linear(nn.Module):
    def __init__(self, in_features, out_features, device=None, dtype=None):
        super().__init__()

        std = (2 / (in_features + out_features)) ** 0.5
        weight = torch.empty(out_features, in_features, device=device, dtype=dtype)
        nn.init.trunc_normal_(weight, mean=0, std=std, a=-3 * std, b=3 * std)
        self.weight = nn.Parameter(weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.weight.T


class Embedding(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, device=None, dtype=None) -> None:
        super().__init__()

        weight = torch.empty(num_embeddings, embedding_dim, device=device, dtype=dtype)
        nn.init.trunc_normal_(weight, mean=0, std=1, a=-3, b=3)
        self.embed_matrix = nn.Parameter(weight)

    def forward(self, token_ids: torch.Tensor):
        return self.embed_matrix[token_ids]


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5, device=None, dtype=None):
        super().__init__()

        self.g = nn.Parameter(torch.ones(d_model, device=device, dtype=dtype))
        self.eps = eps
        self.d_model = d_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_dtype = x.dtype
        x = x.to(torch.float32)

        rms = torch.sqrt(torch.mean(x**2, dim=-1, keepdim=True) + self.eps)

        x = x / rms * self.g

        return x.to(in_dtype)

class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int, device=None, dtype=None):
        super().__init__()

        self.d_model = d_model
        self.d_ff = d_ff

        self.w1 = Linear(d_model, d_ff, device=device, dtype=dtype)
        self.w3 = Linear(d_model, d_ff, device=device, dtype=dtype)
        self.w2 = Linear(d_ff, d_model, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor):
        gate = self.w1(x)
        up = self.w3(x)
        activated_gate = gate * torch.sigmoid(gate)
        output = self.w2(activated_gate * up)

        return output

class RotaryPositionalEmbedding(nn.Module):

    def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None):
        super().__init__()

        ks = torch.arange(start = 1, end = d_k // 2 + 1, device=device)
        ks = 1 / (theta**((2*ks - 2) / d_k))
        tokens = torch.arange(end = max_seq_len, device=device)

        self.register_buffer("theta", torch.outer(tokens, ks), persistent=False)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        

        x = rearrange(x, '... (p c2) -> ... p c2', c2 = 2)
        x, y = torch.unbind(x, dim = -1)

        sin, cos = torch.sin(self.theta[token_positions]), torch.cos(self.theta[token_positions])
        
        a = cos * x - sin * y
        b = sin * x + cos * y
        
        return rearrange(torch.stack((a,b), -1), '... p c2 -> ... (p c2)', c2 = 2)

def softmax(input: torch.Tensor, dim: int):

    maxVal = torch.max(input, dim=dim, keepdim=True).values
    inputExp = torch.exp(input - maxVal)

    denominator = torch.sum(inputExp, dim=dim, keepdim=True)
    numerator = inputExp 

    return numerator / denominator

def scaled_dot_product_attention(k: torch.Tensor, q: torch.Tensor, v: torch.Tensor, mask: torch.Tensor = None):

    
    prescores = q @ torch.transpose(k, -1, -2) / torch.sqrt(torch.Tensor([q.shape[-1]]))

    if mask != None:
        prescores = prescores.masked_fill(torch.logical_not(mask), -torch.inf)

    scores = softmax(input=prescores, dim=-1)

    return scores @ v
