import torch
from torch import nn, rms_norm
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
        self.weight = nn.Parameter(weight)

    def forward(self, token_ids: torch.Tensor):
        return self.weight[token_ids]


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5, device=None, dtype=None):
        super().__init__()

        self.weight = nn.Parameter(torch.ones(d_model, device=device, dtype=dtype))
        self.eps = eps
        self.d_model = d_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_dtype = x.dtype
        x = x.to(torch.float32)

        rms = torch.sqrt(torch.mean(x**2, dim=-1, keepdim=True) + self.eps)

        x = x / rms * self.weight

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

class MultiHeadAttention(nn.Module):

    def __init__(self, d_model: int, num_heads: int, max_seq_len: int = None, theta: float = None):
        super().__init__()
        
        self.rope = None
        
        if theta != None:
            self.rope = RotaryPositionalEmbedding(theta=theta, d_k=d_model//num_heads, max_seq_len=max_seq_len)

        if d_model % num_heads != 0:
            raise Exception("d_model must be divisible by num_heads")

        self.d_model = d_model
        self.num_heads = num_heads

        self.q_proj = Linear(d_model, d_model)
        self.k_proj = Linear(d_model, d_model)
        self.v_proj = Linear(d_model, d_model)

        self.output_proj = Linear(d_model, d_model)

    def forward(self, x, token_positions = None):

        v = rearrange(self.v_proj(x), "... (num_heads d_h) -> ... num_heads d_h", num_heads = self.num_heads).transpose(-2, -3)
        k =  rearrange(self.k_proj(x), "... (num_heads d_h) -> ... num_heads d_h", num_heads = self.num_heads).transpose(-2, -3)
        q =  rearrange(self.q_proj(x), "... (num_heads d_h) -> ... num_heads d_h", num_heads = self.num_heads).transpose(-2, -3)

        if token_positions == None:
            token_positions = torch.arange(q.shape[-2])
       
        if self.rope != None:
            q = self.rope(q, token_positions)
            k = self.rope(k, token_positions)


        multihead = scaled_dot_product_attention(k, q, v, mask=torch.tril(torch.ones((v.shape[-2], v.shape[-2]), dtype=bool)))

        multihead_concat = rearrange(multihead.transpose(-3, -2), "... num_heads d_h -> ... (num_heads d_h)")

        return self.output_proj(multihead_concat)

        
class TransformerBlock(nn.Module):

    def __init__(self, d_model: int, num_heads: int, d_ff: int, max_seq_len: int = None, theta: float = None):

        super().__init__()
        self.ln1 = RMSNorm(d_model)
        self.ln2 = RMSNorm(d_model)

        self.attn = MultiHeadAttention(d_model=d_model, num_heads=num_heads, max_seq_len=max_seq_len, theta=theta)
        self.ffn = SwiGLU(d_model=d_model, d_ff=d_ff)

    def forward(self, x: torch.Tensor, token_positions = None):


        x = self.attn(self.ln1(x), token_positions) + x
        output = self.ffn(self.ln2(x)) + x

        return output


class TransformerLM(nn.Module):

    def __init__(self, d_model: int, num_heads: int, d_ff: int, vocab_size: int, context_length: int, num_layers: int, theta: float):
        super().__init__()

        self.num_layers = num_layers
        self.token_embeddings = Embedding(num_embeddings=vocab_size, embedding_dim=d_model)

        self.layers = nn.ModuleList([TransformerBlock(d_model=d_model, num_heads=num_heads, d_ff=d_ff, max_seq_len=context_length, theta=theta) for i in range(num_layers)])

        self.ln_final = RMSNorm(d_model=d_model)

        self.lm_head = Linear(d_model, vocab_size)

    def forward(self, x, token_positions: torch.Tensor = None):

        x = self.token_embeddings(x)

        for layer in self.layers:
            x = layer(x, token_positions)
        
        x = self.ln_final(x)

        x = self.lm_head(x)

        return x

        




