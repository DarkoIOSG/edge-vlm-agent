"""SmolVLM-500M architecture in plain PyTorch, for learning.

Same layer sizes and parameter count as HuggingFaceTB/SmolVLM-500M-Instruct (507,482,304),
but random weights: it does not load the trained model. Needs torch >= 2.4.
"""
import torch, torch.nn as nn, torch.nn.functional as F

class EyeBlock(nn.Module):                      # vision layer
    def __init__(s, d=768, heads=12):
        super().__init__()
        s.n1, s.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        s.att = nn.MultiheadAttention(d, heads, batch_first=True)
        s.mlp = nn.Sequential(nn.Linear(d, 4*d), nn.GELU("tanh"), nn.Linear(4*d, d))
    def forward(s, x):
        h = s.n1(x); x = x + s.att(h, h, h, need_weights=False)[0]   # look at all patches
        return x + s.mlp(s.n2(x))                                     # think

class Eye(nn.Module):                           # 512x512 tile -> 1024 vectors
    def __init__(s, d=768, layers=12):
        super().__init__()
        s.cut = nn.Conv2d(3, d, kernel_size=16, stride=16)
        s.pos = nn.Parameter(torch.zeros(1024, d))
        s.blocks = nn.ModuleList(EyeBlock(d) for _ in range(layers)); s.norm = nn.LayerNorm(d)
    def forward(s, img):
        x = s.cut(img).flatten(2).transpose(1, 2) + s.pos
        for b in s.blocks: x = b(x)
        return s.norm(x)

class Bridge(nn.Module):                        # 1024 vectors -> 64 vectors
    def __init__(s):
        super().__init__(); s.proj = nn.Linear(768*16, 960, bias=False)
    def forward(s, x):
        B = x.shape[0]
        x = x.view(B, 8, 4, 8, 4, 768).permute(0, 1, 3, 2, 4, 5).reshape(B, 64, 768*16)
        return s.proj(x)

def rope(x):                                    # tells attention the word order
    T, d = x.shape[-2], x.shape[-1]
    f = 1e5 ** (-torch.arange(0, d, 2, device=x.device) / d)
    a = torch.arange(T, device=x.device)[:, None] * f
    c, n = a.cos().repeat(1, 2).to(x.dtype), a.sin().repeat(1, 2).to(x.dtype)
    u, v = x.chunk(2, -1)
    return x*c + torch.cat((-v, u), -1)*n

class BrainBlock(nn.Module):                    # language layer
    def __init__(s, d=960, m=2560):
        super().__init__()
        s.n1, s.n2 = nn.RMSNorm(d), nn.RMSNorm(d)
        s.q, s.k = nn.Linear(d, 960, bias=False), nn.Linear(d, 320, bias=False)
        s.v, s.o = nn.Linear(d, 320, bias=False), nn.Linear(d, d, bias=False)
        s.gate, s.up = nn.Linear(d, m, bias=False), nn.Linear(d, m, bias=False)
        s.down = nn.Linear(m, d, bias=False)
    def forward(s, x):
        B, T, d = x.shape; h = s.n1(x)
        q = rope(s.q(h).view(B, T, 15, 64).transpose(1, 2))
        k = rope(s.k(h).view(B, T, 5, 64).transpose(1, 2)).repeat_interleave(3, 1)
        v = s.v(h).view(B, T, 5, 64).transpose(1, 2).repeat_interleave(3, 1)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)   # look back only
        x = x + s.o(a.transpose(1, 2).reshape(B, T, d))
        h = s.n2(x); return x + s.down(F.silu(s.gate(h)) * s.up(h))

class MiniVLM(nn.Module):
    def __init__(s, vocab=49280, d=960, layers=32):
        super().__init__()
        s.eye, s.bridge = Eye(), Bridge()
        s.embed = nn.Embedding(vocab, d)
        s.blocks = nn.ModuleList(BrainBlock() for _ in range(layers)); s.norm = nn.RMSNorm(d)
        s.head = nn.Linear(d, vocab, bias=False)
    def forward(s, tiles, ids, image_id=49190):
        x = s.embed(ids)
        x[ids == image_id] = s.bridge(s.eye(tiles)).reshape(-1, 960)  # put image into the sentence
        for b in s.blocks: x = b(x)
        return s.head(s.norm(x))                # score for every possible next token
