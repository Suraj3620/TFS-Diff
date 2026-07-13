import torch
import torch.nn as nn
import numpy as np
import math

def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)

class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        """
        Create sinusoidal timestep embeddings.
        :param t: a 1-D Tensor of N indices, one per batch element.
        :param dim: the dimension of the output.
        :param max_period: controls the minimum frequency of the embeddings.
        :return: an (N, D) Tensor of positional embeddings.
        """
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb

class DiTBlock(nn.Module):
    """
    A DiT block with adaptive layer norm zero (adaLN-Zero) conditioning.
    """
    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0, **block_kwargs):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = nn.MultiheadAttention(hidden_size, num_heads, batch_first=True, **block_kwargs)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, mlp_hidden_dim),
            nn.GELU(approximate='tanh'),
            nn.Linear(mlp_hidden_dim, hidden_size),
        )
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True)
        )

    def forward(self, x, c):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=1)
        
        # Attention
        x_norm = modulate(self.norm1(x), shift_msa, scale_msa)
        attn_output, _ = self.attn(x_norm, x_norm, x_norm)
        x = x + gate_msa.unsqueeze(1) * attn_output
        
        # MLP
        x_norm = modulate(self.norm2(x), shift_mlp, scale_mlp)
        mlp_output = self.mlp(x_norm)
        x = x + gate_mlp.unsqueeze(1) * mlp_output
        return x

class FinalLayer(nn.Module):
    """
    The final layer of DiT.
    """
    def __init__(self, hidden_size, patch_size, out_channels):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * patch_size * out_channels, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True)
        )

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        x = modulate(self.norm_final(x), shift, scale)
        x = self.linear(x)
        return x

class PatchEmbed3D(nn.Module):
    """ 3D Volume to Patch Embedding """
    def __init__(self, input_size=32, patch_size=2, in_channels=3, hidden_size=384):
        super().__init__()
        self.patch_size = patch_size
        # Calculate number of patches along one dimension
        self.grid_size = input_size // patch_size
        self.num_patches = self.grid_size ** 3
        
        # Use Conv3d to patchify and embed in one step
        self.proj = nn.Conv3d(in_channels, hidden_size, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        # x: [B, C, D, H, W]
        x = self.proj(x) # [B, Hidden, D/p, H/p, W/p]
        x = x.flatten(2).transpose(1, 2) # [B, NumPatches, Hidden]
        return x

class DiT_3D(nn.Module):
    """
    Diffusion Transformer for 3D Volumes.
    """
    def __init__(
        self,
        input_size=32,
        patch_size=2,
        in_channels=3, # 1 Residual + 1 B-Spline + 1 CT
        hidden_size=384,
        depth=6,        # Number of DiT Blocks (Small for testing, scale up later)
        num_heads=6,
        mlp_ratio=4.0,
        class_dropout_prob=0.1,
        learn_sigma=False,
    ):
        super().__init__()
        self.input_size = input_size
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.out_channels = 1 # Predicting Residual only
        self.num_heads = num_heads

        self.x_embedder = PatchEmbed3D(input_size, patch_size, in_channels, hidden_size)
        self.t_embedder = TimestepEmbedder(hidden_size)
        
        # 3D Positional Embedding: Learnable
        num_patches = self.x_embedder.num_patches
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, hidden_size), requires_grad=False)

        self.blocks = nn.ModuleList([
            DiTBlock(hidden_size, num_heads, mlp_ratio=mlp_ratio) for _ in range(depth)
        ])
        self.final_layer = FinalLayer(hidden_size, patch_size, self.out_channels)
        self.initialize_weights()

    def initialize_weights(self):
        # Initialize pos_embed
        w = self.x_embedder.proj.weight.data
        torch.nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        torch.nn.init.normal_(self.pos_embed, std=0.02)

        # Initialize blocks
        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        # Initialize final layer
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

    def unpatchify(self, x):
        """
        x: (N, T, patch_size**3 * C)
        imgs: (N, C, D, H, W)
        """
        c = self.out_channels
        p = self.patch_size
        d = h = w = self.input_size // p
        
        # Reshape to [N, d, h, w, p, p, p, c]
        # We use p, q, r to denote the 3 spatial patch dimensions distinctively
        x = x.reshape(shape=(x.shape[0], d, h, w, p, p, p, c))
        
        # Permute to [N, c, d, p, h, q, w, r]
        # This aligns the axes so that (d, p) form D, (h, q) form H, and (w, r) form W
        x = torch.einsum('ndhwpqrc->ncdphqwr', x)
        
        # Reshape to [N, c, D, H, W]
        imgs = x.reshape(shape=(x.shape[0], c, d * p, h * p, w * p))
        return imgs

    def forward(self, x, t):
        """
        x: [B, C, D, H, W]  (Combined input: Noisy Res + Cond)
        t: [B] or [B, 1] (Timesteps / Noise Levels)
        """
        # 1. Embed Input
        x = self.x_embedder(x) + self.pos_embed  # (N, T, D)
        
        # FIX: Handle (B, 1) shape from SR3 diffusion wrapper
        # We need t to be (B,) so the embedding comes out as (B, D)
        if t.dim() == 2:
            t = t.squeeze(1)
            
        # 2. Embed Time
        t = self.t_embedder(t)                   # (N, D)
        
        # 3. Transformer Blocks
        for block in self.blocks:
            x = block(x, t)                      # (N, T, D)
            
        # 4. Final Layer
        x = self.final_layer(x, t)               # (N, T, patch_size^3 * out_channels)
        
        # 5. Unpatchify back to volume
        x = self.unpatchify(x)                   # (N, out_channels, D, H, W)
        return x