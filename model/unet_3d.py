import math
import torch
from torch import nn
import torch.nn.functional as F

class Swish(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)

# --- THE FP32 SAFEGUARD ---
class FP32GroupNorm(nn.GroupNorm):
    """ Custom GroupNorm that computes variance in FP32 to prevent FP16 volume overflow crashes """
    def forward(self, x):
        return super().forward(x.float()).type_as(x)

class TimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        inv_freq = torch.exp(
            torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000) / dim)
        )
        self.register_buffer("inv_freq", inv_freq)

    def forward(self, input):
        shape = input.shape
        sinusoid_in = torch.ger(input.view(-1).float(), self.inv_freq)
        pos_emb = torch.cat([sinusoid_in.sin(), sinusoid_in.cos()], dim=-1)
        pos_emb = pos_emb.view(*shape, self.dim)
        return pos_emb

class ResBlock3D(nn.Module):
    def __init__(self, in_c, out_c, time_c, dropout=0.0):
        super().__init__()
        # APPLIED SAFEGUARD HERE
        self.norm1 = FP32GroupNorm(8, in_c)
        self.conv1 = nn.Conv3d(in_c, out_c, 3, padding=1)
        self.norm2 = FP32GroupNorm(8, out_c)
        self.conv2 = nn.Conv3d(out_c, out_c, 3, padding=1)
        self.time_mlp = nn.Sequential(Swish(), nn.Linear(time_c, out_c))
        
        if in_c != out_c:
            self.shortcut = nn.Conv3d(in_c, out_c, 1)
        else:
            self.shortcut = nn.Identity()
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x, t):
        h = self.conv1(F.silu(self.norm1(x)))
        time_emb = self.time_mlp(t)
        h = h + time_emb[:, :, None, None, None] # Broadcast to 3D
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        return h + self.shortcut(x)

class DownSample3D(nn.Module):
    def __init__(self, in_c):
        super().__init__()
        self.conv = nn.Conv3d(in_c, in_c, 3, stride=2, padding=1)
    def forward(self, x): return self.conv(x)

class UpSample3D(nn.Module):
    def __init__(self, in_c):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=False)
        self.conv = nn.Conv3d(in_c, in_c, 3, padding=1)
    def forward(self, x): return self.conv(self.up(x))

class UNet3D(nn.Module):
    """ 3D U-Net Backbone for Diffusion """
    def __init__(self, in_channel=3, out_channel=1, inner_channel=64, channel_mults=(1, 2, 4, 8), res_blocks=2, dropout=0.1, image_size=32):
        super().__init__()
        time_dim = inner_channel * 4
        self.time_mlp = nn.Sequential(
            TimeEmbedding(inner_channel),
            nn.Linear(inner_channel, time_dim),
            Swish(),
            nn.Linear(time_dim, time_dim),
        )
        self.conv_in = nn.Conv3d(in_channel, inner_channel, 3, padding=1)
        
        self.downs = nn.ModuleList([])
        ch = inner_channel
        chs = [ch]
        for mult in channel_mults:
            out_ch = inner_channel * mult
            for _ in range(res_blocks):
                self.downs.append(ResBlock3D(ch, out_ch, time_dim, dropout))
                ch = out_ch
                chs.append(ch)
            if mult != channel_mults[-1]:
                self.downs.append(DownSample3D(ch))
                chs.append(ch)
                
        self.mid1 = ResBlock3D(ch, ch, time_dim, dropout)
        self.mid2 = ResBlock3D(ch, ch, time_dim, dropout)
        
        self.ups = nn.ModuleList([])
        for mult in reversed(channel_mults):
            out_ch = inner_channel * mult
            for _ in range(res_blocks + 1):
                self.ups.append(ResBlock3D(ch + chs.pop(), out_ch, time_dim, dropout))
                ch = out_ch
            if mult != channel_mults[0]:
                self.ups.append(UpSample3D(ch))
                
        self.conv_out = nn.Sequential(
            FP32GroupNorm(8, ch),
            Swish(),
            nn.Conv3d(ch, out_channel, 3, padding=1)
        )

        # --- NEW: Zero Initialization ---
        # This forces the model to output 0 initially.
        # Since Target is Residuals, 0 means "Baseline".
        # This matches the DiT's adaLN-Zero behavior.
        nn.init.zeros_(self.conv_out[-1].weight)
        nn.init.zeros_(self.conv_out[-1].bias)

    def forward(self, x, t):
        if t.dim() == 2: t = t.squeeze(1)
        t_emb = self.time_mlp(t)
        h = self.conv_in(x)
        hs = [h]
        for layer in self.downs:
            if isinstance(layer, ResBlock3D): h = layer(h, t_emb)
            else: h = layer(h)
            hs.append(h)
        h = self.mid1(h, t_emb)
        h = self.mid2(h, t_emb)
        for layer in self.ups:
            if isinstance(layer, ResBlock3D):
                h = torch.cat([h, hs.pop()], dim=1)
                h = layer(h, t_emb)
            else: h = layer(h)
        return self.conv_out(h)