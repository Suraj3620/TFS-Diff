import math
import torch
from torch import nn
import torch.nn.functional as F

class Swish(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)

class TimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        inv_freq = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000) / dim))
        self.register_buffer("inv_freq", inv_freq)

    def forward(self, input):
        shape = input.shape
        sinusoid_in = torch.ger(input.view(-1).float(), self.inv_freq)
        pos_emb = torch.cat([sinusoid_in.sin(), sinusoid_in.cos()], dim=-1)
        return pos_emb.view(*shape, self.dim)

class FP32GroupNorm(nn.GroupNorm):
    """ Custom GroupNorm that computes variance in FP32 to prevent FP16 volume overflow crashes """
    def forward(self, x):
        return super().forward(x.float()).type_as(x)

class ResBlock3D(nn.Module):
    """Standard ResBlock for the Dose Branch (with Time Embedding)"""
    def __init__(self, in_c, out_c, time_c, dropout=0.0):
        super().__init__()
        self.norm1 = FP32GroupNorm(8, in_c)
        self.conv1 = nn.Conv3d(in_c, out_c, 3, padding=1)
        self.norm2 = FP32GroupNorm(8, out_c)
        self.conv2 = nn.Conv3d(out_c, out_c, 3, padding=1)
        self.time_mlp = nn.Sequential(Swish(), nn.Linear(time_c, out_c))
        
        self.shortcut = nn.Conv3d(in_c, out_c, 1) if in_c != out_c else nn.Identity()
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x, t):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time_mlp(t)[:, :, None, None, None]
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        return h + self.shortcut(x)

class CTResBlock3D(nn.Module):
    """ResBlock for the CT Branch (No Time Embedding needed as CT is static)"""
    def __init__(self, in_c, out_c, dropout=0.0):
        super().__init__()
        self.norm1 = FP32GroupNorm(8, in_c)
        self.conv1 = nn.Conv3d(in_c, out_c, 3, padding=1)
        self.norm2 = FP32GroupNorm(8, out_c)
        self.conv2 = nn.Conv3d(out_c, out_c, 3, padding=1)
        self.shortcut = nn.Conv3d(in_c, out_c, 1) if in_c != out_c else nn.Identity()
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        h = self.conv1(F.silu(self.norm1(x)))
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

class CrossAttention3D(nn.Module):
    """Spatial Cross-Attention to gate Dose prediction using CT features"""
    def __init__(self, dim, num_heads=8):
        super().__init__()
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        
        # --- THE FIX 1: Normalization before Attention ---
        # This bounds the activation magnitudes to completely prevent FP16 explosions
        self.norm_dose = FP32GroupNorm(8, dim)
        self.norm_ct   = FP32GroupNorm(8, dim)
        
        self.q = nn.Conv3d(dim, dim, 1, bias=False)
        self.k = nn.Conv3d(dim, dim, 1, bias=False)
        self.v = nn.Conv3d(dim, dim, 1, bias=False)
        self.proj = nn.Conv3d(dim, dim, 1)
        
        self.attn_weights = None 

    def forward(self, x_dose, x_ct):
        B, C, D, H, W = x_dose.shape
        N = D * H * W
        
        # Apply Normalization to cap values
        norm_dose = self.norm_dose(x_dose)
        norm_ct   = self.norm_ct(x_ct)
        
        # Query from Dose (What dose am I predicting?)
        q = self.q(norm_dose).view(B, self.num_heads, C // self.num_heads, N).transpose(2, 3) 
        # Key/Value from CT (Where is the bone? How dense is it?)
        k = self.k(norm_ct).view(B, self.num_heads, C // self.num_heads, N)
        v = self.v(norm_ct).view(B, self.num_heads, C // self.num_heads, N).transpose(2, 3)
        
        # --- THE FIX 2: Upcast dot product to FP32 ---
        # Matrix Multiplications are highly volatile in FP16. We force 32-bit precision here.
        with torch.autocast(device_type='cuda', dtype=torch.float32):
            q_fp32 = q.float()
            k_fp32 = k.float()
            attn = (q_fp32 @ k_fp32) * self.scale
            attn = attn.softmax(dim=-1)
        
        # Cast back to the original precision type for memory efficiency
        attn = attn.to(v.dtype)
        
        if not self.training:
            self.attn_weights = attn.detach()
            
        out = (attn @ v).transpose(2, 3).reshape(B, C, D, H, W)
        return self.proj(out) + x_dose


class UNet3D_Attn(nn.Module):
    """ Dual-Branch 3D U-Net with CT Cross-Attention """
    def __init__(self, in_channel=3, out_channel=1, inner_channel=64, channel_mults=(1, 2, 4, 8), res_blocks=2, dropout=0.1, image_size=32):
        super().__init__()
        time_dim = inner_channel * 4
        self.time_mlp = nn.Sequential(
            TimeEmbedding(inner_channel), nn.Linear(inner_channel, time_dim),
            Swish(), nn.Linear(time_dim, time_dim),
        )
        
        # --- SPLIT INPUTS ---
        # Dose branch: 2 channels (Baseline, Noisy Residual)
        # CT branch: 1 channel (CT Scan)
        self.dose_in = nn.Conv3d(2, inner_channel, 3, padding=1)
        self.ct_in   = nn.Conv3d(1, inner_channel, 3, padding=1)
        
        self.dose_downs = nn.ModuleList([])
        self.ct_downs   = nn.ModuleList([])
        
        ch = inner_channel
        chs = [ch]
        
        # --- ENCODERS ---
        for mult in channel_mults:
            out_ch = inner_channel * mult
            for _ in range(res_blocks):
                self.dose_downs.append(ResBlock3D(ch, out_ch, time_dim, dropout))
                self.ct_downs.append(CTResBlock3D(ch, out_ch, dropout))
                ch = out_ch
                chs.append(ch)
            if mult != channel_mults[-1]:
                self.dose_downs.append(DownSample3D(ch))
                self.ct_downs.append(DownSample3D(ch))
                chs.append(ch)
                
        # --- BOTTLENECK WITH CROSS-ATTENTION ---
        self.mid1_dose = ResBlock3D(ch, ch, time_dim, dropout)
        self.mid1_ct   = CTResBlock3D(ch, ch, dropout)
        
        self.cross_attn = CrossAttention3D(dim=ch, num_heads=8)
        
        self.mid2_dose = ResBlock3D(ch, ch, time_dim, dropout)
        
        # --- DECODER (Dose Only) ---
        self.ups = nn.ModuleList([])
        for mult in reversed(channel_mults):
            out_ch = inner_channel * mult
            for _ in range(res_blocks + 1):
                self.ups.append(ResBlock3D(ch + chs.pop(), out_ch, time_dim, dropout))
                ch = out_ch
            if mult != channel_mults[0]:
                self.ups.append(UpSample3D(ch))
                
        self.conv_out = nn.Sequential(
            FP32GroupNorm(8, ch), Swish(), nn.Conv3d(ch, out_channel, 3, padding=1)
        )

        # Zero initialization (Fixes the Identity Trap naturally)
        nn.init.zeros_(self.conv_out[-1].weight)
        nn.init.zeros_(self.conv_out[-1].bias)

    def forward(self, x, t):
        if t.dim() == 2: t = t.squeeze(1)
        t_emb = self.time_mlp(t)
        
        # Split inputs based on the way diffusion.py concatenates them
        # [0]: Baseline, [1]: CT,[2]: Noisy Residual
        x_base  = x[:, 0:1, ...]
        x_ct    = x[:, 1:2, ...]
        x_noisy = x[:, 2:3, ...]
        
        x_dose = torch.cat([x_base, x_noisy], dim=1)
        
        h_dose = self.dose_in(x_dose)
        h_ct   = self.ct_in(x_ct)
        
        hs = [h_dose]
        
        # Run Encoders
        for dose_layer, ct_layer in zip(self.dose_downs, self.ct_downs):
            if isinstance(dose_layer, ResBlock3D):
                h_dose = dose_layer(h_dose, t_emb)
                h_ct   = ct_layer(h_ct)
            else:
                h_dose = dose_layer(h_dose)
                h_ct   = ct_layer(h_ct)
            hs.append(h_dose)
            
        # Run Bottleneck
        h_dose = self.mid1_dose(h_dose, t_emb)
        h_ct   = self.mid1_ct(h_ct)
        
        # --- APPLY CT CROSS-ATTENTION ---
        h_dose = self.cross_attn(h_dose, h_ct)
        
        h_dose = self.mid2_dose(h_dose, t_emb)
        
        # Run Decoder
        for layer in self.ups:
            if isinstance(layer, ResBlock3D):
                h_dose = torch.cat([h_dose, hs.pop()], dim=1)
                h_dose = layer(h_dose, t_emb)
            else:
                h_dose = layer(h_dose)
                
        return self.conv_out(h_dose)