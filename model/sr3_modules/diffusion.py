import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from inspect import isfunction

def _resize_like(x, ref):
    if x.shape[-3:] == ref.shape[-3:]: return x
    if x.dim() == 5: return F.interpolate(x, size=ref.shape[-3:], mode='trilinear', align_corners=True)
    return F.interpolate(x, size=ref.shape[-2:], mode='bilinear', align_corners=False)

def make_beta_schedule(schedule, n_timestep, linear_start=1e-4, linear_end=2e-2):
    return np.linspace(linear_start, linear_end, n_timestep, dtype=np.float64)

def default(val, d): return val if val is not None else (d() if callable(d) else d)

class GaussianDiffusion(nn.Module):
    def __init__(self, denoise_fn, image_size, channels=1, loss_type='l2', conditional=True, schedule_opt=None):
        super().__init__()
        self.denoise_fn  = denoise_fn
        self.image_size  = image_size
        self.channels    = channels
        self.conditional = conditional
        
    def set_loss(self, loss_type='l2', lambda_img=0.0, use_ssim=False, lambda_lpips=0.0):
        # Must use 'none' reduction to allow Spatial Weighting calculation
        self.loss_func = nn.MSELoss(reduction='none') 
        self.lpips_loss = None 

    def set_new_noise_schedule(self, schedule_opt, device=None, schedule_phase='train'):
        to_torch = lambda x: torch.tensor(x, dtype=torch.float32, device=device)
        betas = make_beta_schedule('linear', schedule_opt['n_timestep'], schedule_opt['linear_start'], schedule_opt['linear_end'])
        alphas = 1. - betas
        alphas_cumprod = np.cumprod(alphas, axis=0)
        alphas_cumprod_prev = np.append(1., alphas_cumprod[:-1])

        self.num_timesteps = int(betas.shape[0])
        self.register_buffer('betas', to_torch(betas))
        self.register_buffer('alphas_cumprod', to_torch(alphas_cumprod))
        self.register_buffer('alphas_cumprod_prev', to_torch(alphas_cumprod_prev))
        self.register_buffer('sqrt_alphas_cumprod', to_torch(np.sqrt(alphas_cumprod)))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', to_torch(np.sqrt(1. - alphas_cumprod)))
        self.register_buffer('sqrt_recip_alphas_cumprod', to_torch(np.sqrt(1. / alphas_cumprod)))
        self.register_buffer('sqrt_recipm1_alphas_cumprod', to_torch(np.sqrt(1. / alphas_cumprod - 1)))

        posterior_variance = betas * (1. - alphas_cumprod_prev) / (1. - alphas_cumprod)
        self.register_buffer('posterior_variance', to_torch(posterior_variance))
        self.register_buffer('posterior_log_variance_clipped', to_torch(np.log(np.maximum(posterior_variance, 1e-20))))
        self.register_buffer('posterior_mean_coef1', to_torch(betas * np.sqrt(alphas_cumprod_prev) / (1. - alphas_cumprod)))
        self.register_buffer('posterior_mean_coef2', to_torch((1. - alphas_cumprod_prev) * np.sqrt(alphas) / (1. - alphas_cumprod)))

    def _at(self, buf, t, x_ref):
        if not torch.is_tensor(t): t = torch.full((x_ref.shape[0],), int(t), dtype=torch.long, device=x_ref.device)
        elif t.dim() == 0: t = t.view(1).repeat(x_ref.shape[0]).to(x_ref.device)
        return buf.to(x_ref.device).gather(0, t.clamp(0, buf.shape[0]-1)).view(-1, *([1] * (x_ref.dim() - 1)))

    def q_posterior(self, x_start, x_t, t):
        post_mean = self._at(self.posterior_mean_coef1, t, x_t) * x_start + self._at(self.posterior_mean_coef2, t, x_t) * x_t
        post_logv = self._at(self.posterior_log_variance_clipped, t, x_t)
        return post_mean, post_logv

    def q_sample(self, x_start, t, noise=None):
        noise = default(noise, lambda: torch.randn_like(x_start))
        return self._at(self.sqrt_alphas_cumprod, t, x_start) * x_start + self._at(self.sqrt_one_minus_alphas_cumprod, t, x_start) * noise

    def p_mean_variance(self, x, t, clip_denoised: bool, cond=None):
        if self.conditional and cond is not None:
            if cond.shape[-3:] != x.shape[-3:]: cond = _resize_like(cond, x)
            denoise_input = torch.cat([cond, x], dim=1)
        else: denoise_input = x

        nl = self._at(self.sqrt_one_minus_alphas_cumprod, t, x).view(-1, 1)
        
        # --- PREDICT X0 DIRECTLY (Structural Prediction) ---
        pred_x0 = self.denoise_fn(denoise_input, nl)
        pred_x0 = _resize_like(pred_x0, x)

        # Clip Residual safely to physical bounds [-2, 2]
        if clip_denoised: 
            pred_x0.clamp_(-2.0, 2.0)

        model_mean, model_logv = self.q_posterior(pred_x0, x, t)
        return model_mean, model_logv

    @torch.no_grad()
    def p_sample(self, x, t, cond=None, clip_denoised=True): 
        mean, logv = self.p_mean_variance(x, t, clip_denoised=clip_denoised, cond=cond)
        is_pos = (t > 0).any() if torch.is_tensor(t) else t > 0
        noise = torch.randn_like(x) if is_pos else torch.zeros_like(x)
        return mean + (0.5 * logv).exp() * noise

    @torch.no_grad()
    def super_resolution(self, x_in, continous=False):
        device = self.betas.device
        cond = x_in['SR'].to(device)
        ref = x_in['RES']
        
        b = ref.shape[0]
        spatial_dims = ref.shape[2:] 
        
        img = torch.randn((b, self.channels, *spatial_dims), device=device)
        for i in reversed(range(0, self.num_timesteps)):
            img = self.p_sample(img, torch.tensor(i, device=device, dtype=torch.long), cond, clip_denoised=True)
        return img 

    def forward(self, data):
        # Target = True Unscaled Residual
        x_start = data['RES']
        cond = data['SR']
        
        b = x_start.size(0)
        t = torch.randint(0, self.num_timesteps, (b,), device=x_start.device, dtype=torch.long)
        
        noise = torch.randn_like(x_start)
        x_noisy = self.q_sample(x_start=x_start, t=t, noise=noise)
        
        if cond.shape[-3:] != x_noisy.shape[-3:]: cond = _resize_like(cond, x_noisy)
        model_input = torch.cat([cond, x_noisy], dim=1)
        
        # Network prediction (happens in FP16 for speed)
        pred_x0 = self.denoise_fn(model_input, t)
        
        # --- THE FIX: Cast to FP32 before calculating the squared error ---
        # This mathematically eliminates the 6k iteration NaN crash.
        pred_x0_fp32 = pred_x0.float()
        x_start_fp32 = x_start.float()
        
        # Calculate loss in FP32
        loss = self.loss_func(pred_x0_fp32, x_start_fp32)

        # Apply weights
        signal_mask = (torch.abs(x_start_fp32) > 0.01).float()
        weight_map = 1.0 + (999.0 * signal_mask)
        
        weighted_loss = loss * weight_map
        loss_normalized = weighted_loss.sum() / weight_map.sum()

        return loss_normalized