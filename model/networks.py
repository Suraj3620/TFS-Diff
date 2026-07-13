import functools
import logging
import importlib
import torch
import torch.nn as nn
from torch.nn import init
from model.dit_modules.dit_3d import DiT_3D

logger = logging.getLogger('base')

####################
# initialize
####################

# A standard weight initialization from a normal distribution.
def weights_init_normal(m, std=0.02):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        init.normal_(m.weight.data, 0.0, std)
        if m.bias is not None:
            m.bias.data.zero_()
    elif classname.find('Linear') != -1:
        init.normal_(m.weight.data, 0.0, std)
        if m.bias is not None:
            m.bias.data.zero_()
    elif classname.find('BatchNorm2d') != -1:
        init.normal_(m.weight.data, 1.0, std)
        init.constant_(m.bias.data, 0.0)

# Kaiming initialization, which is often a good choice for networks with ReLU activations.
def weights_init_kaiming(m, scale=1):
    classname = m.__class__.__name__
    if classname.find('Conv2d') != -1:
        init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')
        m.weight.data *= scale
        if m.bias is not None:
            m.bias.data.zero_()
    elif classname.find('Linear') != -1:
        init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')
        m.weight.data *= scale
        if m.bias is not None:
            m.bias.data.zero_()
    elif classname.find('BatchNorm2d') != -1:
        init.constant_(m.weight.data, 1.0)
        init.constant_(m.bias.data, 0.0)

# Orthogonal initialization.
def weights_init_orthogonal(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        init.orthogonal_(m.weight.data, gain=1)
        if m.bias is not None:
            m.bias.data.zero_()
    elif classname.find('Linear') != -1:
        init.orthogonal_(m.weight.data, gain=1)
        if m.bias is not None:
            m.bias.data.zero_()
    elif classname.find('BatchNorm2d') != -1:
        init.constant_(m.weight.data, 1.0)
        init.constant_(m.bias.data, 0.0)

# A helper function to apply one of the above initialization schemes to a network.
def init_weights(net, init_type='kaiming', scale=1, std=0.02):
    logger.info('Initialization method [{:s}]'.format(init_type))
    if init_type == 'normal':
        weights_init_normal_ = functools.partial(weights_init_normal, std=std)
        net.apply(weights_init_normal_)
    elif init_type == 'kaiming':
        weights_init_kaiming_ = functools.partial(weights_init_kaiming, scale=scale)
        net.apply(weights_init_kaiming_)
    elif init_type == 'orthogonal':
        net.apply(weights_init_orthogonal)
    else:
        raise NotImplementedError('initialization method [{:s}] not implemented'.format(init_type))


####################
# define network
####################

# Dynamically loads the diffusion and unet modules to avoid import errors
# if a specific backend isn't available.
def _load_backend(which: str):
    which = which.lower()
    if which not in ('sr3', 'ddpm'):
        raise ValueError(f"Unsupported which_model_G: {which}")

    # Try the absolute path first.
    base_pkg = f"model.{which}_modules"
    try:
        diffusion = importlib.import_module(f"{base_pkg}.diffusion")
        unet = importlib.import_module(f"{base_pkg}.unet")
        return diffusion, unet
    except ModuleNotFoundError:
        # Fallback to a relative path if the first way fails.
        diffusion = importlib.import_module(f".{which}_modules.diffusion", package=__package__)
        unet = importlib.import_module(f".{which}_modules.unet", package=__package__)
        return diffusion, unet

# This function builds the main generator model.
def define_G(opt):
    model_opt = opt['model']
    which = model_opt.get('which_model_G', 'sr3')
    # NEW BLOCK: 3D U-Net Support
    if which == 'unet_3d_attn':
        from model.unet_3d_attn import UNet3D_Attn
        import model.sr3_modules.diffusion as diffusion_module
        
        img_channels = int(model_opt['diffusion']['channels']) # 1
        cond_channels = 2 if model_opt['diffusion']['conditional'] else 0
        total_in = img_channels + cond_channels # 3
        
        # Instantiate the new Attn UNet
        netG = UNet3D_Attn(
            in_channel=total_in,
            out_channel=img_channels,
            inner_channel=64,
            image_size=model_opt['diffusion']['image_size']
        )
        
        netG = diffusion_module.GaussianDiffusion(
            netG,
            image_size=model_opt['diffusion']['image_size'],
            channels=img_channels,
            loss_type='l1',
            conditional=True,
            schedule_opt=model_opt['beta_schedule']['train']
        )
        
        if opt.get('gpu_ids') and opt.get('distributed'):
            netG = nn.DataParallel(netG)
        return netG
    
    if which == 'unet_3d':
        from model.unet_3d import UNet3D
        import model.sr3_modules.diffusion as diffusion_module
        
        img_channels = int(model_opt['diffusion']['channels']) # 1
        cond_channels = 2 if model_opt['diffusion']['conditional'] else 0
        total_in = img_channels + cond_channels # 3
        
        netG = UNet3D(
            in_channel=total_in,
            out_channel=img_channels,
            inner_channel=64,
            image_size=model_opt['diffusion']['image_size']
        )
        
        netG = diffusion_module.GaussianDiffusion(
            netG,
            image_size=model_opt['diffusion']['image_size'],
            channels=img_channels,
            loss_type='l1',
            conditional=True,
            schedule_opt=model_opt['beta_schedule']['train']
        )
        
        if opt.get('gpu_ids') and opt.get('distributed'):
            netG = nn.DataParallel(netG)
        return netG
    if which == 'dit_3d':
        netG = DiT_3D(
            input_size=model_opt['diffusion']['image_size'],
            patch_size=model_opt['dit']['patch_size'],
            in_channels=model_opt['diffusion']['channels'] + (2 if model_opt['diffusion']['conditional'] else 0),
            hidden_size=model_opt['dit']['hidden_size'],
            depth=model_opt['dit']['depth'],
            num_heads=model_opt['dit']['num_heads'],
            mlp_ratio=model_opt['dit'].get('mlp_ratio', 4.0)
        )
        
        # Wrap in Diffusion wrapper (GaussianDiffusion)
        # We need to load the diffusion backend
        diffusion_module = importlib.import_module("model.sr3_modules.diffusion")
        
        netG = diffusion_module.GaussianDiffusion(
            netG,
            image_size=model_opt['diffusion']['image_size'],
            channels=model_opt['diffusion']['channels'],
            loss_type='l1', # Default, will be updated by model.py
            conditional=bool(model_opt['diffusion']['conditional']),
            schedule_opt=model_opt['beta_schedule']['train']
        )
        
        if opt.get('gpu_ids') and opt.get('distributed'):
            assert torch.cuda.is_available()
            netG = nn.DataParallel(netG)
            
        return netG
    
    diffusion, unet = _load_backend(which)

    if ('norm_groups' not in model_opt['unet']) or model_opt['unet']['norm_groups'] is None:
        model_opt['unet']['norm_groups'] = 32

    # Here, we enforce our conditioning setup.
    # The UNet's input will always be 3 channels:
    # 1 for the noisy dose map, and 2 for the conditioning images (LR dose + CT).
    img_channels   = int(model_opt['diffusion'].get('channels', 1))
    is_conditional = bool(model_opt['diffusion'].get('conditional', True))
    cond_channels  = 2 if is_conditional else 0
    expected_in    = img_channels + cond_channels

    cfg_in = int(model_opt['unet'].get('in_channel', expected_in))
    if cfg_in != expected_in:
        logger.warning(
            f"[networks.define_G] Overriding UNet in_channel from {cfg_in} to {expected_in} "
            f"(= {img_channels} noisy + {cond_channels} cond [LR_up, CT])."
        )
        model_opt['unet']['in_channel'] = expected_in

    # First, build the UNet backbone that does the heavy lifting.
    model = unet.UNet(
        in_channel=model_opt['unet']['in_channel'],
        out_channel=model_opt['unet']['out_channel'],
        norm_groups=model_opt['unet']['norm_groups'],
        inner_channel=model_opt['unet']['inner_channel'],
        channel_mults=model_opt['unet']['channel_multiplier'],
        attn_res=model_opt['unet']['attn_res'],
        res_blocks=model_opt['unet']['res_blocks'],
        dropout=model_opt['unet']['dropout'],
        image_size=model_opt['diffusion']['image_size']
    )

    # Then, wrap the UNet in the Gaussian Diffusion module which handles the noise scheduling.
    netG = diffusion.GaussianDiffusion(
        model,
        image_size=model_opt['diffusion']['image_size'],
        channels=img_channels,
        loss_type='l1',
        conditional=is_conditional,
        schedule_opt=model_opt['beta_schedule']['train']
    )

    try:
        netG.cond_channels = cond_channels
    except Exception:
        pass
        
    # If using multiple GPUs, wrap the model in DataParallel.
    if opt.get('gpu_ids') and opt.get('distributed'):
        assert torch.cuda.is_available()
        netG = nn.DataParallel(netG)
    
    return netG