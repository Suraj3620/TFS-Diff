import logging, os
from collections import OrderedDict
import torch
import torch.nn as nn
import model.networks as networks
from .base_model import BaseModel
logger = logging.getLogger('base')

class DDPM(BaseModel):
    def __init__(self, opt):
        super().__init__(opt)
        self.data = None
        self.SR = None
        self.HR = None
        
        # This is the main model, the generator.
        self.netG = networks.define_G(opt).to(self.device)

        # --- Read loss parameters from Config ---
        train_opt = opt.get('train', {})
        loss_type = train_opt.get('loss_type', 'l1')
        lambda_img = train_opt.get('lambda_img', 0.0)   
        use_ssim = train_opt.get('use_ssim', False)
        lambda_lpips = train_opt.get('lambda_lpips', 0.0)

        logger.info(f"[Loss Config] Type: {loss_type}, Img: {lambda_img}, SSIM: {use_ssim}, LPIPS: {lambda_lpips}")

        self.netG.set_loss(loss_type=loss_type, lambda_img=lambda_img, use_ssim=use_ssim, lambda_lpips=lambda_lpips)
        
        self.begin_epoch = 0
        self.begin_step  = 0
        self.schedule_phase = None

        # Set up the noise schedule
        self.set_new_noise_schedule(opt['model']['beta_schedule']['train'], schedule_phase='train')

        if self.opt['phase'] == 'train':
            self.netG.train()
            optim_params = list(self.netG.parameters())
            opt_train = opt['train']
            if opt_train['optimizer']['type'].lower() == 'adamw':
                self.optG = torch.optim.AdamW(optim_params,
                                              lr=opt_train['optimizer']['lr'],
                                              weight_decay=opt_train['optimizer'].get('weight_decay', 0.0))
            else:
                self.optG = torch.optim.Adam(optim_params,
                                             lr=opt_train['optimizer']['lr'])
            self.log_dict = OrderedDict()

            if opt_train['lr_scheduler'].get('type') == 'cosine_annealing':
                self.schedG = torch.optim.lr_scheduler.CosineAnnealingLR(
                    self.optG,
                    T_max=opt_train['n_iter'],
                    eta_min=opt_train['lr_scheduler'].get('eta_min', 1e-7)
                )
            else:
                self.schedG = None

        self.load_network()
        self.scaler = torch.cuda.amp.GradScaler(enabled=True)

    def feed_data(self, data):
        self.data = {}
        for k, v in data.items():
            self.data[k] = v.to(self.device) if torch.is_tensor(v) else v

        if 'HR' in self.data and torch.is_tensor(self.data['HR']):
            self.HR = self.data['HR']
        else:
            raise KeyError("Batch is missing 'HR' tensor.")

    def optimize_parameters(self, current_step):
        # Accumulation steps (Simulates Batch Size 16 = 4 * 4)
        ACCUM_STEPS = 8
        
        # Automatic Mixed Precision
        with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=True):
            loss = self.netG(self.data)
            loss = loss / ACCUM_STEPS # Normalize loss
        
        # Scale the loss and call backward
        self.scaler.scale(loss).backward()
        
        # Only update weights every ACCUM_STEPS
        if current_step % ACCUM_STEPS == 0:
            # Unscale gradients before clipping so the clipping threshold is accurate
            self.scaler.unscale_(self.optG)
            
            # Clip gradients to prevent explosion from sudden dense batches
            torch.nn.utils.clip_grad_norm_(self.netG.parameters(), max_norm=1.0)
            
            # Step optimizer and update scaler
            self.scaler.step(self.optG)
            self.scaler.update()
            
            # Safely zero out gradients using set_to_none=True for better memory efficiency
            self.optG.zero_grad(set_to_none=True)

        # Log the "real" loss (scaled back up)
        loss_val = loss.item() * ACCUM_STEPS
        self.log_dict['loss_total'] = loss_val
        self.log_dict['loss_eps'] = loss_val

    def test(self, continous=False):
        self.netG.eval()
        with torch.no_grad():
            if isinstance(self.netG, nn.DataParallel):
                self.SR = self.netG.module.super_resolution(self.data, continous)
            else:
                self.SR = self.netG.super_resolution(self.data, continous)
        self.netG.train()

    def sample(self, batch_size=1, continous=False):
        self.netG.eval()
        with torch.no_grad():
            if isinstance(self.netG, nn.DataParallel):
                self.SR = self.netG.module.sample(batch_size, continous)
            else:
                self.SR = self.netG.sample(batch_size, continous)
        self.netG.train()

    def set_new_noise_schedule(self, schedule_opt, schedule_phase='train'):
        if self.schedule_phase is None or self.schedule_phase != schedule_phase:
            self.schedule_phase = schedule_phase
            if isinstance(self.netG, nn.DataParallel):
                self.netG.module.set_new_noise_schedule(schedule_opt, self.device)
            else:
                self.netG.set_new_noise_schedule(schedule_opt, self.device)

    def get_current_log(self):
        return getattr(self, 'log_dict', {})

    def get_current_visuals(self, need_LR=False, sample=False):
        vis = OrderedDict()
        if self.SR is None:
            # If optimize_parameters hasn't run, we might not have SR.
            # But during validation, test() sets self.SR.
            raise RuntimeError("self.SR is None; run optimize_parameters() or test() first.")
        
        vis['SR'] = self.SR.detach().float()

        hr = self.HR
        if hr is None and isinstance(self.data, dict) and 'HR' in self.data:
            hr = self.data['HR']
        vis['HR'] = hr.detach().float()

        cond = None
        if isinstance(self.data, dict):
            cond = self.data.get('SR', None)
        
        if cond is not None:
            if cond.dim() == 3: cond = cond.unsqueeze(0)
            # Channel 0 is Baseline (LR_UP), Channel 1 is CT
            lr_up = cond[:, 0:1]
            ct    = cond[:, 1:2]
            vis['LR_UP'] = lr_up.detach().float()
            vis['CT']    = ct.detach().float()

        return vis

    def print_network(self):
        s, n = self.get_network_description(self.netG)
        name = f'{self.netG.__class__.__name__}'
        logger.info('Network G structure: {}, params: {:,d}'.format(name, n))
        logger.info(s)

    def save_network(self, epoch, iter_step):
        gen_path = os.path.join(self.opt['path']['checkpoint'], f'I{iter_step}_E{epoch}_gen.pth')
        opt_path = os.path.join(self.opt['path']['checkpoint'], f'I{iter_step}_E{epoch}_opt.pth')
        net = self.netG.module if isinstance(self.netG, nn.DataParallel) else self.netG
        state = {k: v.cpu() for k, v in net.state_dict().items()}
        torch.save(state, gen_path)
        opt_state = {'epoch': epoch, 'iter': iter_step, 'optimizer': self.optG.state_dict()}
        torch.save(opt_state, opt_path)
        logger.info(f'Saved model in [{gen_path}]')
        
    def load_network(self):
        if not hasattr(self, 'begin_epoch'): self.begin_epoch = 0
        if not hasattr(self, 'begin_step'):  self.begin_step  = 0
        p = self.opt['path']
        resume = p.get('resume_state') or ""
        pretrain = p.get('pretrain_model_G') or ""

        def _load_gen(path):
            state = torch.load(path, map_location='cpu')
            sd = state.get('netG', state) if isinstance(state, dict) else state
            self.netG.load_state_dict(sd, strict=False)
            logger.info(f"[LOAD] netG <- {path}")

        if resume and os.path.exists(resume):
            # Direct path to file logic (simplified for reliability)
            if os.path.isfile(resume):
                _load_gen(resume)
                # Try to load optimizer if it exists nearby
                opt_path = resume.replace('_gen.pth', '_opt.pth')
                if os.path.isfile(opt_path) and self.opt['phase'] == 'train':
                    opt_state = torch.load(opt_path, map_location='cpu')
                    self.optG.load_state_dict(opt_state['optimizer'])
                    self.begin_epoch = int(opt_state.get('epoch', 0))
                    self.begin_step = int(opt_state.get('iter', 0))
                    logger.info(f"[RESUME] epoch={self.begin_epoch}, iter={self.begin_step}")
            elif os.path.isdir(resume):
                # Folder logic
                gens = sorted([f for f in os.listdir(resume) if f.endswith('_gen.pth')])
                if gens:
                    _load_gen(os.path.join(resume, gens[-1]))
        elif pretrain and os.path.isfile(pretrain):
            _load_gen(pretrain)