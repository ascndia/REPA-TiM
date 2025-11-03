import torch
import numpy as np
import torch.nn.functional as F
from transport import Transport

def mean_flat(x):
    """
    Take the mean over all non-batch dimensions.
    """
    return torch.mean(x, dim=list(range(1, len(x.size()))))

def sum_flat(x):
    """
    Take the mean over all non-batch dimensions.
    """
    return torch.sum(x, dim=list(range(1, len(x.size()))))

def expand_t_like_x(t, x):
    """Function to reshape time t to broadcastable dimension of x
    Args:
      t: [batch_dim,], time vector
      x: [batch_dim,...], data point
    """
    dims = [1] * (len(x.size()) - 1)
    t = t.view(t.size(0), *dims)
    return t

def proj_loss(zs, zs_tilde):
    if not zs or not zs_tilde:
        if zs:
            return torch.tensor(0.0, device=zs[0].device, dtype=zs[0].dtype)
        if zs_tilde:
            return torch.tensor(0.0, device=zs_tilde[0].device, dtype=zs_tilde[0].dtype)
        return torch.tensor(0.0)

    proj_loss = 0.
    num_encoders = len(zs)
    
    for z, z_tilde in zip(zs, zs_tilde):
        z_norm = F.normalize(z.float(), dim=-1)
        z_tilde_norm = F.normalize(z_tilde.float(), dim=-1)            
        neg_cos_sim = -(z_norm * z_tilde_norm).sum(dim=-1)
        loss_per_item = mean_flat(neg_cos_sim)
        encoder_loss = loss_per_item.mean()
        proj_loss += encoder_loss
        
    if num_encoders > 0:
        proj_loss /= num_encoders
        
    return proj_loss

class SILoss:
    def __init__(
                self,
                transport: Transport,
                prediction='v',
                projection_loss_fn=proj_loss,
                encoders=[], 
                latents_scale=None,
                latents_bias=None,
                ):
        self.transport = transport
        self.projection_loss_fn = projection_loss_fn

        if prediction != 'v':
            raise NotImplementedError("SILoss currently only supports 'v' prediction.")
        self.prediction = prediction
        
        self.encoders = encoders
        self.latents_scale = latents_scale
        self.latents_bias = latents_bias

    def __call__(self, model, images, model_kwargs=None, zs=None):
        if model_kwargs is None:
            model_kwargs = {}
        
        time_input = self.transport.sample_t(
            batch_size=images.shape[0], 
            dtype=images.dtype, 
            device=images.device
        )
        time_input_b = time_input.view(images.shape[0], 1, 1, 1)

        noises = torch.randn_like(images)
        alpha_t, sigma_t, d_alpha_t, d_sigma_t = self.transport.interpolant(time_input_b)
        model_input = alpha_t * images + sigma_t * noises
        
        if self.prediction == 'v':
            model_target = d_alpha_t * images + d_sigma_t * noises
        else:
            raise NotImplementedError()
        
        model_time_input = self.transport.c_noise(time_input.flatten())
        model_output, zs_tilde = model(model_input, model_time_input, **model_kwargs)
        denoising_loss = mean_flat((model_output - model_target) ** 2)

        proj_loss = torch.tensor(0.0, device=denoising_loss.device, dtype=denoising_loss.dtype)
        if self.projection_loss_fn is not None and zs is not None and zs_tilde is not None:
            proj_loss = self.projection_loss_fn(zs, zs_tilde).to(dtype=denoising_loss.dtype)

        return denoising_loss, proj_loss


class TransitionLoss:
    def __init__(
            self,
            transport: Transport,
            diffusion_ratio: float = 0.0,
            consistency_ratio: float = 0.0,
            derivative_type: str = 'dde',
            differential_epsilon: float = 0.005,
            weight_t_and_r: bool = True,
            weight_time_type: str = 'constant',
            weight_time_tangent: bool=False,
            weight_time_sigmoid: bool=False,
            projection_loss_fn=proj_loss,
            encoders=[],
            use_dir_loss=False,
    ):
        self.transport = transport

        self.projection_loss_fn = projection_loss_fn
        self.encoders = encoders

        self.diffusion_ratio = diffusion_ratio
        self.consistency_ratio = consistency_ratio
        self.derivative_type = derivative_type
        self.differential_epsilon = differential_epsilon
        self.weight_t_and_r = weight_t_and_r
        self.weight_time_type = weight_time_type
        self.weight_time_tangent = weight_time_tangent
        self.weight_time_sigmoid = weight_time_sigmoid

        self.use_dir_loss = use_dir_loss

    @torch.no_grad()
    def dde_derivative(self, model, x, z, t, r, model_kwargs, n_diffusion):
        if n_diffusion == x.size(0):
            return 0
        _dF_dv_dt = torch.zeros_like(x)
        # only calculate the dF_dv_dt when t!=r
        x, z, t, r = x[n_diffusion: ], z[n_diffusion: ], t[n_diffusion: ], r[n_diffusion: ]
        
        # Create a copy of model_kwargs to avoid modifying it in-place
        model_kwargs_dde = model_kwargs.copy()
        for k, v in model_kwargs_dde.items():
            if type(v) == torch.Tensor:
                model_kwargs_dde[k] = model_kwargs_dde[k][n_diffusion: ]
    
        def xfunc(t):
            alpha_t, sigma_t, _, _ = self.transport.interpolant(t)
            x_t = alpha_t * x + sigma_t * z
            model_output, _ = self.model_forward(model, x_t, t, r, model_kwargs_dde)
            return model_output
            
        epsilon = self.differential_epsilon
        fc1_dt = 1 / (2 * epsilon)
        dF_dv_dt = xfunc(t + epsilon) * fc1_dt - xfunc(t - epsilon) * fc1_dt
        _dF_dv_dt[n_diffusion: ] = dF_dv_dt
        return _dF_dv_dt

    def get_enhanced_target(self, model, x_t, t, model_kwargs, null_kwargs, rng_state):
        with torch.no_grad():
            t_input = self.transport.c_noise(t.flatten())
            if self.transport.w_cond > 0:
                F_t_cond = self.model_forward(model, x_t, t_input, t_input, model_kwargs, rng_state)
            else: 
                F_t_cond = 0
            F_t_uncond = self.model_forward(model, x_t, t_input, t_input, null_kwargs, rng_state)
        return F_t_cond, F_t_uncond
    
    @torch.no_grad()
    def jvp_derivative(self, model, x_t, v_t, t, r, model_kwargs, n_diffusion):
        if n_diffusion == x_t.size(0):
            return 0
        _dF_dv_dt = torch.zeros_like(x_t)
        # only calculate the dF_dv_dt when t!=r
        x_t, v_t, t, r = x_t[n_diffusion: ], v_t[n_diffusion: ], t[n_diffusion: ], r[n_diffusion: ]
        for k, v in model_kwargs.items():
            if type(v) == torch.Tensor:
                model_kwargs[k] = model_kwargs[k][n_diffusion: ]
        # model_kwargs['return_zs'] = False
        def model_jvp(x_t, t, r):
            model_kwargs['attn_type'] = 'vanilla_attn'
            # model_kwargs['derivative'] = True
            t_input = self.transport.c_noise(t.flatten())
            r_input = self.transport.c_noise(r.flatten())
            model_output, _ = model(x_t, t_input, r_input, **model_kwargs)
            return model_output
        F_pred, dF_dv_dt = torch.func.jvp(
            lambda x_t, t, r: model_jvp(x_t, t, r),
            (x_t, t, r),
            (v_t, torch.ones_like(t), torch.zeros_like(r))
        )
        _dF_dv_dt[n_diffusion: ] = dF_dv_dt
        return _dF_dv_dt
    
    def sample_t_and_r(self, batch_size, dtype, device):
        t_1 = self.transport.sample_t(batch_size=batch_size, dtype=dtype, device=device)
        t_2 = self.transport.sample_t(batch_size=batch_size, dtype=dtype, device=device)
        # t is the larger one, and r is the smaller one
        t = torch.maximum(t_1, t_2)
        r = torch.minimum(t_1, t_2)
        # some samples with t=r, corresponding to diffusion training
        n_diffusion = round(self.diffusion_ratio * len(t))
        r[: n_diffusion] = t[: n_diffusion]
        # some samples with r=0, corresponding to consistency training
        n_consistency = round(self.consistency_ratio * len(t))
        if n_consistency != 0:
            r[-n_consistency: ] = self.transport.T_min
        return t, r, n_diffusion
    
    def prepare_input(self, batch_size, x, z):
        # sample timestep according to log-normal distribution of sigmas following EDM
        t, r, n_diffusion = self.sample_t_and_r(batch_size=batch_size, dtype=x.dtype, device=x.device)
        # reshape (B, ) -> (B, 1, 1, 1)
        t, r = expand_t_like_x(t, x), expand_t_like_x(r, x)
        # prepere inputs
        alpha_t, sigma_t, d_alpha_t, d_sigma_t = self.transport.interpolant(t)
        x_t = alpha_t * x + sigma_t * z
        v_t = d_alpha_t * x + d_sigma_t * z
        return x_t, v_t, t, r, n_diffusion

    def model_forward(self, model, x_t, t, r, model_kwargs):
        # model_input
        t_input = self.transport.c_noise(t.flatten())
        r_input = self.transport.c_noise(r.flatten())
        # model_output
        model_output, zs_tilde = model(x_t, t_input, r_input, **model_kwargs)
        return model_output, zs_tilde
    
    def __call__(
            self,
            model, 
            images,
            model_kwargs=None,
            zs=None
        ):
        if model_kwargs is None:
            model_kwargs = {}

        batch_size = images.shape[0]
        z = torch.randn_like(images)
        x_t, v_t, t, r, n_diffusion = self.prepare_input(batch_size, images, z)

        # model forward
        F_pred, zs_tilde = self.model_forward(model, x_t, t, r, model_kwargs)

        if self.derivative_type == 'jvp':
            dF_dv_dt = self.jvp_derivative(model, x_t, v_t, t, r, model_kwargs, n_diffusion)
        else:
            dF_dv_dt = self.dde_derivative(model, images, z, t, r, model_kwargs, n_diffusion)

        F_target = self.transport.target(x_t, v_t, images, z, t, r, dF_dv_dt)
        denoising_loss = mean_flat((F_pred - F_target) ** 2)
        denoising_loss = torch.nan_to_num(denoising_loss, nan=0, posinf=1e5, neginf=-1e5)

        if self.use_dir_loss:
            directional_loss = mean_flat(1 - F.cosine_similarity(F_pred, F_target, dim=1))
            directional_loss = torch.nan_to_num(directional_loss, nan=0, posinf=1e5, neginf=-1e5)
            denoising_loss += directional_loss
            
        proj_loss = torch.tensor(0.0, device=denoising_loss.device, dtype=denoising_loss.dtype)
        if self.projection_loss_fn is not None and zs is not None and zs_tilde is not None:
            proj_loss = self.projection_loss_fn(zs, zs_tilde).to(dtype=denoising_loss.dtype)

        return denoising_loss, proj_loss