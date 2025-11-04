# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------
# References:
# GLIDE: https://github.com/openai/glide-text2im
# MAE: https://github.com/facebookresearch/mae/blob/main/models_mae.py
# --------------------------------------------------------

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
from timm.models.vision_transformer import PatchEmbed, Attention, Mlp
from functools import partial  
from models.rope import VisionRotaryEmbedding, rotate_half

def build_mlp(hidden_size, projector_dim, z_dim):
    return nn.Sequential(
                nn.Linear(hidden_size, projector_dim),
                nn.SiLU(),
                nn.Linear(projector_dim, projector_dim),
                nn.SiLU(),
                nn.Linear(projector_dim, z_dim),
            )

def modulate(x, shift, scale):
    return x * (1 + scale) + shift

#################################################################################
#               Embedding Layers for Timesteps and Class Labels                 #
#################################################################################            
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
    def positional_embedding(t, dim, max_period=10000):
        """
        Create sinusoidal timestep embeddings.
        :param t: a 1-D Tensor of N indices, one per batch element.
                          These may be fractional.
        :param dim: the dimension of the output.
        :param max_period: controls the minimum frequency of the embeddings.
        :return: an (N, D) Tensor of positional embeddings.
        """
        # https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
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
        self.timestep_embedding = self.positional_embedding
        t_freq = self.timestep_embedding(t, dim=self.frequency_embedding_size).to(t.dtype)
        t_emb = self.mlp(t_freq)
        return t_emb


class LabelEmbedder(nn.Module):
    """
    Embeds class labels into vector representations. Also handles label dropout for classifier-free guidance.
    """
    def __init__(self, num_classes, hidden_size, dropout_prob):
        super().__init__()
        use_cfg_embedding = dropout_prob > 0
        self.embedding_table = nn.Embedding(num_classes + use_cfg_embedding, hidden_size)
        self.num_classes = num_classes
        self.dropout_prob = dropout_prob

    def token_drop(self, labels, force_drop_ids=None):
        """
        Drops labels to enable classifier-free guidance.
        """
        if force_drop_ids is None:
            drop_ids = torch.rand(labels.shape[0], device=labels.device) < self.dropout_prob
        else:
            drop_ids = force_drop_ids == 1
        labels = torch.where(drop_ids, self.num_classes, labels)
        return labels

    def forward(self, labels, train, force_drop_ids=None):
        use_dropout = self.dropout_prob > 0
        if (train and use_dropout) or (force_drop_ids is not None):
            labels = self.token_drop(labels, force_drop_ids)
        embeddings = self.embedding_table(labels)
        return embeddings


#################################################################################
#                                 Attention Block                               #
#################################################################################

class Attention(nn.Module):
    def __init__(
            self,
            dim: int,
            num_heads: int = 8,
            qkv_bias: bool = False,
            qk_norm: bool = False,
            attn_drop: float = 0.,
            proj_drop: float = 0.,
            norm_layer: nn.Module = nn.LayerNorm,
            distance_aware: bool = False,
    ) -> None:
        super().__init__()
        assert dim % num_heads == 0, 'dim should be divisible by num_heads'
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.distance_aware = distance_aware
        if distance_aware:
            self.qkv_d = nn.Linear(dim, dim * 3, bias=False)
        self.q_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor, freqs_cos, freqs_sin, attn_type='fused_attn', delta_t=None) -> torch.Tensor:
        B, N, C = x.shape
        if self.distance_aware:
            qkv = self.qkv(x) + self.qkv_d(delta_t)
        else:
            qkv = self.qkv(x)
        if attn_type == 'flash_attn':   # q, k, v: (B, N, n_head, d_head)
            qkv = qkv.reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 1, 3, 4)
        else:                           # q, k, v: (B, n_head, N, d_head)
            qkv = qkv.reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        ori_dtype = qkv.dtype
        q, k, v = qkv.unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)
        
        q = q * freqs_cos + rotate_half(q) * freqs_sin
        k = k * freqs_cos + rotate_half(k) * freqs_sin
        q, k = q.to(ori_dtype), k.to(ori_dtype)

        if attn_type == 'flash_attn':
            try:
                from flash_attn import flash_attn_func
            except ImportError:
                raise ImportError("flash_attn is not installed")
            x = flash_attn_func(
                q, k, v,
                dropout_p=self.attn_drop.p if self.training else 0.,
            )
            x = x.reshape(B, N, C)
        elif attn_type == 'fused_attn':
            x = F.scaled_dot_product_attention(
                q, k, v,
                dropout_p=self.attn_drop.p if self.training else 0.,
            )
            x = x.transpose(1, 2).reshape(B, N, C)
        else:
            q = q * self.scale
            attn = q @ k.transpose(-2, -1)
            attn = attn.softmax(dim=-1)
            attn = self.attn_drop(attn)
            x = attn @ v
            x = x.transpose(1, 2).reshape(B, N, C)

        x = self.proj(x)
        x = self.proj_drop(x)
        return x


#################################################################################
#                                 Core TiM Model                                #
#################################################################################

class TiMBlock(nn.Module):
    """
    A TiM block with adaptive layer norm zero (adaLN-Zero) conditioning.
    """
    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0, **block_kwargs):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(
            hidden_size, 
            num_heads=num_heads, 
            qkv_bias=True, 
            qk_norm=block_kwargs.get("qk_norm", False),
            norm_layer=partial(nn.LayerNorm, eps=1e-6),
            distance_aware=block_kwargs.get("distance_aware", False),
        )
        if "fused_attn" in block_kwargs.keys():
            self.attn.fused_attn = block_kwargs["fused_attn"]
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        approx_gelu = lambda: nn.GELU(approximate="tanh")
        self.mlp = Mlp(
            in_features=hidden_size, hidden_features=mlp_hidden_dim, act_layer=approx_gelu, drop=0
            )
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True)
        )

    def forward(self, x, c, freqs_cos, freqs_sin, attn_type, delta_t=None):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.adaLN_modulation(c).chunk(6, dim=-1)
        )
        x = x + gate_msa * self.attn(modulate(self.norm1(x), shift_msa, scale_msa), freqs_cos, freqs_sin, attn_type, delta_t)
        x = x + gate_mlp * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))

        return x


class FinalLayer(nn.Module):
    """
    The final layer of TiM.
    """
    def __init__(self, hidden_size, patch_size, out_channels):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True)
        )

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=-1)
        x = modulate(self.norm_final(x), shift, scale)
        x = self.linear(x)

        return x


class TiM(nn.Module):
    """
    Diffusion model with a Transformer backbone.
    """
    def __init__(
        self,
        input_size=32,
        patch_size=2,
        in_channels=4,
        hidden_size=1152,
        decoder_hidden_size=768,
        encoder_depth=8,
        depth=28,
        num_heads=16,
        mlp_ratio=4.0,
        class_dropout_prob=0.1,
        num_classes=1000,
        z_dims=[768],
        projector_dim=2048,
        # new args
        new_condition: str = 't-r',
        use_new_embed: bool = False,
        **block_kwargs # qk_norm
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = in_channels
        self.patch_size = patch_size
        self.num_heads = num_heads
        self.num_classes = num_classes
        self.encoder_depth = encoder_depth
        self.z_dims = z_dims
        # new args
        self.new_condition = new_condition
        self.use_new_embed = use_new_embed

        self.x_embedder = PatchEmbed(
            input_size, patch_size, in_channels, hidden_size, bias=True
            )
        if use_new_embed:
            self.delta_embedder = TimestepEmbedder(hidden_size)
        self.t_embedder = TimestepEmbedder(hidden_size) # timestep embedding type
        self.y_embedder = LabelEmbedder(num_classes, hidden_size, class_dropout_prob)
        num_patches = self.x_embedder.num_patches
        self.rope = VisionRotaryEmbedding(head_dim=hidden_size//num_heads)

        self.blocks = nn.ModuleList([
            TiMBlock(hidden_size, num_heads, mlp_ratio=mlp_ratio, **block_kwargs) for _ in range(depth)
        ])
        self.projectors = nn.ModuleList([
            build_mlp(hidden_size, projector_dim, z_dim) for z_dim in z_dims
        ])
        self.final_layer = FinalLayer(decoder_hidden_size, patch_size, self.out_channels)
        self.initialize_weights()

    def get_rope(self, h, w, attn_type):
        grid_h = torch.arange(h)
        grid_w = torch.arange(w)
        grid = torch.meshgrid(grid_h, grid_w, indexing='xy') 
        grid = torch.stack(grid, dim=0).reshape(2, -1).unsqueeze(0)
        freqs_cos, freqs_sin = self.rope.get_cached_2d_rope_from_grid(grid)
        if attn_type == 'flash_attn':    # (1, N, 1, d_head)
            return freqs_cos.unsqueeze(2), freqs_sin.unsqueeze(2)
        else:                            # (1, 1, N, d_head)
            return freqs_cos.unsqueeze(1), freqs_sin.unsqueeze(1)
        
    def initialize_weights(self):
        # Initialize transformer layers:
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)

        # Initialize patch_embed like nn.Linear (instead of nn.Conv2d):
        w = self.x_embedder.proj.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        nn.init.constant_(self.x_embedder.proj.bias, 0)

        # Initialize label embedding table:
        nn.init.normal_(self.y_embedder.embedding_table.weight, std=0.02)

        # Initialize timestep embedding MLP:
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

        # Initialize new delta embedding MLP:
        if self.use_new_embed:
            nn.init.normal_(self.delta_embedder.mlp[0].weight, std=0.02)
            nn.init.normal_(self.delta_embedder.mlp[2].weight, std=0.02)

        # Zero-out adaLN modulation layers in TiM blocks:
        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        # Zero-out output layers:
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

    def unpatchify(self, x, patch_size=None):
        """
        x: (N, T, patch_size**2 * C)
        imgs: (N, C, H, W)
        """
        c = self.out_channels
        p = self.x_embedder.patch_size[0] if patch_size is None else patch_size
        h = w = int(x.shape[1] ** 0.5)
        assert h * w == x.shape[1]

        x = x.reshape(shape=(x.shape[0], h, w, p, p, c))
        x = torch.einsum('nhwpqc->nchpwq', x)
        imgs = x.reshape(shape=(x.shape[0], c, h * p, w * p))
        return imgs
    
    def get_delta_embed(self, t, r):
        if self.use_new_embed:
            delta_embedder = self.delta_embedder
        else:
            delta_embedder = self.t_embedder
        if self.new_condition == 't-r':
            delta_embed = delta_embedder(t-r)
        elif self.new_condition == 'r':
            delta_embed = delta_embedder(r)
        elif self.new_condition == 't,r':
            delta_embed = self.t_embedder(t) + delta_embedder(r)
        elif self.new_condition == 't,t-r':
            delta_embed = self.t_embedder(t) + delta_embedder(t-r)
        elif self.new_condition == 'r,t-r':
            delta_embed = self.t_embedder(r) + delta_embedder(t-r)
        elif self.new_condition == 't,r,t-r':
            delta_embed = self.t_embedder(t) + self.t_embedder(r) + delta_embedder(t-r)
        else:
            raise NotImplementedError
        return delta_embed

    def forward(self, x, t, r, y, attn_type='fused_attn', derivative=False):
        """
        Forward pass of TiM.
        x: (N, C, H, W) tensor of spatial inputs (images or latent representations of images)
        t: (N,) tensor of diffusion timesteps
        r: (N,) tensor of "next" diffusion timesteps
        y: (N,) tensor of class labels  
        """
        B, C, H, W = x.shape 
        x = self.x_embedder(x) 
        T, D = x.shape[1], x.shape[2]

        # timestep and class embedding
        t_embed = self.t_embedder(t).unsqueeze(1)                   # (N, 1, D)
        delta_embed = self.get_delta_embed(t, r).unsqueeze(1)    # (N, 1, D)
        y = self.y_embedder(y, self.training).unsqueeze(1)             # (N, 1, D)
        c = t_embed + delta_embed + y                             # (N, 1, D)

        freqs_cos, freqs_sin = self.get_rope(
            int(H/self.patch_size), int(W/self.patch_size), attn_type
        )
        zs = []
        for i, block in enumerate(self.blocks):
            x = block(x, c, freqs_cos, freqs_sin, attn_type, delta_embed)
            if (i + 1) == self.encoder_depth:
                zs = [projector(x) for projector in self.projectors]

        x = self.final_layer(x, c)                # (N, T, patch_size ** 2 * out_channels)
        x = self.unpatchify(x)                   # (N, out_channels, H, W)

        return x, zs
    
    def ckpt_wrapper(self, module):
        def ckpt_forward(*inputs):
            outputs = module(*inputs)
            return outputs
        return ckpt_forward

#################################################################################
#                                   TiM Configs                                  #
#################################################################################

def TiM_XL_2(**kwargs):
    return TiM(depth=28, hidden_size=1152, decoder_hidden_size=1152, patch_size=2, num_heads=16, **kwargs)

def TiM_XL_4(**kwargs):
    return TiM(depth=28, hidden_size=1152, decoder_hidden_size=1152, patch_size=4, num_heads=16, **kwargs)

def TiM_XL_8(**kwargs):
    return TiM(depth=28, hidden_size=1152, decoder_hidden_size=1152, patch_size=8, num_heads=16, **kwargs)

def TiM_L_2(**kwargs):
    return TiM(depth=24, hidden_size=1024, decoder_hidden_size=1024, patch_size=2, num_heads=16, **kwargs)

def TiM_L_4(**kwargs):
    return TiM(depth=24, hidden_size=1024, decoder_hidden_size=1024, patch_size=4, num_heads=16, **kwargs)

def TiM_L_8(**kwargs):
    return TiM(depth=24, hidden_size=1024, decoder_hidden_size=1024, patch_size=8, num_heads=16, **kwargs)

def TiM_B_2(**kwargs):
    return TiM(depth=12, hidden_size=768, decoder_hidden_size=768, patch_size=2, num_heads=12, **kwargs)

def TiM_B_4(**kwargs):
    return TiM(depth=12, hidden_size=768, decoder_hidden_size=768, patch_size=4, num_heads=12, **kwargs)

def TiM_B_8(**kwargs):
    return TiM(depth=12, hidden_size=768, decoder_hidden_size=768, patch_size=8, num_heads=12, **kwargs)

def TiM_S_2(**kwargs):
    return TiM(depth=12, hidden_size=384, patch_size=2, num_heads=6, **kwargs)

def TiM_S_4(**kwargs):
    return TiM(depth=12, hidden_size=384, patch_size=4, num_heads=6, **kwargs)

def TiM_S_8(**kwargs):
    return TiM(depth=12, hidden_size=384, patch_size=8, num_heads=6, **kwargs)


TiM_models = {
    'TiM-XL/2': TiM_XL_2,  'TiM-XL/4': TiM_XL_4,  'TiM-XL/8': TiM_XL_8,
    'TiM-L/2':  TiM_L_2,   'TiM-L/4':  TiM_L_4,   'TiM-L/8':  TiM_L_8,
    'TiM-B/2':  TiM_B_2,   'TiM-B/4':  TiM_B_4,   'TiM-B/8':  TiM_B_8,
    'TiM-S/2':  TiM_S_2,   'TiM-S/4':  TiM_S_4,   'TiM-S/8':  TiM_S_8,
}

