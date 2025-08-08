# FIXME: Not a "diffusion model" in the strict sense: there's no alphas, betas, square roots or gaussian noise specifically...
# This model is more of a "denoiser"

import os
import time
import math
from typing import List, Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt


# Robust device selection (MPS on Mac, then CUDA, then CPU)
if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")


# =========================
# Diffusion utilities
# =========================
def make_beta_schedule(timesteps: int = 1000, schedule: str = "linear") -> torch.Tensor:
    if schedule == "linear":
        beta_start, beta_end = 1e-4, 2e-2
        return torch.linspace(beta_start, beta_end, timesteps)
    elif schedule == "cosine":
        # https://arxiv.org/abs/2102.09672
        s = 0.008
        steps = timesteps + 1
        t = torch.linspace(0, timesteps, steps) / timesteps
        alphas_cumprod = torch.cos((t + s) / (1 + s) * math.pi / 2) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return betas.clamp(0.0001, 0.9999)
    else:
        raise ValueError(f"Unknown schedule: {schedule}")


def extract(a: torch.Tensor, t: torch.Tensor, x_shape: torch.Size):
    # a: [T], t: [B] -> [B, 1, 1, 1] for broadcasting
    b = t.shape[0]
    # Ensure tensor and indices are on the same device (MPS/CUDA require this)
    a = a.to(t.device)
    out = a.gather(0, t)
    return out.view(b, *((1,) * (len(x_shape) - 1)))


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor):
        half = self.dim // 2
        device = t.device
        emb = math.log(10000) / (half - 1)
        emb = torch.exp(torch.arange(half, device=device) * -emb)
        emb = t.float().unsqueeze(1) * emb.unsqueeze(0)
        emb = torch.cat([emb.sin(), emb.cos()], dim=1)
        if self.dim % 2 == 1:  # zero-pad if odd
            emb = F.pad(emb, (0, 1))
        return emb


class ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, time_dim: int, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_ch)
        self.act = nn.SiLU()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.time_proj = nn.Linear(time_dim, out_ch)
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.res_conv = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor):
        h = self.conv1(self.act(self.norm1(x)))
        # add time embedding
        h = h + self.time_proj(t_emb).unsqueeze(-1).unsqueeze(-1)
        h = self.conv2(self.dropout(self.act(self.norm2(h))))
        return h + self.res_conv(x)


class Down(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, time_dim: int, num_res_blocks: int, dropout: float):
        super().__init__()
        blocks = []
        ch = in_ch
        for _ in range(num_res_blocks):
            blocks.append(ResBlock(ch, out_ch, time_dim, dropout))
            ch = out_ch
        self.blocks = nn.ModuleList(blocks)
        self.down = nn.Conv2d(out_ch, out_ch, 3, stride=2, padding=1)

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor):
        # Run residual blocks at this resolution, keep only the last feature as skip
        for block in self.blocks:
            x = block(x, t_emb)
        skip = x
        x = self.down(x)
        return x, skip


class Up(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, time_dim: int, num_res_blocks: int, dropout: float):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        blocks = []
        # First block sees concatenated channels (in_ch + skip_ch) -> out_ch
        blocks.append(ResBlock(in_ch + skip_ch, out_ch, time_dim, dropout))
        # Remaining blocks keep channels at out_ch
        for _ in range(max(num_res_blocks - 1, 0)):
            blocks.append(ResBlock(out_ch, out_ch, time_dim, dropout))
        self.blocks = nn.ModuleList(blocks)

    def forward(self, x: torch.Tensor, skips: List[torch.Tensor], t_emb: torch.Tensor):
        x = self.up(x)
        skip = skips.pop()
        # center-crop or pad if shapes differ due to rounding
        dh = skip.shape[-2] - x.shape[-2]
        dw = skip.shape[-1] - x.shape[-1]
        if dh != 0 or dw != 0:
            x = F.pad(x, (dw // 2, dw - dw // 2, dh // 2, dh - dh // 2))
        x = torch.cat([x, skip], dim=1)
        for block in self.blocks:
            x = block(x, t_emb)
        return x


class UNet(nn.Module):
    """
    A compact U-Net suited for MNIST (28x28) and other small images.
    Depth: 2 downs (28->14->7), 2 ups.
    """
    def __init__(
        self,
        in_channels: int = 1,
        base_channels: int = 64,
        channel_mults: Tuple[int, ...] = (1, 2, 4),
        num_res_blocks: int = 2,
        time_dim: int = 256,
        dropout: float = 0.0,
        out_channels: Optional[int] = None,
    ):
        super().__init__()
        out_channels = out_channels or in_channels
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(time_dim),
            nn.Linear(time_dim, time_dim * 4),
            nn.SiLU(),
            nn.Linear(time_dim * 4, time_dim),
        )

        # Initial conv
        self.in_conv = nn.Conv2d(in_channels, base_channels, 3, padding=1)

        chs = [base_channels * m for m in channel_mults]
        downs = []
        in_ch = base_channels
        skip_chs = []
        # Build downs (skip last mult as bottleneck target)
        for m in channel_mults[:-1]:
            out_ch = base_channels * m
            downs.append(Down(in_ch, out_ch, time_dim, num_res_blocks, dropout))
            skip_chs.append(out_ch)
            in_ch = out_ch
        self.downs = nn.ModuleList(downs)

        # Bottleneck
        mid_ch = chs[-1]
        self.mid1 = ResBlock(in_ch, mid_ch, time_dim, dropout)
        self.mid2 = ResBlock(mid_ch, mid_ch, time_dim, dropout)

        # Ups - mirror of downs; handle single skip per resolution
        ups = []
        rev_mults = list(channel_mults[:-1])[::-1]
        up_in = mid_ch
        for m, skip_ch in zip(rev_mults, reversed(skip_chs)):
            out_ch = base_channels * m
            ups.append(Up(in_ch=up_in, skip_ch=skip_ch, out_ch=out_ch, time_dim=time_dim, num_res_blocks=num_res_blocks, dropout=dropout))
            up_in = out_ch
        self.ups = nn.ModuleList(ups)

        self.out_norm = nn.GroupNorm(8, up_in)
        self.out_act = nn.SiLU()
        self.out_conv = nn.Conv2d(up_in, out_channels, 1)

    def forward(self, x: torch.Tensor, t: torch.Tensor):
        t_emb = self.time_mlp(t)  # [B, time_dim]
        x = self.in_conv(x)

        # Encoder
        skips_all: List[torch.Tensor] = []
        for down in self.downs:
            x, skip = down(x, t_emb)
            skips_all.append(skip)

        # Middle
        x = self.mid1(x, t_emb)
        x = self.mid2(x, t_emb)

        # Decoder
        for up in self.ups:
            x = up(x, skips_all, t_emb)

        x = self.out_conv(self.out_act(self.out_norm(x)))
        return x


class GaussianDiffusion(nn.Module):
    """
    DDPM wrapper with fixed beta schedule. Trains to predict epsilon (noise).
    """
    def __init__(
        self,
        model: nn.Module,
        image_size: int = 28,
        timesteps: int = 1000,
        beta_schedule: str = "linear",
    ):
        super().__init__()
        self.model = model
        self.image_size = image_size
        self.timesteps = timesteps

        betas = make_beta_schedule(timesteps=timesteps, schedule=beta_schedule)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("alphas_cumprod_prev", alphas_cumprod_prev)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))
        self.register_buffer("sqrt_recip_alphas", torch.sqrt(1.0 / alphas))
        self.register_buffer(
            "posterior_variance",
            betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod),
        )

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: Optional[torch.Tensor] = None):
        if noise is None:
            noise = torch.randn_like(x0)
        return extract(self.sqrt_alphas_cumprod, t, x0.shape) * x0 + \
               extract(self.sqrt_one_minus_alphas_cumprod, t, x0.shape) * noise

    def p_losses(self, x0: torch.Tensor, t: torch.Tensor):
        noise = torch.randn_like(x0)
        x_noisy = self.q_sample(x0, t, noise)
        noise_pred = self.model(x_noisy, t)
        return F.mse_loss(noise_pred, noise)

    @torch.no_grad()
    def sample(self, batch_size: int, channels: int = 1) -> torch.Tensor:
        img = torch.randn(batch_size, channels, self.image_size, self.image_size, device=self.betas.device)
        for i in reversed(range(0, self.timesteps)):
            t = torch.full((batch_size,), i, device=self.betas.device, dtype=torch.long)
            eps = self.model(img, t)
            beta_t = extract(self.betas, t, img.shape)
            sqrt_one_minus_alpha_cumprod_t = extract(self.sqrt_one_minus_alphas_cumprod, t, img.shape)
            sqrt_recip_alpha_t = extract(self.sqrt_recip_alphas, t, img.shape)

            # DDPM update
            mean = sqrt_recip_alpha_t * (img - beta_t / sqrt_one_minus_alpha_cumprod_t * eps)
            if i > 0:
                noise = torch.randn_like(img)
                var = extract(self.posterior_variance, t, img.shape)
                img = mean + torch.sqrt(var) * noise
            else:
                img = mean
        return img.clamp(-1, 1)


# =========================
# Convenience factory
# =========================
def build_diffusion_unet(
    in_channels: int = 1,
    base_channels: int = 64,
    channel_mults: Tuple[int, ...] = (1, 2, 4),
    num_res_blocks: int = 2,
    dropout: float = 0.0,
    time_dim: int = 256,
    image_size: int = 28,
    timesteps: int = 1000,
    beta_schedule: str = "linear",
) -> GaussianDiffusion:
    net = UNet(
        in_channels=in_channels,
        base_channels=base_channels,
        channel_mults=channel_mults,
        num_res_blocks=num_res_blocks,
        time_dim=time_dim,
        dropout=dropout,
        out_channels=in_channels,
    ).to(DEVICE)
    return GaussianDiffusion(net, image_size=image_size, timesteps=timesteps, beta_schedule=beta_schedule).to(DEVICE)


# =========================
# Model Save/Load
# =========================
MODEL_DIR = "./models"


def save_model(model: nn.Module, path: Optional[str] = None):
    if path is None:
        os.makedirs(MODEL_DIR, exist_ok=True)
        time_sig = time.strftime("%F_%H-%M-%S")
        path = os.path.join(MODEL_DIR, f"{time_sig}.pth")
    # save state_dict for portability
    torch.save(model.state_dict(), path)
    return path


def save_model_and_graph(model: nn.Module, graph, model_dir: Optional[str] = None):
    model_path = os.path.join(MODEL_DIR, "model.pth")
    graph_path = os.path.join(MODEL_DIR, "graph.svg")

    if model_dir is None:
        time_sig = time.strftime("%F_%H-%M-%S")
        both_path = os.path.join(MODEL_DIR, time_sig)
        os.makedirs(both_path, exist_ok=False)
        model_path = os.path.join(both_path, "model.pth")
        graph_path = os.path.join(both_path, "graph.svg")

    torch.save(model.state_dict(), model_path)
    plt.savefig(graph_path)
    print(f"Model saved \"{model_path}\" and graph saved \"{graph_path}\"")
    return model_path, graph_path


def load_model(
    path: str,
    in_channels: int = 1,
    base_channels: int = 64,
    channel_mults: Tuple[int, ...] = (1, 2, 4),
    num_res_blocks: int = 2,
    dropout: float = 0.0,
    time_dim: int = 256,
    image_size: int = 28,
    timesteps: int = 1000,
    beta_schedule: str = "linear",
) -> GaussianDiffusion:
    model = build_diffusion_unet(
        in_channels=in_channels,
        base_channels=base_channels,
        channel_mults=channel_mults,
        num_res_blocks=num_res_blocks,
        dropout=dropout,
        time_dim=time_dim,
        image_size=image_size,
        timesteps=timesteps,
        beta_schedule=beta_schedule,
    )
    sd = torch.load(path, map_location=DEVICE)
    model.load_state_dict(sd, strict=False)
    return model


def save_optimizer(optimizer):
    pass