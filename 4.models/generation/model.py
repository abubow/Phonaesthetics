import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(timesteps, dim, max_period=10000):
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(0, half, device=timesteps.device) / half)
    args = timesteps[:, None].float() * freqs[None]
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
    return emb


class LyricsEncoder(nn.Module):
    def __init__(self, vocab_size, embed_dim=256, hidden_dim=512, num_layers=4):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=8,
            dim_feedforward=hidden_dim * 2,
            dropout=0.1,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.proj = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, hidden_dim),
            nn.SiLU()
        )

    def forward(self, tokens, mask=None):
        x = self.embedding(tokens)
        x = self.transformer(x, src_key_padding_mask=mask)
        x = x.masked_fill(mask.unsqueeze(-1), 0.0) if mask is not None else x
        x = x.mean(dim=1)
        return self.proj(x)


class FeatureEncoder(nn.Module):
    def __init__(self, feature_dim, hidden_dim=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU()
        )

    def forward(self, x):
        return self.net(x)


class ConditionalResidual(nn.Module):
    def __init__(self, channels, cond_dim):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, channels)
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.act = nn.SiLU()
        self.cond = nn.Linear(cond_dim, channels * 2)

    def forward(self, x, cond):
        gamma, beta = self.cond(cond).chunk(2, dim=1)
        gamma = gamma.view(gamma.size(0), -1, 1, 1)
        beta = beta.view(beta.size(0), -1, 1, 1)
        h = self.conv1(self.act(self.norm1(x)))
        h = self.conv2(self.act(self.norm2(h)))
        h = h * (1 + gamma) + beta
        return x + h


class ConditionalUNet(nn.Module):
    def __init__(self, mel_bins, max_frames, base_channels=128, cond_dim=512):
        super().__init__()
        self.in_conv = nn.Conv2d(1, base_channels, 3, padding=1)
        self.time_mlp = nn.Sequential(
            nn.Linear(cond_dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim)
        )
        self.downs = nn.ModuleList()
        self.channels = [base_channels]
        in_ch = base_channels
        for mult in [2, 4, 4]:
            out_ch = base_channels * mult
            self.downs.append(nn.ModuleList([
                ConditionalResidual(in_ch, cond_dim),
                ConditionalResidual(in_ch, cond_dim),
                nn.Conv2d(in_ch, out_ch, 4, 2, 1)
            ]))
            in_ch = out_ch
            self.channels.append(in_ch)

        self.mid = nn.ModuleList([
            ConditionalResidual(in_ch, cond_dim),
            ConditionalResidual(in_ch, cond_dim)
        ])

        self.ups = nn.ModuleList()
        for idx in range(len(self.downs) - 1, -1, -1):
            skip_ch = self.channels[idx]
            self.ups.append(nn.ModuleList([
                nn.ConvTranspose2d(in_ch, skip_ch, 4, 2, 1),
                ConditionalResidual(skip_ch, cond_dim),
                ConditionalResidual(skip_ch, cond_dim)
            ]))
            in_ch = skip_ch

        self.out_res = ConditionalResidual(base_channels, cond_dim)
        self.out_norm = nn.GroupNorm(8, base_channels)
        self.out_act = nn.SiLU()
        self.out_conv = nn.Conv2d(base_channels, 1, 3, padding=1)

    def forward(self, x, t, cond):
        cond = cond + self.time_mlp(timestep_embedding(t, cond.size(1)))
        h = self.in_conv(x)
        skips = []
        for res1, res2, down in self.downs:
            h = res1(h, cond)
            h = res2(h, cond)
            skips.append(h)
            h = down(h)
        for mid_block in self.mid:
            h = mid_block(h, cond)
        for up, res1, res2 in self.ups:
            h = up(h)
            skip = skips.pop()
            h = h + skip
            h = res1(h, cond)
            h = res2(h, cond)
        h = self.out_res(h, cond)
        h = self.out_norm(h)
        h = self.out_act(h)
        h = self.out_conv(h)
        return h


class MelProjector(nn.Module):
    def __init__(self, mel_bins, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(mel_bins, hidden_dim, 1),
            nn.GroupNorm(8, hidden_dim),
            nn.SiLU(),
            nn.AdaptiveAvgPool1d(1)
        )

    def forward(self, mel):
        return self.net(mel).squeeze(-1)


class MultiModalDiffusion(nn.Module):
    def __init__(self, vocab_size, feature_dim, mel_bins=80, max_frames=512, hidden_dim=512, base_channels=128):
        super().__init__()
        self.mel_bins = mel_bins
        self.max_frames = max_frames
        self.hidden_dim = hidden_dim
        self.lyrics_encoder = LyricsEncoder(vocab_size, hidden_dim=hidden_dim)
        self.feature_encoder = FeatureEncoder(feature_dim, hidden_dim=hidden_dim)
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU()
        )
        self.unet = ConditionalUNet(mel_bins, max_frames, base_channels, hidden_dim)
        self.mel_projector = MelProjector(mel_bins, hidden_dim)

    def encode_condition(self, lyrics, features, lyrics_mask=None):
        text = self.lyrics_encoder(lyrics, lyrics_mask)
        feats = self.feature_encoder(features)
        return self.fusion(torch.cat([text, feats], dim=1))

    def forward(self, noisy_mel, timesteps, lyrics, features, lyrics_mask=None):
        cond = self.encode_condition(lyrics, features, lyrics_mask)
        x = noisy_mel.unsqueeze(1)
        pred = self.unet(x, timesteps, cond)
        return pred.squeeze(1), cond

    def project_mel(self, mel):
        return self.mel_projector(mel)

    def sample(self, diffusion, lyrics, features, lyrics_mask=None, steps=None):
        device = lyrics.device
        model = self
        model.eval()
        steps = steps or diffusion.num_steps
        x = torch.randn(lyrics.size(0), self.mel_bins, self.max_frames, device=device)
        step_indices = torch.linspace(diffusion.num_steps - 1, 0, steps, dtype=torch.long, device=device)
        for idx in step_indices:
            t = torch.full((lyrics.size(0),), idx, device=device, dtype=torch.long)
            noise_pred, _ = model(x, t, lyrics, features, lyrics_mask)
            x = diffusion.p_sample(x, t, noise_pred)
        return x


class DiffusionSchedule(nn.Module):
    def __init__(self, steps=1000, schedule='cosine'):
        super().__init__()
        self.num_steps = steps
        betas = self._make_beta_schedule(schedule, steps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = torch.cat([torch.tensor([1.0]), alphas_cumprod[:-1]])

        self.register_buffer('betas', betas)
        self.register_buffer('alphas_cumprod', alphas_cumprod)
        self.register_buffer('alphas_cumprod_prev', alphas_cumprod_prev)
        self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(alphas_cumprod))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', torch.sqrt(1.0 - alphas_cumprod))
        self.register_buffer('posterior_variance', betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod))

    def _make_beta_schedule(self, schedule, steps):
        if schedule == 'linear':
            betas = torch.linspace(1e-4, 0.02, steps)
        else:
            s = 0.008
            x = torch.linspace(0, steps, steps + 1)
            alphas_cumprod = torch.cos(((x / steps) + s) / (1 + s) * math.pi * 0.5) ** 2
            alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
            betas = 1 - alphas_cumprod[1:] / alphas_cumprod[:-1]
            betas = torch.clamp(betas, 1e-5, 0.999)
        return betas.float()

    def _extract(self, arr, t, shape):
        out = arr.gather(-1, t)
        return out.view(-1, *([1] * (len(shape) - 1))).to(t.device)

    def q_sample(self, x_start, t, noise):
        sqrt_alpha = self._extract(self.sqrt_alphas_cumprod, t, x_start.shape)
        sqrt_one_minus = self._extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape)
        return sqrt_alpha * x_start + sqrt_one_minus * noise

    def predict_start_from_noise(self, x_t, t, noise):
        sqrt_alpha = self._extract(self.sqrt_alphas_cumprod, t, x_t.shape)
        sqrt_one_minus = self._extract(self.sqrt_one_minus_alphas_cumprod, t, x_t.shape)
        return (x_t - sqrt_one_minus * noise) / sqrt_alpha

    def p_sample(self, x, t, noise_pred):
        betas_t = self._extract(self.betas, t, x.shape)
        sqrt_one_minus = self._extract(self.sqrt_one_minus_alphas_cumprod, t, x.shape)
        alphas_t = 1.0 - betas_t
        alphas_cumprod_prev = self._extract(self.alphas_cumprod_prev, t, x.shape)
        posterior_variance = self._extract(self.posterior_variance, t, x.shape)

        pred_x0 = (x - sqrt_one_minus * noise_pred) / torch.sqrt(self._extract(self.alphas_cumprod, t, x.shape))
        pred_x0 = pred_x0.clamp(-1.0, 1.0)
        mean = torch.sqrt(alphas_cumprod_prev) * pred_x0 + torch.sqrt(1 - alphas_cumprod_prev) * noise_pred

        noise = torch.randn_like(x) if (t > 0).any() else torch.zeros_like(x)
        return mean + torch.sqrt(posterior_variance) * noise


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)



