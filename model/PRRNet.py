"""PRR-Net for single-frame infrared small-target segmentation."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class ConvNormAct(nn.Module):
    """3 x 3 convolution followed by group normalization and SiLU."""

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False),
            nn.GroupNorm(8, out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class FieldBlock(nn.Module):
    """Depthwise spatial filtering with a channel-scaled residual update."""

    def __init__(self, channels, kernel_size=5):
        super().__init__()
        self.depthwise = nn.Conv2d(
            channels, channels, kernel_size, padding=kernel_size // 2,
            groups=channels, bias=False,
        )
        self.norm = nn.GroupNorm(8, channels)
        self.expand = nn.Conv2d(channels, 2 * channels, 1)
        self.project = nn.Conv2d(2 * channels, channels, 1)
        self.scale = nn.Parameter(torch.full((1, channels, 1, 1), 0.01))

    def forward(self, x):
        residual = self.norm(self.depthwise(x))
        residual = self.project(F.silu(self.expand(residual)))
        return x + self.scale * residual


class DownStage(nn.Module):
    def __init__(self, in_channels, out_channels, blocks):
        super().__init__()
        self.net = nn.Sequential(
            ConvNormAct(in_channels, out_channels, stride=2),
            *(FieldBlock(out_channels) for _ in range(blocks)),
        )

    def forward(self, x):
        return self.net(x)


class UpStage(nn.Module):
    """Full-resolution decoder stage with the shallow encoder skip."""

    def __init__(self):
        super().__init__()
        self.fuse = nn.Sequential(ConvNormAct(48 + 24, 24), FieldBlock(24))

    def forward(self, deep, shallow):
        up = F.interpolate(deep, size=shallow.shape[-2:], mode="nearest")
        return self.fuse(torch.cat([up, shallow], dim=1))


class SymmetricRing(nn.Module):
    """A learned per-channel neighborhood average with a square central hole."""

    def __init__(self, channels, size, hole):
        super().__init__()
        self.channels, self.size = channels, size
        radius = size // 2
        indices = []
        # Each parameter weights two opposite offsets. Store the pair together.
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                if max(abs(dx), abs(dy)) <= hole // 2:
                    continue
                if dy > 0 or (dy == 0 and dx > 0):
                    indices.append((radius + dy) * size + radius + dx)
                    indices.append((radius - dy) * size + radius - dx)
        self.register_buffer("indices", torch.tensor(indices, dtype=torch.long))
        self.logits = nn.Parameter(torch.zeros(channels, len(indices) // 2))

    def kernel(self):
        pair_weights = 0.999 * self.logits.softmax(-1) + 0.001 / self.logits.size(-1)
        weights = pair_weights.repeat_interleave(2, dim=-1) * 0.5
        flat = weights.new_zeros(self.channels, self.size * self.size)
        flat = flat.scatter(1, self.indices.expand(self.channels, -1), weights)
        return flat.reshape(self.channels, 1, self.size, self.size)

    def apply_kernel(self, x, state):
        weight, valid_mass = state
        total = F.conv2d(x, weight, padding=self.size // 2, groups=self.channels)
        return total / valid_mass

    def forward(self, x):
        weight = self.kernel()
        # At image borders only the in-bounds neighbors contribute.
        valid = x.new_ones(1, 1, *x.shape[-2:])
        valid_mass = F.conv2d(valid, weight, padding=self.size // 2).clamp_min(1e-6)
        state = (weight, valid_mass)
        return self.apply_kernel(x, state), state


class BackgroundDecomposition(nn.Module):
    """BRD sends the background, residual and ring state to the decoder."""

    def __init__(self, channels, size, hole):
        super().__init__()
        self.ring = SymmetricRing(channels, size, hole)
        self.mix = nn.Sequential(
            nn.Conv2d(2 * channels, 2 * channels, 1, bias=False),
            nn.GroupNorm(8, 2 * channels),
            nn.SiLU(),
            nn.Conv2d(2 * channels, channels, 1),
        )
        self.scale = nn.Parameter(torch.full((1, channels, 1, 1), 0.01))

    def forward(self, x):
        background, ring_state = self.ring(x)
        residual = x - background
        encoded = x + self.scale * self.mix(torch.cat([background, residual], dim=1))
        return encoded, (background, residual, ring_state)


def reconstruction_branch(channels):
    return nn.Sequential(
        nn.Conv2d(2 * channels, channels, 1, bias=False),
        nn.GroupNorm(8, channels),
        nn.SiLU(),
        nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False),
        nn.Conv2d(channels, channels, 1, bias=False),
    )


class PairedReconstruction(nn.Module):
    """PR adds the candidate's center-minus-ring response to the context."""

    def __init__(self, in_channels, channels):
        super().__init__()
        self.project = nn.Conv2d(in_channels, channels, 1, bias=False)
        self.context = reconstruction_branch(channels)
        self.detail = reconstruction_branch(channels)
        # lambda = 0.5 * sigmoid(scale_logit), initialized to 0.10.
        self.scale_logit = nn.Parameter(torch.full((1, channels, 1, 1), math.log(0.2 / 0.8)))

    def forward(self, deep, skip, ring):
        background, residual, ring_state = skip
        up = F.interpolate(self.project(deep), size=background.shape[-2:], mode="nearest")
        context = self.context(torch.cat([up, background], dim=1))
        candidate = self.detail(torch.cat([up, residual], dim=1))
        scale = 0.5 * self.scale_logit.sigmoid()
        return context + scale * (candidate - ring.apply_kernel(candidate, ring_state))


class PRRNet(nn.Module):
    """Predict foreground logits for grayscale images of shape (B, 1, H, W)."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(ConvNormAct(1, 24), FieldBlock(24), FieldBlock(24))
        self.down1 = DownStage(24, 48, blocks=2)
        self.decompose1 = BackgroundDecomposition(48, size=9, hole=3)
        self.down2 = DownStage(48, 72, blocks=2)
        self.decompose2 = BackgroundDecomposition(72, size=13, hole=5)
        self.down3 = DownStage(72, 96, blocks=3)
        self.context = nn.Sequential(FieldBlock(96, 7), FieldBlock(96, 7))
        self.decode2 = PairedReconstruction(96, 72)
        self.decode1 = PairedReconstruction(72, 48)
        self.decode0 = UpStage()
        self.head = nn.Conv2d(24, 1, 1)

    @torch.no_grad()
    def use_irstd_paper_lambda(self):
        """After loading the IRSTD-1K checkpoint, set both scales to lambda = 0.10."""
        for decoder in (self.decode1, self.decode2):
            decoder.scale_logit.fill_(math.log(0.2 / 0.8))

    def forward(self, image):
        height, width = image.shape[-2:]
        image = image.float()
        mean = image.mean(dim=(-2, -1), keepdim=True)
        variance = image.var(dim=(-2, -1), correction=0, keepdim=True)
        image = (image - mean) / (variance + 1e-5).sqrt()
        image = F.pad(image, (0, (-width) % 8, 0, (-height) % 8), mode="replicate")

        shallow = self.stem(image)
        half, half_skip = self.decompose1(self.down1(shallow))
        quarter, quarter_skip = self.decompose2(self.down2(half))
        deep = self.context(self.down3(quarter))

        quarter = self.decode2(deep, quarter_skip, self.decompose2.ring)
        half = self.decode1(quarter, half_skip, self.decompose1.ring)
        return self.head(self.decode0(half, shallow))[..., :height, :width]
