"""
HiFi-GAN Neural Vocoder - From scratch implementation
Converts mel spectrograms to near-human quality audio waveforms.

Architecture: Multi-scale generator with multi-period and multi-scale discriminators.
Based on: "HiFi-GAN: Generative Adversarial Networks for Efficient and High Fidelity Speech Synthesis"
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional


LRELU_SLOPE = 0.1


def init_weights(m, mean=0.0, std=0.01):
    if isinstance(m, (nn.Conv1d, nn.ConvTranspose1d)):
        m.weight.data.normal_(mean, std)


class ResBlock(nn.Module):
    """Residual block with dilated convolutions for the HiFi-GAN generator."""

    def __init__(self, channels: int, kernel_size: int = 3,
                 dilations: Tuple[int, ...] = (1, 3, 5)):
        super().__init__()
        self.convs1 = nn.ModuleList()
        self.convs2 = nn.ModuleList()

        for d in dilations:
            self.convs1.append(nn.Sequential(
                nn.LeakyReLU(LRELU_SLOPE),
                nn.Conv1d(channels, channels, kernel_size,
                          dilation=d, padding=self._get_padding(kernel_size, d)),
            ))
            self.convs2.append(nn.Sequential(
                nn.LeakyReLU(LRELU_SLOPE),
                nn.Conv1d(channels, channels, kernel_size,
                          dilation=1, padding=self._get_padding(kernel_size, 1)),
            ))

        self.convs1.apply(init_weights)
        self.convs2.apply(init_weights)

    def _get_padding(self, kernel_size, dilation):
        return (kernel_size * dilation - dilation) // 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for c1, c2 in zip(self.convs1, self.convs2):
            xt = c1(x)
            xt = c2(xt)
            x = xt + x
        return x


class HiFiGANGenerator(nn.Module):
    """
    HiFi-GAN Generator (V1 configuration).
    Upsamples mel spectrogram to raw waveform using transposed convolutions
    with multi-receptive field fusion.
    """

    def __init__(self, n_mels: int = 80, upsample_initial_channel: int = 512,
                 upsample_rates: List[int] = [8, 8, 2, 2],
                 upsample_kernel_sizes: List[int] = [16, 16, 4, 4],
                 resblock_kernel_sizes: List[int] = [3, 7, 11],
                 resblock_dilation_sizes: List[List[int]] = [[1, 3, 5], [1, 3, 5], [1, 3, 5]]):
        super().__init__()

        self.num_kernels = len(resblock_kernel_sizes)
        self.num_upsamples = len(upsample_rates)

        # Initial convolution
        self.conv_pre = nn.Conv1d(n_mels, upsample_initial_channel, 7, padding=3)

        # Upsampling layers
        self.ups = nn.ModuleList()
        ch = upsample_initial_channel
        for i, (u, k) in enumerate(zip(upsample_rates, upsample_kernel_sizes)):
            self.ups.append(
                nn.ConvTranspose1d(ch, ch // 2, k, stride=u,
                                   padding=(k - u) // 2)
            )
            ch = ch // 2

        # Multi-receptive field fusion (MRF) residual blocks
        self.resblocks = nn.ModuleList()
        for i in range(len(self.ups)):
            ch_out = upsample_initial_channel // (2 ** (i + 1))
            for k, d in zip(resblock_kernel_sizes, resblock_dilation_sizes):
                self.resblocks.append(ResBlock(ch_out, k, tuple(d)))

        # Final output convolution
        self.conv_post = nn.Conv1d(ch_out, 1, 7, padding=3)

        self.apply(init_weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, n_mels, T_mel) mel spectrogram
        Returns:
            (B, 1, T_audio) waveform
        """
        x = self.conv_pre(x)

        for i in range(self.num_upsamples):
            x = F.leaky_relu(x, LRELU_SLOPE)
            x = self.ups[i](x)

            # Multi-receptive field fusion
            xs = 0
            for j in range(self.num_kernels):
                xs += self.resblocks[i * self.num_kernels + j](x)
            x = xs / self.num_kernels

        x = F.leaky_relu(x)
        x = self.conv_post(x)
        x = torch.tanh(x)

        return x


class PeriodDiscriminator(nn.Module):
    """Sub-discriminator operating on a specific period of the waveform."""

    def __init__(self, period: int):
        super().__init__()
        self.period = period

        self.convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(1, 32, (5, 1), (3, 1), padding=(2, 0)),
                nn.LeakyReLU(LRELU_SLOPE),
            ),
            nn.Sequential(
                nn.Conv2d(32, 128, (5, 1), (3, 1), padding=(2, 0)),
                nn.LeakyReLU(LRELU_SLOPE),
            ),
            nn.Sequential(
                nn.Conv2d(128, 512, (5, 1), (3, 1), padding=(2, 0)),
                nn.LeakyReLU(LRELU_SLOPE),
            ),
            nn.Sequential(
                nn.Conv2d(512, 1024, (5, 1), 1, padding=(2, 0)),
                nn.LeakyReLU(LRELU_SLOPE),
            ),
        ])
        self.conv_post = nn.Conv2d(1024, 1, (3, 1), 1, padding=(1, 0))
        self.apply(init_weights)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        fmap = []
        b, c, t = x.shape
        # Reshape to period
        pad_len = self.period - (t % self.period) if t % self.period != 0 else 0
        x = F.pad(x, (0, pad_len), "reflect")
        t = x.shape[2]
        x = x.view(b, c, t // self.period, self.period)

        for conv in self.convs:
            x = conv(x)
            fmap.append(x)

        x = self.conv_post(x)
        fmap.append(x)
        x = torch.flatten(x, 1, -1)

        return x, fmap


class MultiPeriodDiscriminator(nn.Module):
    """Multi-period discriminator with periods [2, 3, 5, 7, 11]."""

    def __init__(self):
        super().__init__()
        self.discriminators = nn.ModuleList([
            PeriodDiscriminator(p) for p in [2, 3, 5, 7, 11]
        ])

    def forward(self, y: torch.Tensor, y_hat: torch.Tensor):
        y_d_rs, y_d_gs = [], []
        fmap_rs, fmap_gs = [], []

        for d in self.discriminators:
            y_d_r, fmap_r = d(y)
            y_d_g, fmap_g = d(y_hat)
            y_d_rs.append(y_d_r)
            y_d_gs.append(y_d_g)
            fmap_rs.append(fmap_r)
            fmap_gs.append(fmap_g)

        return y_d_rs, y_d_gs, fmap_rs, fmap_gs


class ScaleDiscriminator(nn.Module):
    """Sub-discriminator operating at a specific scale."""

    def __init__(self, use_spectral_norm: bool = False):
        super().__init__()
        norm_f = nn.utils.spectral_norm if use_spectral_norm else nn.utils.weight_norm

        self.convs = nn.ModuleList([
            nn.Sequential(norm_f(nn.Conv1d(1, 128, 15, padding=7)), nn.LeakyReLU(LRELU_SLOPE)),
            nn.Sequential(norm_f(nn.Conv1d(128, 128, 41, 2, groups=4, padding=20)), nn.LeakyReLU(LRELU_SLOPE)),
            nn.Sequential(norm_f(nn.Conv1d(128, 256, 41, 2, groups=16, padding=20)), nn.LeakyReLU(LRELU_SLOPE)),
            nn.Sequential(norm_f(nn.Conv1d(256, 512, 41, 4, groups=16, padding=20)), nn.LeakyReLU(LRELU_SLOPE)),
            nn.Sequential(norm_f(nn.Conv1d(512, 1024, 41, 4, groups=16, padding=20)), nn.LeakyReLU(LRELU_SLOPE)),
            nn.Sequential(norm_f(nn.Conv1d(1024, 1024, 5, padding=2)), nn.LeakyReLU(LRELU_SLOPE)),
        ])
        self.conv_post = norm_f(nn.Conv1d(1024, 1, 3, padding=1))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        fmap = []
        for conv in self.convs:
            x = conv(x)
            fmap.append(x)
        x = self.conv_post(x)
        fmap.append(x)
        x = torch.flatten(x, 1, -1)
        return x, fmap


class MultiScaleDiscriminator(nn.Module):
    """Multi-scale discriminator with 3 scales (1x, 0.5x, 0.25x)."""

    def __init__(self):
        super().__init__()
        self.discriminators = nn.ModuleList([
            ScaleDiscriminator(use_spectral_norm=True),
            ScaleDiscriminator(),
            ScaleDiscriminator(),
        ])
        self.meanpools = nn.ModuleList([
            nn.AvgPool1d(4, 2, padding=2),
            nn.AvgPool1d(4, 2, padding=2),
        ])

    def forward(self, y: torch.Tensor, y_hat: torch.Tensor):
        y_d_rs, y_d_gs = [], []
        fmap_rs, fmap_gs = [], []

        for i, d in enumerate(self.discriminators):
            if i > 0:
                y = self.meanpools[i - 1](y)
                y_hat = self.meanpools[i - 1](y_hat)
            y_d_r, fmap_r = d(y)
            y_d_g, fmap_g = d(y_hat)
            y_d_rs.append(y_d_r)
            y_d_gs.append(y_d_g)
            fmap_rs.append(fmap_r)
            fmap_gs.append(fmap_g)

        return y_d_rs, y_d_gs, fmap_rs, fmap_gs


# ==================== Loss Functions ====================

def generator_loss(disc_outputs: List[torch.Tensor]) -> torch.Tensor:
    """Generator adversarial loss."""
    loss = 0
    for dg in disc_outputs:
        loss += torch.mean((1 - dg) ** 2)
    return loss


def discriminator_loss(disc_real_outputs: List[torch.Tensor],
                       disc_gen_outputs: List[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
    """Discriminator loss."""
    r_loss = 0
    g_loss = 0
    for dr, dg in zip(disc_real_outputs, disc_gen_outputs):
        r_loss += torch.mean((1 - dr) ** 2)
        g_loss += torch.mean(dg ** 2)
    return r_loss, g_loss


def feature_matching_loss(fmap_r: List[List[torch.Tensor]],
                          fmap_g: List[List[torch.Tensor]]) -> torch.Tensor:
    """Feature matching loss between real and generated feature maps."""
    loss = 0
    for dr, dg in zip(fmap_r, fmap_g):
        for rl, gl in zip(dr, dg):
            loss += torch.mean(torch.abs(rl.detach() - gl))
    return loss * 2


def mel_spectrogram_loss(y_mel: torch.Tensor, y_hat_mel: torch.Tensor) -> torch.Tensor:
    """L1 loss between real and generated mel spectrograms."""
    return F.l1_loss(y_mel, y_hat_mel) * 45
