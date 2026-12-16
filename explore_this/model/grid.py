from dataclasses import dataclass

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn


@dataclass
class GridOutput:
    mask: torch.Tensor
    waves: torch.Tensor


class WindowedGrid(nn.Module):
    """Decode tempo and phase into a tatum mask and periodic waves."""

    def __init__(
        self,
        window_size: int,
        min_freq: float,
        bins_per_octave: int = 3,
        octaves: int = 4,
        wave_smoothing_sigma=3,
        wave_smoothing_kernel_size=15,
    ):
        super().__init__()
        self.window_size = window_size
        self.bin_size = 2 ** (1 / bins_per_octave)
        self.n_bins = bins_per_octave * octaves
        bin_minimums = min_freq * 2 ** (
            torch.arange(self.n_bins) / bins_per_octave
        )
        self.register_buffer("bin_minimums", bin_minimums, persistent=False)
        self.max_pool = nn.MaxPool1d(9, 1, 4)
        self.register_buffer(
            "wave_smoothing_kernel",
            _make_gaussian_kernel(2, wave_smoothing_kernel_size, wave_smoothing_sigma),
            persistent=False,
        )
        self.wave_smoothing_padding = wave_smoothing_kernel_size // 2

    def forward(self, x: torch.Tensor) -> GridOutput:
        # (batch, windows, bins, 3)
        best_bin = x[..., 0].argmax(dim=-1)
        features = x.gather(
            -2, best_bin[..., None, None].expand(-1, -1, 1, 3)
        ).squeeze(-2)

        frequency = self.bin_minimums[best_bin] * (
            1 + features[..., 1].sigmoid() * (self.bin_size - 1)
        )
        frames = torch.arange(self.window_size, device=x.device)
        phase = (frames * frequency[..., None] + features[..., 2, None]) * (2 * torch.pi)
        phase = rearrange(phase, "b w t -> b (w t)")

        waves = torch.stack((phase.cos(), phase.sin()), dim=1)
        waves = F.conv1d(
            waves, self.wave_smoothing_kernel,
            padding=self.wave_smoothing_padding, groups=2,
        ).transpose(1, 2)

        cosine = waves[..., 0]
        mask = cosine == self.max_pool(cosine)
        mask[:, 0] = False
        mask[:, -1] = False
        return GridOutput(mask=mask, waves=waves)


def _make_gaussian_kernel(channels, kernel_size, sigma):
    x = torch.arange(kernel_size) - kernel_size // 2
    kernel = torch.exp(-(x**2) / (2 * sigma**2))
    kernel = kernel / kernel.sum()
    return kernel.view(1, 1, -1).repeat(channels, 1, 1)
