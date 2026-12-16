"""
Model definitions for the Explore This! beat tracker.
"""

from collections import OrderedDict
from dataclasses import dataclass

import torch
from einops import rearrange
from einops.layers.torch import Rearrange
from rotary_embedding_torch import RotaryEmbedding
from torch import Tensor, nn

from explore_this.model import roformer
from explore_this.model.grid import GridOutput, WindowedGrid
from explore_this.model.subgrid import BeatSubgrid, SubgridOutput


@dataclass
class ModelOutput:
    grid_features: Tensor | None
    grid_activations: Tensor | None
    grid_mask: Tensor
    subgrid_features: Tensor | None
    beat_activation: Tensor | None
    beat_mask: Tensor | None
    downbeat_activation: Tensor | None
    downbeat_mask: Tensor | None


class ExploreThis(nn.Module):
    """Beat and downbeat tracker using a learned grid and subgrid."""

    def __init__(
        self,
        spect_dim: int = 128,
        transformer_dim: int = 512,
        ff_mult: int = 4,
        n_layers: int = 6,
        head_dim: int = 32,
        stem_dim: int = 32,
        dropout: dict | None = None,
        partial_transformers: bool = True,
        # Grid
        grid_window_size: int = 50,
        # Minimum grid frequency in peaks per frame.
        grid_min_freq: float = 0.01,
        grid_bins_per_octave: int = 3,
        grid_half_crossfade_frames: int = 4,
        # Subgrid
        use_subgrid: bool = True,
        subgrid_transformer_layers=3,
        max_subgrid_meter: int = 4,
        max_subgrid_downbeat_meter: int = 15,
    ):
        super().__init__()
        if dropout is None:
            dropout = {"frontend": 0.1, "transformer": 0.2}
        self.use_subgrid = use_subgrid
        # shared rotary embedding for frontend blocks and transformer blocks
        rotary_embed = RotaryEmbedding(head_dim)

        # Frontend
        stem = self.make_stem(spect_dim, stem_dim)
        spect_dim //= 4  # frequencies were convolved with stride 4
        frontend_blocks = []
        dim = stem_dim
        for _ in range(3):
            frontend_blocks.append(
                self.make_frontend_block(
                    dim,
                    dim * 2,
                    partial_transformers,
                    head_dim,
                    rotary_embed,
                    dropout["frontend"],
                )
            )
            dim *= 2
            spect_dim //= 2  # frequencies were convolved with stride 2
        frontend_blocks = nn.Sequential(*frontend_blocks)
        concat = Rearrange("b c f t -> b t (c f)")
        linear = nn.Linear(dim * spect_dim, transformer_dim)
        self.frontend = nn.Sequential(
            OrderedDict(stem=stem, blocks=frontend_blocks, concat=concat, linear=linear)
        )

        assert transformer_dim % head_dim == 0, (
            "transformer_dim must be divisible by head_dim"
        )
        n_heads = transformer_dim // head_dim

        self.transformer_blocks = roformer.Transformer(
            dim=transformer_dim,
            depth=n_layers,
            heads=n_heads,
            attn_dropout=dropout["transformer"],
            ff_dropout=dropout["transformer"],
            rotary_embed=rotary_embed,
            ff_mult=ff_mult,
            dim_head=head_dim,
            norm_output=True,
        )

        self.grid_processor = WindowedGrid(
            window_size=grid_window_size,
            min_freq=grid_min_freq,
            bins_per_octave=grid_bins_per_octave,
            half_crossfade_frames=grid_half_crossfade_frames,
        )

        self.grid_block = GridBlock(
            grid_processor=self.grid_processor,
            input_channels=transformer_dim,
        )

        if use_subgrid:
            self.subgrid_block = SubgridBlock(
                max_beat_meter=max_subgrid_meter,
                max_downbeat_meter=max_subgrid_downbeat_meter,
                transformer_dim=transformer_dim,
                n_layers=subgrid_transformer_layers,
                dropout=dropout,
                ff_mult=ff_mult,
                head_dim=head_dim,
                n_heads=n_heads,
                rotary_embed=rotary_embed,
            )

            self.subgrid_processor = self.subgrid_block.subgrid_processor


    @staticmethod
    def make_stem(spect_dim: int, stem_dim: int) -> nn.Module:
        return nn.Sequential(
            OrderedDict(
                rearrange_tf=Rearrange("b t f -> b f t"),
                bn1d=nn.BatchNorm1d(spect_dim),
                add_channel=Rearrange("b f t -> b 1 f t"),
                conv2d=nn.Conv2d(
                    in_channels=1,
                    out_channels=stem_dim,
                    kernel_size=(4, 3),
                    stride=(4, 1),
                    padding=(0, 1),
                    bias=False,
                ),
                bn2d=nn.BatchNorm2d(stem_dim),
                activation=nn.GELU(),
            )
        )

    @staticmethod
    def make_frontend_block(
        in_dim: int,
        out_dim: int,
        partial_transformers: bool = True,
        head_dim: int | None = 32,
        rotary_embed: RotaryEmbedding | None = None,
        dropout: float = 0.1,
    ) -> nn.Module:
        if partial_transformers:
            if head_dim is None or rotary_embed is None:
                raise ValueError(
                    "Must specify head_dim and rotary_embed for using partial_transformers"
                )
            partial = PartialFTTransformer(
                dim=in_dim,
                dim_head=head_dim,
                n_head=in_dim // head_dim,
                rotary_embed=rotary_embed,
                dropout=dropout,
            )
        else:
            partial = nn.Identity()

        return nn.Sequential(
            OrderedDict(
                partial=partial,
                # conv block
                conv2d=nn.Conv2d(
                    in_channels=in_dim,
                    out_channels=out_dim,
                    kernel_size=(2, 3),
                    stride=(2, 1),
                    padding=(0, 1),
                    bias=False,
                ),
                norm=nn.BatchNorm2d(out_dim),
                activation=nn.GELU(),
            )
        )

    def pre_grid_forward(self, x: Tensor) -> Tensor:
        return self.transformer_blocks(self.frontend(x))

    def grid_forward(self, x: Tensor) -> GridOutput:
        return self.grid_block(x)

    def subgrid_forward(self, signal: Tensor, grid: GridOutput) -> SubgridOutput:
        return self.subgrid_block(signal, grid.mask, grid.waves)

    def forward(self, x) -> ModelOutput:
        x = self.pre_grid_forward(x)
        y = self.grid_forward(x)

        if not self.use_subgrid:
            return ModelOutput(
                grid_features=y.features,
                grid_activations=y.activation,
                grid_mask=y.mask,
                beat_mask=None,
                beat_activation=None,
                downbeat_mask=None,
                downbeat_activation=None,
                subgrid_features=None,
            )

        z = self.subgrid_forward(x, y)
        return ModelOutput(
            grid_features=y.features,
            grid_activations=y.activation,
            grid_mask=y.mask,
            beat_mask=z.beat_mask,
            beat_activation=z.b_activation,
            downbeat_activation=z.db_activation,
            downbeat_mask=z.downbeat_mask,
            subgrid_features=z.features,
        )


class PartialFTTransformer(nn.Module):
    """
    Takes a (batch, channels, freqs, time) input, applies self-attention and
    a feed-forward block once across frequencies and once across time.  Returns a tensor of the same shape as the input.
    """

    def __init__(
        self,
        dim: int,
        dim_head: int,
        n_head: int,
        rotary_embed: RotaryEmbedding,
        dropout: float,
    ):
        super().__init__()

        assert dim % dim_head == 0, "dim must be divisible by dim_head"
        assert dim // dim_head == n_head, "n_head must be equal to dim // dim_head"
        # frequency directed partial transformer
        self.attnF = roformer.Attention(
            dim,
            heads=n_head,
            dim_head=dim_head,
            dropout=dropout,
            rotary_embed=rotary_embed,
        )
        self.ffF = roformer.FeedForward(dim, dropout=dropout)
        # time directed partial transformer
        self.attnT = roformer.Attention(
            dim,
            heads=n_head,
            dim_head=dim_head,
            dropout=dropout,
            rotary_embed=rotary_embed,
        )
        self.ffT = roformer.FeedForward(dim, dropout=dropout)

    def forward(self, x):
        b = len(x)
        # frequency directed partial transformer
        x = rearrange(x, "b c f t -> (b t) f c")
        x = x + self.attnF(x)
        x = x + self.ffF(x)
        # time directed partial transformer
        x = rearrange(x, "(b t) f c ->(b f) t c", b=b)
        x = x + self.attnT(x)
        x = x + self.ffT(x)
        x = rearrange(x, "(b f) t c -> b c f t", b=b)
        return x


class GridBlock(nn.Module):
    def __init__(
        self,
        grid_processor: WindowedGrid,
        input_channels,
    ) -> None:
        super().__init__()
        self.window_size = grid_processor.window_size
        self.grid_processor = grid_processor
        self.layers = nn.Sequential(
            Rearrange("b (w t) ch -> b w (t ch)", t=self.window_size),
            nn.Linear(self.window_size * input_channels, 50),
            nn.GELU(),
            nn.Sequential(
                nn.Linear(50, 50),
                nn.GELU(),
            ),
            nn.Linear(50, self.grid_processor.n_bins * 3),
            Rearrange("b w (c three) -> b w c three", three=3),
            self.grid_processor,
        )

    def forward(self, x) -> GridOutput:
        return self.layers(x)


class SubgridBlock(nn.Module):
    def __init__(
        self,
        max_beat_meter,
        max_downbeat_meter,
        transformer_dim,
        n_layers,
        n_heads,
        dropout,
        rotary_embed,
        ff_mult,
        head_dim,
    ) -> None:
        super().__init__()
        self.subgrid_processor = BeatSubgrid(
            max_beat_meter,
            max_downbeat_meter,
        )

        self.grid_embedding = nn.Linear(3, transformer_dim, bias=False)
        self.transformer = roformer.Transformer(
            dim=transformer_dim,
            depth=n_layers,
            heads=n_heads,
            attn_dropout=dropout["transformer"],
            ff_dropout=dropout["transformer"],
            rotary_embed=rotary_embed,
            ff_mult=ff_mult,
            dim_head=head_dim,
            norm_output=True,
        )

        self.final_projection = nn.Linear(
            transformer_dim, self.subgrid_processor.input_size
        )

    def forward(
        self,
        signal: torch.Tensor,  # B,T,C
        mask: torch.Tensor,  # B,T
        mask_waves: torch.Tensor,  # B,T,2
    ) -> SubgridOutput:
        full_grid_signal = torch.concat((mask[..., None].float(), mask_waves), dim=-1)
        extra = self.grid_embedding(full_grid_signal)
        x = signal + extra
        x = self.transformer(x)

        x = self.final_projection(x)

        return self.subgrid_processor(x, mask)
