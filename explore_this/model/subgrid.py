from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor, nn

from explore_this.model.grid_space_embedding import advance_index, is_hit, space_size
from explore_this.viterbi import viterbi

@dataclass
class SubgridOutput:
    # Sparse (B, T) tensors of probabilities of beat/downbeats, masked by the grid mask
    b_activation: Tensor
    db_activation: Tensor

    beat_mask: Tensor
    downbeat_mask: Tensor

class BeatSubgrid(nn.Module):
    def __init__(
        self,
        max_beat_meter: int = 4,
        max_downbeat_meter: int = 7,
        mask_method: Literal["threshold", "viterbi"] = "threshold",
        mask_threshold=0.5,
        viterbi_transition_prob=0.1,
    ) -> None:
        super().__init__()

        beat_space_size = space_size(max_beat_meter)
        beat_indices = torch.arange(beat_space_size)
        advanced_beat_indices = advance_index(beat_indices)
        advances_to_beat = is_hit(advanced_beat_indices)

        downbeat_space_size = space_size(max_downbeat_meter)
        downbeat_indices = torch.arange(downbeat_space_size)

        combined_map = (downbeat_indices * beat_space_size)[
            :, None
        ] + advanced_beat_indices[None, :]

        combined_map[:, advances_to_beat] += (
            (advance_index(downbeat_indices) - downbeat_indices) * beat_space_size
        )[:, None]

        combined_map = combined_map.reshape(-1)
        is_beat = is_hit(beat_indices).repeat((downbeat_space_size, 1)).reshape(-1)

        is_downbeat = (
            is_hit(downbeat_indices)[:, None].repeat((1, beat_space_size)).reshape(-1)
        )
        is_downbeat = is_downbeat * is_beat

        self.input_size = beat_space_size * downbeat_space_size

        self.register_buffer("next_index", combined_map, persistent=False)  # int tensor

        self.register_buffer("is_beat", is_beat, persistent=False)  # bool tensor
        self.register_buffer("is_downbeat", is_downbeat, persistent=False)

        self.mask_method = mask_method
        self.mask_threshold = mask_threshold
        self.viterbi_transition_prob = viterbi_transition_prob
        self.register_buffer("transitions", None, persistent=False)
        self._transition_prob = None

    def _activations(self, x: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
        probs = x.softmax(dim=-1)
        beat = (probs * self.is_beat).sum(dim=-1) * mask
        downbeat = (probs * self.is_downbeat).sum(dim=-1) * mask
        return beat, downbeat

    def calculate_masks(
        self, x: Tensor, grid_mask: Tensor, activations=None
    ) -> tuple[Tensor, Tensor]:
        """Decode beat and downbeat masks."""
        if self.mask_method == "threshold":
            if activations is None:
                activations = self._activations(x, grid_mask)
            beat, downbeat = activations
            return beat > self.mask_threshold, downbeat > self.mask_threshold

        elif self.mask_method == "viterbi":
            prob = float(self.viterbi_transition_prob)
            if not 0.0 <= prob <= 1.0:
                raise ValueError("viterbi_transition_prob must be in [0, 1]")
            prob = max(prob, 1e-9)

            if self.transitions is None or self._transition_prob != prob:
                transitions = x.new_zeros((self.input_size, self.input_size))
                transitions[
                    torch.arange(self.input_size, device=x.device), self.next_index
                ] = 1
                self.transitions = (
                    transitions * (1 - prob) + prob / self.input_size
                ).log()
                self._transition_prob = prob

            b_res = torch.zeros_like(grid_mask)
            sb_res = torch.zeros_like(grid_mask)

            for b in range(x.shape[0]):
                categoricals = x[b, grid_mask[b]]
                if categoricals.shape[0] == 0:
                    continue
                path = viterbi(categoricals, self.transitions)
                b_mask = self.is_beat[path]
                db_mask = self.is_downbeat[path]

                b_res[b, grid_mask[b]] = b_mask
                sb_res[b, grid_mask[b]] = db_mask

            return b_res.bool(), sb_res.bool()

        else:
            raise ValueError(f"Unknown mask method {self.mask_method}")

    def forward(self, x: Tensor, mask: Tensor) -> SubgridOutput:
        """
        x is (B, T, C) of logits
        mask is (B, T)
        """

        b_res, db_res = self._activations(x, mask)
        b_mask, db_mask = self.calculate_masks(x, mask, (b_res, db_res))

        return SubgridOutput(
            b_activation=b_res,
            db_activation=db_res,
            beat_mask=b_mask,
            downbeat_mask=db_mask,
        )
