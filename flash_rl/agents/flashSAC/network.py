import math

import torch
import torch.nn as nn

from flash_rl.agents.flashSAC.layer import (
    EnsembleCategoricalValue,
    EnsembleFlashSACBlock,
    EnsembleFlashSACEmbedder,
    EnsembleUnitRMSNorm,
    FlashSACBlock,
    FlashSACEmbedder,
    NormalTanhPolicy,
    UnitRMSNorm,
)


class FlashSACActor(nn.Module):
    def __init__(
        self,
        num_blocks: int,
        input_dim: int,
        hidden_dim: int,
        action_dim: int,
    ):
        super().__init__()
        self.embedder = FlashSACEmbedder(input_dim=input_dim, hidden_dim=hidden_dim)
        self.encoder = nn.ModuleList([FlashSACBlock(hidden_dim) for _ in range(num_blocks)])
        self.post_norm = UnitRMSNorm(hidden_dim)
        self.predictor = NormalTanhPolicy(hidden_dim=hidden_dim, action_dim=action_dim)

    def get_mean_and_std(
        self,
        observations: torch.Tensor,
        training: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = observations
        x = self.embedder(x, training)
        for block in self.encoder:
            x = block(x, training)
        x = self.post_norm(x)
        mean, std = self.predictor.get_mean_and_std(x, training)
        return mean, std

    def forward(
        self,
        observations: torch.Tensor,
        training: bool,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        x = observations
        x = self.embedder(x, training)
        for block in self.encoder:
            x = block(x, training)
        x = self.post_norm(x)
        actions, info = self.predictor(x, training)
        return actions, info


class FlashSACDoubleCritic(nn.Module):
    """
    Double-Q for Clipped Double Q-learning.
    https://arxiv.org/pdf/1802.09477v3

    Fuses N parallel critic networks into single batched operations.
    All internal computation uses (N, batch, dim) tensor layout.
    """

    def __init__(
        self,
        num_blocks: int,
        input_dim: int,
        hidden_dim: int,
        num_bins: int,
        min_v: float,
        max_v: float,
        num_qs: int = 2,
        head_supports: tuple[tuple[int, float, float], ...] | None = None,
    ):
        super().__init__()
        self.num_qs = num_qs

        self.embedder = EnsembleFlashSACEmbedder(num_qs, input_dim, hidden_dim)
        self.encoder = nn.ModuleList([EnsembleFlashSACBlock(num_qs, hidden_dim) for _ in range(num_blocks)])
        self.post_norm = EnsembleUnitRMSNorm(num_qs, hidden_dim)
        self.head_supports = head_supports
        if head_supports is None:
            # Keep historical parameter names, initialization and rectangular output.
            self.predictor = EnsembleCategoricalValue(num_qs, hidden_dim, num_bins, min_v, max_v)
        else:
            if num_qs != 2 * len(head_supports):
                raise ValueError("each categorical head requires two critics")
            self.head_predictors = nn.ModuleList([
                EnsembleCategoricalValue(2, hidden_dim, n, lo, hi)
                for n, lo, hi in head_supports
            ])

    def forward(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
        training: bool,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        x = torch.cat((observations, actions), dim=-1)  # [B, in_dim]
        x = x.unsqueeze(0).expand(self.num_qs, -1, -1)  # [num_qs, B, in_dim]
        x = self.embedder(x, training)
        for block in self.encoder:
            x = block(x, training)
        x = self.post_norm(x)
        if self.head_supports is None:
            return self.predictor(x, training)
        outputs = [predictor(x[2*g:2*g+2], training)
                   for g, predictor in enumerate(self.head_predictors)]
        return torch.cat([q for q, _ in outputs], dim=0), {
            "head_log_prob": tuple(info["log_prob"] for _, info in outputs)
        }

    def categorical_metadata(self):
        predictors = ([self.predictor] * (self.num_qs // 2) if self.head_supports is None
                      else self.head_predictors)
        return dict(layout="common" if self.head_supports is None else "separate",
                    initialization="orthogonal unit-normalized predictor weights; zero logit biases",
                    heads=[dict(num_bins=p.bin_values.numel(),
                                min_v=float(p.bin_values.flatten()[0]),
                                max_v=float(p.bin_values.flatten()[-1]),
                                atoms=p.bin_values.flatten().tolist()) for p in predictors])

    def validate_grid_state(self, state):
        # Grid buffers have scientific meaning even when their shapes match.
        for key, expected in self.state_dict().items():
            if key.endswith("bin_values"):
                actual = state.get(key)
                if actual is None or actual.shape != expected.shape or not torch.equal(actual.to(expected), expected):
                    raise ValueError(f"categorical grid mismatch: {key}; reconstruct the saved architecture/grid")

    def load_state_dict(self, state_dict, strict=True, assign=False):
        self.validate_grid_state(state_dict)
        return super().load_state_dict(state_dict, strict=strict, assign=assign)


class FlashSACTemperature(nn.Module):
    def __init__(self, initial_value: float = 0.01):
        super().__init__()
        self.log_temp = nn.Parameter(torch.tensor([math.log(initial_value)], dtype=torch.float32))

    def forward(self) -> torch.Tensor:
        return torch.exp(self.log_temp)
