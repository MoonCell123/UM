"""Embedding-based routing and weighted fusion."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Mapping, Sequence

import torch
import torch.nn as nn
import math


TensorDict = Mapping[str, torch.Tensor]


@dataclass
class RoutingOutput:
    """Predicted encoder weights and fused features."""

    fused: torch.Tensor
    weights: torch.Tensor
    adaptive_fused: torch.Tensor
    combined_scores: torch.Tensor
    score_range: torch.Tensor
    tau: torch.Tensor
    encoder_names: Sequence[str]


def stack_feature_dict(
    features_by_encoder: TensorDict,
    encoder_names: Iterable[str] | None = None,
) -> tuple[torch.Tensor, list[str]]:
    """Stack encoder features into shape [..., M, D].

    Each encoder tensor must have the same shape [..., D]. The new encoder
    dimension is inserted before the feature dimension.
    """
    names = list(encoder_names) if encoder_names is not None else list(features_by_encoder.keys())
    if not names:
        raise ValueError("No encoder names provided.")

    missing = [name for name in names if name not in features_by_encoder]
    if missing:
        raise KeyError(f"Missing encoder features: {missing}")

    tensors = [features_by_encoder[name] for name in names]
    first_shape = tensors[0].shape
    for name, tensor in zip(names, tensors):
        if tensor.shape != first_shape:
            raise ValueError(
                "All encoder feature tensors must have the same shape after projection. "
                f"Expected {tuple(first_shape)}, got {tuple(tensor.shape)} for {name}."
            )
    return torch.stack(tensors, dim=-2), names


def _expand_weights_for_stacked_features(weights: torch.Tensor, stacked_features: torch.Tensor) -> torch.Tensor:
    """Broadcast weights to match stacked feature shape [..., M, D]."""
    if weights.shape[-1] != stacked_features.shape[-2]:
        raise ValueError(
            f"Weight encoder dim={weights.shape[-1]} does not match feature encoder dim={stacked_features.shape[-2]}"
        )

    feature_prefix = stacked_features.shape[:-2]
    weight_prefix = weights.shape[:-1]

    if weight_prefix == feature_prefix:
        expanded = weights
    elif len(weight_prefix) <= len(feature_prefix) and weight_prefix == feature_prefix[:len(weight_prefix)]:
        view_shape = list(weight_prefix) + [1] * (len(feature_prefix) - len(weight_prefix)) + [weights.shape[-1]]
        expanded = weights.reshape(view_shape)
    else:
        raise ValueError(
            f"Cannot broadcast weight shape {tuple(weights.shape)} to feature shape {tuple(stacked_features.shape)}"
        )

    return expanded.unsqueeze(-1)


def dual_consistency_fusion(
    features_by_encoder: TensorDict,
    weights: torch.Tensor,
    encoder_names: Iterable[str] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    """Fuse projected encoder embeddings with predicted weights."""
    stacked_features, names = stack_feature_dict(features_by_encoder, encoder_names)
    expanded_weights = _expand_weights_for_stacked_features(weights, stacked_features)

    adaptive_fused = torch.sum(expanded_weights * stacked_features, dim=-2)
    return adaptive_fused, adaptive_fused, names


class EmbeddingStudentRouter(nn.Module):
    """Predict encoder fusion weights directly from projected slide embeddings.

    Each encoder is scored from its own slide descriptor only.
    """

    def __init__(
        self,
        encoder_names: Sequence[str],
        feature_dim: int,
        hidden_dim: int = 64,
        temperature: float = 1.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        if not encoder_names:
            raise ValueError("EmbeddingStudentRouter requires at least one encoder.")
        if feature_dim <= 0 or hidden_dim <= 0:
            raise ValueError("feature_dim and hidden_dim must be positive.")
        if temperature <= 0:
            raise ValueError("temperature must be positive.")
        self.encoder_names = list(encoder_names)
        self.temperature = float(temperature)
        router_input_dim = int(feature_dim)
        self.score_net = nn.Sequential(
            nn.LayerNorm(router_input_dim),
            nn.Linear(router_input_dim, int(hidden_dim)),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(int(hidden_dim), 1),
        )
        self.encoder_bias = nn.Parameter(torch.zeros(len(self.encoder_names)))
        # Equal fusion at Stage-2 initialization; keep earlier MLP layers random
        # so the final layer can learn non-uniform scores on the first update.
        nn.init.zeros_(self.score_net[-1].weight)
        nn.init.zeros_(self.score_net[-1].bias)

    def _slide_means(self, features_by_encoder: TensorDict) -> torch.Tensor:
        means = []
        for name in self.encoder_names:
            if name not in features_by_encoder:
                raise KeyError(f"Missing encoder features: {name}")
            features = features_by_encoder[name]
            means.append(features.reshape(-1, features.shape[-1]).mean(dim=0))
        return torch.stack(means, dim=0)

    def forward(self, features_by_encoder: TensorDict) -> RoutingOutput:
        means = self._slide_means(features_by_encoder)
        router_input = means
        scores = self.score_net(router_input).squeeze(-1)
        scores = scores + self.encoder_bias
        weights = torch.softmax(scores / self.temperature, dim=-1)
        fused, adaptive_fused, names = dual_consistency_fusion(
            features_by_encoder=features_by_encoder,
            weights=weights,
            encoder_names=self.encoder_names,
        )
        score_range = (scores.max() - scores.min()).unsqueeze(0)
        return RoutingOutput(
            fused=fused,
            weights=weights,
            adaptive_fused=adaptive_fused,
            combined_scores=scores,
            score_range=score_range,
            tau=scores.new_tensor([self.temperature]),
            encoder_names=names,
        )
