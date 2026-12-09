"""Two-stage mean-fusion and embedding-router network."""

from __future__ import annotations

from typing import Dict, Mapping, Tuple

import torch
import torch.nn as nn

from architecture.gme_heads import build_downstream_head
from architecture.projection_head import MultiEncoderProjectionHead
from modules.routing import EmbeddingStudentRouter, RoutingOutput


class GMEModel(nn.Module):
    """ProjectionHead + embedding router + configurable downstream head."""

    def __init__(
        self,
        input_dims: Mapping[str, int],
        target_dim: int = 512,
        projection_dropout: float = 0.0,
        d_inner: int = 256,
        d_attn: int = 128,
        n_classes: int = 2,
        droprate: float = 0.25,
        downstream_head: str = "ABMIL",
        mlp_hidden_dim: int = 256,
        gnn_hidden_dim: int = 256,
        gnn_layers: int = 2,
        student_router_hidden_dim: int = 64,
        student_router_temperature: float = 1.0,
    ):
        super().__init__()
        self.selected_stage = "stage2"
        self.encoder_names = sorted(input_dims.keys())
        ordered_dims = {name: int(input_dims[name]) for name in self.encoder_names}
        self.projection_heads = MultiEncoderProjectionHead(
            input_dims=ordered_dims,
            target_dim=target_dim,
            dropout=projection_dropout,
        )
        self.student_router = (
            EmbeddingStudentRouter(
                encoder_names=self.encoder_names,
                feature_dim=target_dim,
                hidden_dim=student_router_hidden_dim,
                temperature=student_router_temperature,
            )
        )
        self.downstream_head = str(downstream_head).strip().upper()
        self.classifier = build_downstream_head(
            name=self.downstream_head,
            d_feat=target_dim,
            d_inner=d_inner,
            d_attn=d_attn,
            n_classes=n_classes,
            droprate=droprate,
            mlp_hidden_dim=mlp_hidden_dim,
            gnn_hidden_dim=gnn_hidden_dim,
            gnn_layers=gnn_layers,
        )
        self.target_dim = int(target_dim)

    def project(self, raw_features: Mapping[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        return self.projection_heads(raw_features)

    def mean_fuse(self, projected: Mapping[str, torch.Tensor]) -> torch.Tensor:
        stacked = torch.stack([projected[name] for name in self.encoder_names], dim=0)
        return stacked.mean(dim=0)

    def route_with_student(self, projected: Mapping[str, torch.Tensor]):
        if self.student_router is None:
            raise RuntimeError("Student routing was requested but no student_router is configured.")
        if self.selected_stage == "stage1":
            # Execute the selected teacher's exact mean-fusion inference path,
            # bypassing the student MLP (also during efficiency profiling).
            fused = self.mean_fuse(projected)
            scores = fused.new_zeros(len(self.encoder_names))
            weights = torch.full_like(scores, 1.0 / len(self.encoder_names))
            return RoutingOutput(
                fused=fused, weights=weights, adaptive_fused=fused,
                combined_scores=scores,
                score_range=scores.new_zeros(1), tau=scores.new_ones(1),
                encoder_names=self.encoder_names,
            )
        return self.student_router(projected)

    def forward_mean_fusion(
        self, projected: Mapping[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor | None]:
        logits, attn = self.classifier(self.mean_fuse(projected))
        return logits, attn

    def forward_stage2(self, raw_features):
        projected = self.project(raw_features)
        routed = self.route_with_student(projected)
        logits, attention = self.classifier(routed.fused)
        return logits, attention, routed

    def forward(self, raw_features):
        return self.forward_stage2(raw_features)
