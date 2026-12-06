#!/usr/bin/env python3
"""
Multi-label MS-TCN++ baseline.

Design goal:
- Keep the official MS-TCN++ architecture as much as possible.
- Keep the DDL Prediction_Generation stage unchanged in spirit.
- Keep Refinement stages as prediction-sequence refiners: previous stage prediction -> next stage.
- Replace only the parts that are inherently single-label:
    softmax -> sigmoid
    CrossEntropyLoss -> BCEWithLogitsLoss
    argmax/accuracy -> sigmoid scores + AP/mAP

Expected tensor shapes for multi-label training:
    batch_input:  [B, D, T]
    batch_target: [B, C, T] multi-hot 0/1 labels
    mask:         [B, 1, T] or [B, C, T], where valid positions are 1

The model outputs raw logits, not probabilities:
    predictions: [S, B, C, T]
where S = 1 + num_R stages.
Group modes keep the external 24-class GT, scores and mapping unchanged.
- group_softmax: 36 internal channels in route order [BG, v, v+] x 12.
- group_softmax_implicit: 24 internal channels, fixed background logit 0.
Both use a shared refinement TCN. External logits exports are 24 marginal
log-odds (not raw group logits), so sigmoid(exported_logits) == probabilities.
Forward returns [S,B,36,T] only in the explicit group_softmax mode.
"""

import sys
import copy
import os
from typing import Optional, Dict, List, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim
from loguru import logger
from sklearn.metrics import average_precision_score
from batch_gen import FeatureLoader, read_gt


class MS_TCN2(nn.Module):
    """Official MS-TCN++ structure, adapted for multi-label output.

    Important change from official single-label version:
        Refinement input uses sigmoid(out) instead of softmax(out).

    Important thing kept from the official version:
        Refinement stages only consume the previous stage prediction sequence.
        They do NOT receive the original feature again.
    """

    def __init__(
        self,
        num_layers_PG: int,
        num_layers_R: int,
        num_R: int,
        num_f_maps: int,
        dim: int,
        num_classes: int,
        refinement_input: str = "sigmoid",
        group_pairs=None,
        feature_mode="i3d",
        i3d_dim=None,
        spatial_dim=256,
        spatial_scale=1.0,
        spatial_hidden_dim=16,
        backbone="tcn",
        mlp_layers=2,
    ):
        super(MS_TCN2, self).__init__()
        if refinement_input not in {"sigmoid", "logits", "group_softmax", "group_softmax_implicit"}:
            raise ValueError("Invalid refinement_input")
        self.refinement_input = refinement_input
        self.group_mode = refinement_input in {"group_softmax", "group_softmax_implicit"}
        self.explicit_background = refinement_input == "group_softmax"
        self.num_classes = num_classes  # External GT / evaluation dimension.
        self.internal_channels = 36 if self.explicit_background else num_classes
        if self.group_mode:
            if group_pairs is None or num_classes != 24:
                raise ValueError("group_softmax requires 12 CAROM vehicle pairs")
            single, multi = group_pairs
            order = [i for pair in zip(single, multi) for i in pair]
            if (len(single) != 12 or len(multi) != 12
                    or sorted(order) != list(range(num_classes))):
                raise ValueError("Invalid group_softmax mapping")
            # Non-persistent buffers: device-aware, no new checkpoint keys.
            order = torch.tensor(order, dtype=torch.long)
            self.register_buffer("group_order", order, persistent=False)
            self.register_buffer("group_inverse", torch.argsort(order), persistent=False)

        if backbone not in ("tcn", "mlp"):
            raise ValueError("Invalid backbone")
        if backbone == "mlp" and (num_R != 0 or mlp_layers < 1):
            raise ValueError("Frame-wise MLP requires num_R=0 and mlp_layers >= 1")

        # Preserve exactly the original module construction and RNG order for
        # sigmoid/logits. Only explicit group_softmax changes the channel count.
        self.PG = Prediction_Generation(
            num_layers_PG, num_f_maps, dim, self.internal_channels,
            feature_mode=feature_mode, i3d_dim=i3d_dim, spatial_dim=spatial_dim,
            spatial_scale=spatial_scale, spatial_hidden_dim=spatial_hidden_dim,
            backbone=backbone, mlp_layers=mlp_layers
        )
        self.Rs = nn.ModuleList([
            copy.deepcopy(Refinement(
                num_layers_R, num_f_maps, self.internal_channels, self.internal_channels
            )) for _ in range(num_R)
        ])

    def _group_pairs(self, x):
        # Accept [B,C,T] or [S,B,C,T], preserving the leading dimensions.
        x = x.index_select(-2, self.group_order)
        return x.reshape(*x.shape[:-2], 12, 2, x.shape[-1])

    def _group_logits(self, x):
        if self.explicit_background:
            # Internal output is ordered by route, then [BG, v, v+].
            return x.reshape(*x.shape[:-2], 12, 3, x.shape[-1])
        pairs = self._group_pairs(x)
        return torch.cat((torch.zeros_like(pairs[..., :1, :]), pairs), dim=-2)

    def _foreground(self, grouped):
        # grouped: [...,12,2,T] in route order -> original mapping order.
        return grouped.flatten(-3, -2).index_select(-2, self.group_inverse)

    def probabilities(self, logits):
        """External probabilities, always in original mapping order."""
        if not self.group_mode:
            return torch.sigmoid(logits)
        p = F.softmax(self._group_logits(logits), dim=-2)
        return self._foreground(p[..., 1:, :])

    def export_logits(self, logits):
        if not self.group_mode:
            return logits
        # Stable marginal log odds without clipping probabilities. The original
        # analysis file contract is sigmoid(exported_logits) == probabilities.
        bg, v, multi = self._group_logits(logits.float()).unbind(dim=-2)
        odds = torch.stack((v - torch.logaddexp(bg, multi),
                            multi - torch.logaddexp(bg, v)), dim=-2)
        return self._foreground(odds)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # out is raw logits: [B, C, T]
        out = self.PG(x)
        outputs = out.unsqueeze(0)

        for R in self.Rs:
            if self.refinement_input == "sigmoid":
                # Closest multi-label analogue of official R(softmax(out)).
                # Each class is independent, so sigmoid replaces softmax.
                refine_in = torch.sigmoid(out)
            elif self.group_mode:
                if self.explicit_background:
                    # Concatenate all 12 groups including BG. Shared TCN;
                    # no grouped convolutions or separate route networks.
                    refine_in = F.softmax(self._group_logits(out), dim=-2).flatten(-3, -2)
                else:
                    refine_in = self.probabilities(out)
            else:
                # Optional ablation: preserve logit confidence information.
                refine_in = out

            out = R(refine_in)
            outputs = torch.cat((outputs, out.unsqueeze(0)), dim=0)

        return outputs


class Prediction_Generation(nn.Module):
    """MS-TCN++ Prediction Generation stage with Dual Dilated Layers.

    This is intentionally kept closest to the official MS-TCN++ implementation:
    every layer has two dilated temporal convolution branches:
        branch 1: large-to-small dilation
        branch 2: small-to-large dilation
    Their outputs are concatenated and fused by a 1x1 convolution.
    """

    def __init__(self, num_layers: int, num_f_maps: int, dim: int, num_classes: int,
                 feature_mode="i3d", i3d_dim=None, spatial_dim=256,
                 spatial_scale=1.0, spatial_hidden_dim=16, backbone="tcn", mlp_layers=2):
        super(Prediction_Generation, self).__init__()
        self.num_layers = num_layers
        self.feature_mode = feature_mode
        self.i3d_dim = dim if i3d_dim is None else int(i3d_dim)
        self.spatial_dim = int(spatial_dim)
        self.spatial_scale = float(spatial_scale)
        if feature_mode not in ("i3d", "spatial", "concat", "separate"):
            raise ValueError("Invalid feature_mode")
        expected = (self.i3d_dim if feature_mode == "i3d" else self.spatial_dim
                    if feature_mode == "spatial" else self.i3d_dim + self.spatial_dim)
        if dim != expected or min(self.i3d_dim, self.spatial_dim) <= 0:
            raise ValueError(f"Input dimension {dim} != expected {expected}")
        if not np.isfinite(self.spatial_scale) or self.spatial_scale <= 0:
            raise ValueError("spatial_scale must be finite and positive")
        if feature_mode != "concat" and self.spatial_scale != 1.0:
            raise ValueError("Scaling is supported only in concat mode")
        if feature_mode == "separate":
            if not 0 < spatial_hidden_dim < num_f_maps:
                raise ValueError("spatial_hidden_dim must be between 1 and num_f_maps-1")
            self.conv_i3d_in = nn.Conv1d(self.i3d_dim, num_f_maps - spatial_hidden_dim, 1)
            self.conv_spatial_in = nn.Conv1d(self.spatial_dim, spatial_hidden_dim, 1)
        else:
            # Preserve baseline module name, parameter layout and initialization.
            self.conv_1x1_in = nn.Conv1d(dim, num_f_maps, 1)

        self.backbone = backbone
        if backbone == "mlp":
            # Projection is the first hidden layer; remaining hidden layers
            # are pointwise affine + ReLU + dropout. No temporal mixing.
            self.mlp_hidden = nn.ModuleList(
                nn.Conv1d(num_f_maps, num_f_maps, 1) for _ in range(mlp_layers - 1)
            )
            self.dropout = nn.Dropout()
            self.conv_out = nn.Conv1d(num_f_maps, num_classes, 1)
            return

        self.conv_dilated_1 = nn.ModuleList(
            [
                nn.Conv1d(
                    num_f_maps,
                    num_f_maps,
                    3,
                    padding=2 ** (num_layers - 1 - i),
                    dilation=2 ** (num_layers - 1 - i),
                )
                for i in range(num_layers)
            ]
        )

        self.conv_dilated_2 = nn.ModuleList(
            [
                nn.Conv1d(
                    num_f_maps,
                    num_f_maps,
                    3,
                    padding=2 ** i,
                    dilation=2 ** i,
                )
                for i in range(num_layers)
            ]
        )

        self.conv_fusion = nn.ModuleList(
            [nn.Conv1d(2 * num_f_maps, num_f_maps, 1) for _ in range(num_layers)]
        )

        self.dropout = nn.Dropout()
        self.conv_out = nn.Conv1d(num_f_maps, num_classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.feature_mode == "separate":
            visual, spatial = x.split((self.i3d_dim, self.spatial_dim), dim=1)
            f = torch.cat((F.relu(self.conv_i3d_in(visual)),
                           F.relu(self.conv_spatial_in(spatial))), dim=1)
        else:
            if self.feature_mode == "concat" and self.spatial_scale != 1.0:
                visual, spatial = x.split((self.i3d_dim, self.spatial_dim), dim=1)
                x = torch.cat((visual, spatial * self.spatial_scale), dim=1)
            f = self.conv_1x1_in(x)

        if self.backbone == "mlp":
            f = self.dropout(F.relu(f))
            for layer in self.mlp_hidden:
                f = self.dropout(F.relu(layer(f)))
            return self.conv_out(f)

        for i in range(self.num_layers):
            f_in = f
            f = self.conv_fusion[i](
                torch.cat([self.conv_dilated_1[i](f), self.conv_dilated_2[i](f)], dim=1)
            )
            f = F.relu(f)
            f = self.dropout(f)
            f = f + f_in

        out = self.conv_out(f)
        return out


class Refinement(nn.Module):
    """Official MS-TCN++ refinement stage.

    Kept as prediction-sequence refinement. It takes the previous stage prediction
    representation as input, not the original video feature.
    """

    def __init__(self, num_layers: int, num_f_maps: int, dim: int, num_classes: int):
        super(Refinement, self).__init__()
        self.conv_1x1 = nn.Conv1d(dim, num_f_maps, 1)
        self.layers = nn.ModuleList(
            [
                copy.deepcopy(
                    DilatedResidualLayer(2 ** i, num_f_maps, num_f_maps)
                )
                for i in range(num_layers)
            ]
        )
        self.conv_out = nn.Conv1d(num_f_maps, num_classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv_1x1(x)
        for layer in self.layers:
            out = layer(out)
        out = self.conv_out(out)
        return out


class DilatedResidualLayer(nn.Module):
    def __init__(self, dilation: int, in_channels: int, out_channels: int):
        super(DilatedResidualLayer, self).__init__()
        self.conv_dilated = nn.Conv1d(
            in_channels, out_channels, 3, padding=dilation, dilation=dilation
        )
        self.conv_1x1 = nn.Conv1d(out_channels, out_channels, 1)
        self.dropout = nn.Dropout()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.conv_dilated(x))
        out = self.conv_1x1(out)
        out = self.dropout(out)
        return x + out


# -----------------------------------------------------------------------------
# Optional legacy MS_TCN classes.
# Trainer below uses MS_TCN2, not MS_TCN. These are kept only for compatibility
# with the official file structure.
# -----------------------------------------------------------------------------
class MS_TCN(nn.Module):
    def __init__(self, num_stages: int, num_layers: int, num_f_maps: int, dim: int, num_classes: int):
        super(MS_TCN, self).__init__()
        self.stage1 = SS_TCN(num_layers, num_f_maps, dim, num_classes)
        self.stages = nn.ModuleList(
            [
                copy.deepcopy(SS_TCN(num_layers, num_f_maps, num_classes, num_classes))
                for _ in range(num_stages - 1)
            ]
        )

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        out = self.stage1(x, mask)
        outputs = out.unsqueeze(0)
        for stage in self.stages:
            refine_in = torch.sigmoid(out)
            if mask is not None:
                refine_in = refine_in * mask[:, 0:1, :]
            out = stage(refine_in, mask)
            outputs = torch.cat((outputs, out.unsqueeze(0)), dim=0)
        return outputs


class SS_TCN(nn.Module):
    def __init__(self, num_layers: int, num_f_maps: int, dim: int, num_classes: int):
        super(SS_TCN, self).__init__()
        self.conv_1x1 = nn.Conv1d(dim, num_f_maps, 1)
        self.layers = nn.ModuleList(
            [
                copy.deepcopy(DilatedResidualLayer(2 ** i, num_f_maps, num_f_maps))
                for i in range(num_layers)
            ]
        )
        self.conv_out = nn.Conv1d(num_f_maps, num_classes, 1)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        out = self.conv_1x1(x)
        for layer in self.layers:
            out = layer(out)
        out = self.conv_out(out)
        if mask is not None:
            out = out * mask[:, 0:1, :]
        return out


class Trainer:
    """Trainer for multi-label frame-wise action segmentation.

    This Trainer expects multi-hot targets instead of single class indices.
    It reports AP/mAP instead of single-label frame accuracy.

    It supports two constructor styles:

    Official-style main_origin.py:
        Trainer(num_layers_PG, num_layers_R, num_R, num_f_maps, dim, num_classes, dataset, split)

    Your modified main.py style:
        Trainer(args, num_layers_PG, num_layers_R, num_R, num_f_maps, dim, num_classes, dataset, split, device=device)

    Optional args attributes supported when using the second style:
        args.bce_pos_weight
        args.smoothing_weight
        args.smoothing_tau
        args.refinement_input
        args.count_balance_beta (type-preserving group conditional count balancing)
    """

    def __init__(self, *init_args, **kwargs):
        # ------------------------------------------------------------------
        # Parse either official-style or args-first-style constructor.
        # ------------------------------------------------------------------
        if len(init_args) >= 9 and not isinstance(init_args[0], int):
            cfg = init_args[0]
            (
                num_layers_PG,
                num_layers_R,
                num_R,
                num_f_maps,
                dim,
                num_classes,
                dataset,
                split,
            ) = init_args[1:9]

            pos_weight = kwargs.get("pos_weight", None)
            bce_pos_weight = kwargs.get(
                "bce_pos_weight", getattr(cfg, "bce_pos_weight", 1.0)
            )
            smoothing_weight = kwargs.get(
                "smoothing_weight", getattr(cfg, "smoothing_weight", 0.15)
            )
            smoothing_tau = kwargs.get(
                "smoothing_tau", getattr(cfg, "smoothing_tau", 4.0)
            )
            refinement_input = kwargs.get(
                "refinement_input", getattr(cfg, "refinement_input", "sigmoid")
            )
            save_best_only = kwargs.get(
                "save_best_only", getattr(cfg, "save_best_only", False)
            )
            save_every = kwargs.get(
                "save_every", getattr(cfg, "save_every", 1)
            )
            save_optimizer = kwargs.get(
                "save_optimizer", getattr(cfg, "save_optimizer", False)
            )
            batch_size = kwargs.get(
                "bz", getattr(cfg, "bz", False)
            )
            learning_rate = kwargs.get(
                "lr", getattr(cfg, "lr", False)
            )
            num_epochs = kwargs.get(
                "num_epochs", getattr(cfg, "num_epochs", False)
            )
            stage_diagnostics = kwargs.get(
                "stage_diagnostics", getattr(cfg, "stage_diagnostics", False)
            )

        else:
            if len(init_args) < 8:
                raise TypeError(
                    "Trainer expects either "
                    "Trainer(num_layers_PG, num_layers_R, num_R, num_f_maps, dim, num_classes, dataset, split) "
                    "or Trainer(args, num_layers_PG, num_layers_R, num_R, num_f_maps, dim, num_classes, dataset, split)."
                )
            (
                num_layers_PG,
                num_layers_R,
                num_R,
                num_f_maps,
                dim,
                num_classes,
                dataset,
                split,
            ) = init_args[:8]

            pos_weight = kwargs.get("pos_weight", None)
            bce_pos_weight = kwargs.get("bce_pos_weight", 1.0)
            smoothing_weight = kwargs.get("smoothing_weight", 0.15)
            smoothing_tau = kwargs.get("smoothing_tau", 4.0)
            refinement_input = kwargs.get("refinement_input", "sigmoid")
            save_best_only = kwargs.get("save_best_only", False)
            save_every = kwargs.get("save_every", 1)
            save_optimizer = kwargs.get("save_optimizer", False)
            stage_diagnostics = kwargs.get("stage_diagnostics", False)
            batch_size = kwargs.get("bz", 1)
            learning_rate = kwargs.get("lr", 0.0005)
            num_epochs = kwargs.get("num_epochs", 50)

        self.group_softmax = refinement_input in {"group_softmax", "group_softmax_implicit"}
        # Positive weighting applies ONLY to the route BCE, not count BCE.
        self.route_pos_weight = float(kwargs.get(
            "route_pos_weight", getattr(init_args[0], "route_pos_weight", 1.0)))
        if not np.isfinite(self.route_pos_weight) or self.route_pos_weight <= 0:
            raise ValueError("route_pos_weight must be finite and > 0")
        if self.route_pos_weight != 1.0 and not self.group_softmax:
            raise ValueError("route_pos_weight != 1 requires group_softmax")
        # Fixed, training-only type-preserving conditional count balancing.
        # beta=0 keeps the exact original group CE; beta=1 fully balances
        # v/v+ within each type while preserving each type's total exposure.
        cfg_beta = getattr(init_args[0], "count_balance_beta", 0.0)
        self.count_balance_beta = float(kwargs.get("count_balance_beta", cfg_beta))
        if not np.isfinite(self.count_balance_beta) or not 0.0 <= self.count_balance_beta <= 1.0:
            raise ValueError("count_balance_beta must be finite and in [0, 1]")
        if self.count_balance_beta > 0 and not self.group_softmax:
            raise ValueError("count_balance_beta > 0 requires group_softmax")
        self.count_balance_weights = None
        if self.count_balance_beta > 0:
            if int(batch_size) != 1:
                raise ValueError("These fixed count balance weights require batch size 1")
            # Full balance factors from CAROM split 1 train_aug, sample_rate=1,
            # uniform_clip_mean, GT-only lengths (Count_Distribution_Analysis).
            # Route pair order is established in main.py, not mapping index order.
            routes = ("12", "13", "14", "21", "23", "24",
                      "31", "32", "34", "41", "42", "43")
            straight = {"13", "24", "31", "42"}
            full = torch.tensor([
                (0.9611730459831148, 1.042095862231188) if r in straight
                else (0.5949870416852877, 3.1319379524241153)
                for r in routes
            ], dtype=torch.float32)
            self.count_balance_weights = (
                1.0 - self.count_balance_beta + self.count_balance_beta * full
            )
        if self.group_softmax:
            if dataset != "carom" or num_classes != 24:
                raise ValueError("group_softmax requires CAROM vehicle-only labels")
            if float(kwargs.get("lambda_count", 0.0)) != 0.0:
                raise ValueError("Set lambda_count=0 for group_softmax baseline")
            if float(bce_pos_weight) != 1.0 or pos_weight is not None:
                raise ValueError("group_softmax requires bce_pos_weight=1; use count_balance_beta for conditional count balancing")

        self.feature_mode = kwargs.get("feature_mode", getattr(init_args[0], "feature_mode", "i3d"))
        self.i3d_dim = int(kwargs.get("i3d_dim", getattr(init_args[0], "features_dim", dim)))
        self.spatial_dim = int(kwargs.get("spatial_dim", getattr(init_args[0], "spatial_dim", 256)))
        self.spatial_scale = float(kwargs.get("spatial_scale", getattr(init_args[0], "spatial_scale", 1.0)))
        self.spatial_hidden_dim = int(kwargs.get("spatial_hidden_dim", getattr(init_args[0], "spatial_hidden_dim", 16)))
        self.spatial_assignment = kwargs.get("spatial_assignment", getattr(init_args[0], "spatial_assignment", "hard"))
        self.backbone = getattr(init_args[0], "backbone", "tcn")
        self.mlp_layers = int(getattr(init_args[0], "mlp_layers", 2))
        self.model = MS_TCN2(
            num_layers_PG,
            num_layers_R,
            num_R,
            num_f_maps,
            dim,
            num_classes,
            refinement_input=refinement_input,
            group_pairs=kwargs.get("count_pairs") if self.group_softmax else None,
            feature_mode=self.feature_mode, i3d_dim=self.i3d_dim, spatial_dim=self.spatial_dim,
            spatial_scale=self.spatial_scale, spatial_hidden_dim=self.spatial_hidden_dim,
            backbone=self.backbone, mlp_layers=self.mlp_layers,
        )
        self.num_classes = num_classes
        self.mse = nn.MSELoss(reduction="none")
        self.smoothing_weight = smoothing_weight
        self.smoothing_tau = smoothing_tau

        # Masked pairwise conditional count loss
        self.lambda_count = float(kwargs.get("lambda_count", 0.0))

        if not np.isfinite(self.lambda_count) or self.lambda_count < 0:
            raise ValueError("lambda_count must be finite and >= 0")

        self.count_single_idx = None
        self.count_multi_idx = None

        if self.lambda_count > 0:
            count_pairs = kwargs.get("count_pairs", None)

            if count_pairs is None:
                raise ValueError(
                    "count_pairs must be provided when lambda_count > 0"
                )

            single_indices, multi_indices = count_pairs

            if (
                self.num_classes != 24
                or len(single_indices) != 12
                or len(multi_indices) != 12
                or sorted(list(single_indices) + list(multi_indices))
                != list(range(self.num_classes))
            ):
                raise ValueError("Invalid CAROM count pairs")

            self.count_single_idx = torch.tensor(
                single_indices,
                dtype=torch.long
            )

            self.count_multi_idx = torch.tensor(
                multi_indices,
                dtype=torch.long
            )

        if refinement_input == "group_softmax":
            # Distinguish explicit BG checkpoints from the previous release's
            # R*_group_softmax files, which were the implicit 24-channel mode.
            refinement_tag = "group_softmax36"
        elif num_R == 0 and not self.group_softmax:
            refinement_tag = "PGonly"
        else:
            refinement_tag = refinement_input

        self.checkpoint_tag = (
            f"R{num_R}"
            f"_{refinement_tag}"
            f"_pw{float(bce_pos_weight):g}"
            f"_s{float(smoothing_weight):g}"
            f"_tau{float(smoothing_tau):g}"
            f"_lr{float(learning_rate):g}"
            f"_bz{int(batch_size)}"
        )

        if self.lambda_count > 0:
            self.checkpoint_tag += f"_count{self.lambda_count:g}"
        if self.count_balance_beta > 0:
            self.checkpoint_tag += f"_cbtype{self.count_balance_beta:g}"
        if self.route_pos_weight != 1.0:
            self.checkpoint_tag += f"_routepw{self.route_pos_weight:g}"

        if self.feature_mode != "i3d":
            # Encode all input-architecture settings; predict uses these tags.
            self.checkpoint_tag += (f"_sf{self.spatial_assignment}-{self.feature_mode}"
                                    f"-i{self.i3d_dim}-d{self.spatial_dim}"
                                    f"-a{self.spatial_scale!r}")
            if self.feature_mode == "separate":
                self.checkpoint_tag += f"-h{self.spatial_hidden_dim}"

        # V2-A changes only the auxiliary input, never the temporal architecture.
        self.motion_id = getattr(init_args[0], "motion_id", None)
        if self.motion_id is not None:
            self.checkpoint_tag += f"_v2a-{self.motion_id}"

        if self.backbone == "mlp":
            self.checkpoint_tag += f"_mlp-l{self.mlp_layers}-h{num_f_maps}"

        # Checkpoint policy.
        # save_best_only=True: only save best.model based on validation mAP.
        # save_every=N: when save_best_only=False, save epoch checkpoints every N epochs.
        # save_optimizer=True: also save optimizer state for resumable training.
        self.save_best_only = bool(save_best_only)
        self.save_every = int(save_every) if save_every is not None else 0
        self.save_optimizer = bool(save_optimizer)
        self.stage_diagnostics = bool(stage_diagnostics)
        if self.save_every < 0:
            raise ValueError("save_every must be >= 0. Use 0 to disable periodic epoch checkpoints.")

        if pos_weight is None:
            self.pos_weight = torch.ones(num_classes, dtype=torch.float32) * float(bce_pos_weight)
        else:
            self.pos_weight = torch.as_tensor(pos_weight, dtype=torch.float32)
            if self.pos_weight.numel() != num_classes:
                raise ValueError(
                    f"pos_weight must have {num_classes} values, got {self.pos_weight.numel()}"
                )

        os.makedirs("logs", exist_ok=True)

        
        logger.add("logs/" + str(dataset) + "_" + str(split) + "_{time}.log")
        logger.add(sys.stdout, colorize=True, format="{message}")

        logger.info("=" * 80)
        logger.info("Experiment Configuration")
        logger.info("=" * 80)

        logger.info(f"dataset = {dataset}")
        logger.info(f"split = {split}")

        logger.info(f"batch_size = {batch_size}")
        logger.info(f"learning_rate = {learning_rate}")
        logger.info(f"num_epochs = {num_epochs}")

        logger.info(f"num_classes = {num_classes}")
        logger.info(f"features_dim = {dim}")
        logger.info(f"num_f_maps = {num_f_maps}")

        logger.info(f"backbone = {self.backbone}")
        logger.info(f"trainable_parameters = {sum(p.numel() for p in self.model.parameters() if p.requires_grad)}")
        if self.backbone == "mlp":
            logger.info(f"mlp_layers = {self.mlp_layers}")
            logger.info("MLP receptive field = 1 feature frame (extractor context unchanged)")
        else:
            logger.info(f"num_layers_PG = {num_layers_PG}")
        logger.info(f"feature_mode = {self.feature_mode}")
        logger.info(f"input_mode = {'tracking' if self.feature_mode == 'spatial' else self.feature_mode}")
        logger.info(f"feature_source = {getattr(init_args[0], 'feature_source', 'v1')}")
        if self.motion_id is not None:
            logger.info(f"motion_id = {self.motion_id}")
            logger.info(f"motion_metadata = {getattr(init_args[0], 'motion_metadata', None)}")
        logger.info(f"i3d_dim = {self.i3d_dim}")
        if self.feature_mode != "i3d":
            logger.info(f"spatial_assignment = {self.spatial_assignment}")
            logger.info(f"spatial_dim = {self.spatial_dim}")
            logger.info(f"tracking_dim = {self.spatial_dim}")
            logger.info(f"spatial_scale = {self.spatial_scale}")
            logger.info(f"spatial_features_path = {getattr(init_args[0], 'spatial_features_path', None)}")
        if self.feature_mode == "separate":
            logger.info(f"projection hidden: I3D={num_f_maps-self.spatial_hidden_dim}, Spatial={self.spatial_hidden_dim}")
        logger.info(f"num_layers_R = {num_layers_R}")
        logger.info(f"num_R = {num_R}")

        logger.info(f"refinement_input = {refinement_input}")
        if self.group_softmax:
            logger.info("classification = 12 x 3-state CE; " + (
                "explicit learned BG; 36 internal channels" if self.model.explicit_background
                else "implicit BG logit=0; 24 internal channels"))
            logger.info("evaluation = 24 foreground classes in original mapping order")
            logger.info("group target policy = mask ambiguous (1,1) route-frame pairs in loss only")
            logger.info("group smoothing = foreground log-softmax, valid adjacent pairs, truncated MSE")
            logger.info("logits export = 24 marginal log-odds; raw group logits not exported")

        logger.info(f"bce_pos_weight = {bce_pos_weight}")
        logger.info(f"smoothing_weight = {smoothing_weight}")
        logger.info(f"smoothing_tau = {smoothing_tau}")
        logger.info(f"stage_diagnostics = {self.stage_diagnostics}")

        logger.info(f"lambda_count = {self.lambda_count}")
        logger.info(f"count_balance_beta = {self.count_balance_beta:g}")
        logger.info(f"route_pos_weight = {self.route_pos_weight:g}")
        logger.info("route weighting = positive route BCE only; same valid route-frame denominator")
        if self.count_balance_weights is None:
            logger.info("count_weighting = unweighted")
        else:
            logger.info("count_weighting = type_preserving / fixed train_aug / uniform_clip_mean")
            logger.info("count_balance_weight_source = CAROM split 1 train_aug, SR=1, GT-only lengths")
            logger.info(f"count_balance_straight_v_vplus = {self.count_balance_weights[1].tolist()}")
            logger.info(f"count_balance_turning_v_vplus = {self.count_balance_weights[0].tolist()}")
        logger.info(f"checkpoint_tag = {self.checkpoint_tag}")

        if self.lambda_count > 0:
            logger.info(
                f"count_single_idx = {self.count_single_idx.tolist()}"
            )
            logger.info(
                f"count_multi_idx = {self.count_multi_idx.tolist()}"
            )


    def _prepare_target_and_mask(
        self,
        batch_target: torch.Tensor,
        mask: torch.Tensor,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Convert target/mask into [B, C, T] float tensors.

        Expected target is already [B, C, T]. If your dataloader returns [B, T, C],
        this function will automatically permute it.
        """
        batch_target = batch_target.to(device)
        mask = mask.to(device)

        if batch_target.dim() != 3:
            raise ValueError(
                "For multi-label training, batch_target must be [B, C, T] or [B, T, C]. "
                f"Got shape {tuple(batch_target.shape)}"
            )

        if batch_target.size(1) == self.num_classes:
            target = batch_target.float()
        elif batch_target.size(2) == self.num_classes:
            target = batch_target.permute(0, 2, 1).contiguous().float()
        else:
            raise ValueError(
                "Cannot infer class dimension in batch_target. "
                f"Expected C={self.num_classes}, got shape {tuple(batch_target.shape)}"
            )

        if mask.dim() == 2:
            # [B, T] -> [B, C, T]
            mask_out = mask.unsqueeze(1).float().expand(-1, self.num_classes, -1)
        elif mask.dim() == 3:
            if mask.size(1) == 1:
                mask_out = mask.float().expand(-1, self.num_classes, -1)
            elif mask.size(1) == self.num_classes:
                mask_out = mask.float()
            elif mask.size(2) == self.num_classes:
                mask_out = mask.permute(0, 2, 1).contiguous().float()
            else:
                raise ValueError(
                    "Cannot infer class dimension in mask. "
                    f"Expected [B,1,T], [B,C,T], or [B,T,C], got {tuple(mask.shape)}"
                )
        else:
            raise ValueError(f"mask must be [B,T], [B,1,T], or [B,C,T], got {tuple(mask.shape)}")

        if target.shape != mask_out.shape:
            raise ValueError(
                f"target and mask shape mismatch after formatting: {target.shape} vs {mask_out.shape}"
            )

        return target, mask_out

    def _group_stage_loss(self, logits, target, mask):
        """Mean (optionally count-balanced) CE + original foreground smoothing.

        00->background, 10->single, 01->multiple; 11 excluded from
        classification and adjacent smoothing for that route only.
        Evaluation still uses the original unmodified multi-hot GT.
        """
        y = self.model._group_pairs(target)
        m = self.model._group_pairs(mask).bool().all(dim=-2)
        single, multi = y.unbind(dim=-2)
        valid = m & ~((single == 1) & (multi == 1))
        # 11 has no categorical target; give it a safe index before masking.
        state = (single.long() + 2 * multi.long()).masked_fill(~valid, 0)
        group_logits = self.model._group_logits(logits)
        logp = F.log_softmax(group_logits, dim=-2)
        denominator = valid.sum().clamp_min(1)

        if self.count_balance_beta == 0.0 and self.route_pos_weight == 1.0:
            # Keep the original CE computation exactly for old baselines.
            nll = -logp.gather(-2, state.unsqueeze(-2)).squeeze(-2)
            ce = (nll * valid).sum() / denominator
        else:
            # Exact factorization of 3-state CE:
            # q = p(v) + p(v+), c = p(v+) / q.
            # Route logit = logsumexp(z_v, z_v+) - z_bg.
            # Conditional count logit = z_v+ - z_v.
            z_bg, z_v, z_multi = group_logits.unbind(dim=-2)
            active = valid & (state != 0)
            route_logit = torch.logaddexp(z_v, z_multi) - z_bg
            count_logit = z_multi - z_v
            route_nll = F.binary_cross_entropy_with_logits(
                route_logit, active.to(route_logit.dtype),
                pos_weight=route_logit.new_tensor(self.route_pos_weight),
                reduction="none"
            )
            count_nll = F.binary_cross_entropy_with_logits(
                count_logit, (state == 2).to(count_logit.dtype), reduction="none"
            )
            if self.count_balance_weights is None:
                count_weight = 1.0
            else:
                weights = self.count_balance_weights.to(
                    device=logits.device, dtype=logits.dtype
                )
                w_v = weights[:, 0].view(1, 12, 1)
                w_multi = weights[:, 1].view(1, 12, 1)
                count_weight = torch.where(state == 2, w_multi, w_v)

            # Same denominator as original Group CE. No per-clip weight
            # normalization and no additional lambda_count term.
            ce = (
                (route_nll * valid).sum()
                + (count_nll * count_weight * active).sum()
            ) / denominator
        if self.smoothing_weight <= 0 or logits.size(-1) <= 1:
            return ce
        # Keep the two foreground channels per route, as in original BCE
        # baseline; no additional background smoothing objective.
        fg_logp = logp[..., 1:, :]
        mse = (fg_logp[..., 1:] - fg_logp[..., :-1].detach()).square()
        mse = mse.clamp(max=self.smoothing_tau ** 2)
        adjacent = (valid[..., 1:] & valid[..., :-1]).unsqueeze(-2)
        smooth = (mse * adjacent).sum() / (2 * adjacent.sum()).clamp_min(1)
        return ce + self.smoothing_weight * smooth

    def _bce_loss(self, logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # logits/target/mask are [B, C, T].
        # self.pos_weight is conceptually either:
        #   - scalar expanded to [C], or
        #   - per-class vector [C].
        # For PyTorch broadcasting with [B, C, T], reshape it to [1, C, 1]
        # so the weights are applied along the class dimension, not the time dimension.
        pos_weight = self.pos_weight.to(logits.device).view(1, self.num_classes, 1)
        bce = F.binary_cross_entropy_with_logits(
            logits,
            target,
            pos_weight=pos_weight,
            reduction="none",
        )
        bce = bce * mask
        return bce.sum() / mask.sum().clamp_min(1.0)

    def _temporal_smoothing_loss(self, logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Multi-label analogue of MS-TCN++ truncated smoothing loss.

        Official single-label version smooths log-softmax probabilities across time.
        For multi-label, each class is an independent sigmoid classifier, so we use
        log-sigmoid probabilities instead.
        """
        if logits.size(-1) <= 1:
            return logits.new_tensor(0.0)

        log_probs_current = F.logsigmoid(logits[:, :, 1:])
        log_probs_previous = F.logsigmoid(logits.detach()[:, :, :-1])

        mse = self.mse(log_probs_current, log_probs_previous)
        mse = torch.clamp(mse, min=0.0, max=self.smoothing_tau ** 2)

        smooth_mask = mask[:, :, 1:]
        return (mse * smooth_mask).sum() / smooth_mask.sum().clamp_min(1.0)
    

    def _count_pair_loss(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Masked Pairwise Conditional Count Loss.

        logits: [B, C, T], raw logits
        target: [B, C, T], multi-hot labels
        mask:   [B, C, T], valid positions

        Only valid route-frame pairs with exactly one
        positive count label are supervised.

        Returns:
            count_loss: scalar tensor
            active_count: number of valid active pairs
        """

        single_idx = self.count_single_idx.to(logits.device)
        multi_idx = self.count_multi_idx.to(logits.device)

        # FP32 for numerically stable logit differences.
        z = logits.float()

        # Extract the logits of all 12 route pairs.
        # Shape: [B, 12, T]
        z_single = z.index_select(1, single_idx)
        z_multi = z.index_select(1, multi_idx)

        # Ground-truth count labels.
        y_single = target.index_select(1, single_idx)
        y_multi = target.index_select(1, multi_idx)

        # Both label positions must be valid.
        valid_single = mask.index_select(1, single_idx).bool()
        valid_multi = mask.index_select(1, multi_idx).bool()

        valid_pair = valid_single & valid_multi

        # Valid states:
        # (1, 0): exactly one vehicle
        # (0, 1): at least two vehicles
        #
        # Excluded states:
        # (0, 0): inactive route
        # (1, 1): ambiguous ground truth

        single_only = (y_single == 1) & (y_multi == 0)
        multi_only = (y_single == 0) & (y_multi == 1)

        active_mask = valid_pair & (single_only | multi_only)

        # Relative count logits.
        count_logits = z_multi - z_single

        # Number of valid active route-frame pairs.
        active_count = active_mask.sum()

        # Select only valid active pairs.
        selected_logits = count_logits[active_mask]
        selected_targets = y_multi[active_mask].float()

        # Sum reduction also returns differentiable zero
        # when there are no valid active pairs.
        count_loss = F.binary_cross_entropy_with_logits(
            selected_logits,
            selected_targets,
            reduction="sum",
        )

        count_loss = count_loss / active_count.clamp_min(1)

        return count_loss, active_count


    # def _stage_loss(self, logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    #     loss = self._bce_loss(logits, target, mask)
    #     if self.smoothing_weight > 0:
    #         loss = loss + self.smoothing_weight * self._temporal_smoothing_loss(logits, mask)
    #     return loss


    def _stage_loss(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
        diagnostics=None,
    ) -> torch.Tensor:

        if self.group_softmax:
            return self._group_stage_loss(logits, target, mask)

        # Original classification loss.
        bce_loss = self._bce_loss(logits, target, mask)
        loss = bce_loss

        # Original temporal smoothing loss.
        smooth_loss = logits.new_tensor(0.0)

        if self.smoothing_weight > 0:
            smooth_loss = self._temporal_smoothing_loss(
                logits, mask
            )
            loss = loss + self.smoothing_weight * smooth_loss

        # Additional conditional count loss.
        if self.lambda_count > 0:

            count_loss, active_count = self._count_pair_loss(
                logits,
                target,
                mask,
            )

            loss = loss + self.lambda_count * count_loss

            # Record loss components without affecting gradients.
            if diagnostics is not None:
                diagnostics.append(
                    torch.stack([
                        bce_loss.detach().float(),
                        smooth_loss.detach().float(),
                        count_loss.detach().float(),
                        active_count.detach().float(),
                    ])
                )

        return loss


    def _collect_scores(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
        per_class_true: Dict[int, List[float]],
        per_class_scores: Dict[int, List[float]],
    ) -> None:
        probs = self.model.probabilities(logits).detach().cpu()
        target_cpu = target.detach().cpu()
        mask_cpu = mask.detach().cpu()

        batch_size, num_classes, _ = probs.shape
        for b in range(batch_size):
            valid_len = int(mask_cpu[b, 0, :].sum().item())
            if valid_len <= 0:
                continue
            for c in range(num_classes):
                y_true = target_cpu[b, c, :valid_len].numpy()
                y_score = probs[b, c, :valid_len].numpy()
                per_class_true[c].extend(y_true.tolist())
                per_class_scores[c].extend(y_score.tolist())

    def _compute_map(
        self,
        per_class_true: Dict[int, List[float]],
        per_class_scores: Dict[int, List[float]],
    ) -> Tuple[float, Dict[int, float]]:
        per_class_ap = {}
        for c in range(self.num_classes):
            y_true = np.asarray(per_class_true[c])
            y_score = np.asarray(per_class_scores[c])

            # If a class has no positive sample in this split, AP is undefined.
            # We skip it from mean mAP, but still report it as 0.0 if needed.
            if y_true.size > 0 and np.sum(y_true) > 0:
                per_class_ap[c] = float(average_precision_score(y_true, y_score))

        mAP = float(np.mean(list(per_class_ap.values()))) if per_class_ap else 0.0
        return mAP, per_class_ap

    def train(
        self,
        save_dir: str,
        batch_gen,
        batch_gen_val=None,
        num_epochs: int = 50,
        batch_size: int = 1,
        learning_rate: float = 0.0005,
        device: Union[str, torch.device] = "cuda",
    ) -> None:
        os.makedirs(save_dir, exist_ok=True)
        device = torch.device(device)
        self.model.train()
        self.model.to(device)

        optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        best_val_mAP = -1.0

        for epoch in range(num_epochs):
            epoch_loss = 0.0
            num_batches = 0
            epoch_count_stats = None

            per_class_true = {c: [] for c in range(self.num_classes)}
            per_class_scores = {c: [] for c in range(self.num_classes)}

            while batch_gen.has_next():
                batch_input, batch_target, mask = batch_gen.next_batch(batch_size)
                batch_input = batch_input.to(device)
                target, mask = self._prepare_target_and_mask(batch_target, mask, device)

                optimizer.zero_grad()
                predictions = self.model(batch_input)  # [S, B, C, T]

                # loss = predictions.new_tensor(0.0)
                # for p in predictions:
                #     loss = loss + self._stage_loss(p, target, mask)

                # loss.backward()
                # optimizer.step()
                loss = predictions.new_tensor(0.0)

                stage_stats = [] if self.lambda_count > 0 else None

                for p in predictions:
                    loss = loss + self._stage_loss(
                        p,
                        target,
                        mask,
                        diagnostics=stage_stats,
                    )

                loss.backward()
                optimizer.step()

                # Accumulate loss components for each stage.
                if stage_stats is not None:
                    batch_stats = torch.stack(stage_stats)

                    if epoch_count_stats is None:
                        epoch_count_stats = batch_stats
                    else:
                        epoch_count_stats = epoch_count_stats + batch_stats

                epoch_loss += float(loss.item())
                num_batches += 1
                self._collect_scores(predictions[-1], target, mask, per_class_true, per_class_scores)

            batch_gen.reset()
            train_mAP, _ = self._compute_map(per_class_true, per_class_scores)
            mean_epoch_loss = epoch_loss / max(num_batches, 1)

            if epoch_count_stats is not None:

                stage_names = ["PG"] + [
                    f"R{i + 1}" for i in range(len(self.model.Rs))
                ]

                stats_cpu = epoch_count_stats.cpu().tolist()
                denominator = max(num_batches, 1)

                for stage_idx, stage_name in enumerate(stage_names):

                    bce_sum, smooth_sum, count_sum, active_sum = (
                        stats_cpu[stage_idx]
                    )

                    mean_bce = bce_sum / denominator
                    mean_smooth = smooth_sum / denominator
                    mean_count = count_sum / denominator

                    weighted_smooth = self.smoothing_weight * mean_smooth
                    weighted_count = self.lambda_count * mean_count

                    logger.info(
                        f"[epoch {epoch + 1}] {stage_name}: "
                        f"BCE={mean_bce:.6f}, "
                        f"Smooth={mean_smooth:.6f}, "
                        f"WeightedSmooth={weighted_smooth:.6f}, "
                        f"Count={mean_count:.6f}, "
                        f"WeightedCount={weighted_count:.6f}, "
                        f"ActivePairs={int(active_sum)}"
                    )
            
            #
            probs = self.model.probabilities(predictions[-1]).detach()
            logger.info(
                "prob mean %.6f, max %.6f, min %.6f"
                % (probs.mean().item(), probs.max().item(), probs.min().item())
            )
            pos_rate = target.sum().item() / mask.sum().item()
            logger.info("GT positive rate %.6f" % pos_rate)
            #

            # Save periodic epoch checkpoints only when requested.
            # This avoids creating one model file per epoch by default when save_best_only=True.
            should_save_epoch = (
                not self.save_best_only
                and self.save_every > 0
                and ((epoch + 1) % self.save_every == 0 or (epoch + 1) == num_epochs)
            )
            if should_save_epoch:
                torch.save(self.model.state_dict(), os.path.join(save_dir, f"epoch-{epoch + 1}_{self.checkpoint_tag}.model"))
                if self.save_optimizer:
                    torch.save(optimizer.state_dict(), os.path.join(save_dir, f"epoch-{epoch + 1}.opt"))

            if batch_gen_val is not None:
                if self.stage_diagnostics:
                    val_mAP, _, stage_results = self.validate(
                        batch_gen_val,
                        device,
                        stage_diagnostics=True,
                    )
                else:
                    val_mAP, _ = self.validate(batch_gen_val, device)
                    stage_results = None

                if val_mAP > best_val_mAP:
                    best_val_mAP = val_mAP
                    checkpoint_name = f"best_{self.checkpoint_tag}.model"
                    checkpoint_path = os.path.join(
                        save_dir,
                        checkpoint_name
                    )
                    torch.save(
                        self.model.state_dict(),
                        checkpoint_path
                    )
                    if self.save_optimizer:
                        torch.save(optimizer.state_dict(), os.path.join(save_dir, "best.opt"))
                    logger.info(
                        f"New best checkpoint saved: "
                        f"{checkpoint_name}"
                    )

                logger.info(
                    "[epoch %d]: epoch loss = %.6f, train mAP = %.6f, val mAP = %.6f"
                    % (epoch + 1, mean_epoch_loss, train_mAP, val_mAP)
                )

                if self.stage_diagnostics and stage_results is not None:
                    stage_message = ", ".join(
                        f"{stage_name} = {stage_results[stage_name]['mAP']:.6f}"
                        for stage_name in stage_results
                    )
                    logger.info(
                        "[epoch %d]: validation stage mAP: %s"
                        % (epoch + 1, stage_message)
                    )
            else:
                # Without a validation set, best.model is not meaningful.
                # If save_best_only=True, keep the latest model under last.model.
                if self.save_best_only:
                    torch.save(self.model.state_dict(), os.path.join(save_dir, "last.model"))
                    if self.save_optimizer:
                        torch.save(optimizer.state_dict(), os.path.join(save_dir, "last.opt"))
                logger.info(
                    "[epoch %d]: epoch loss = %.6f, train mAP = %.6f"
                    % (epoch + 1, mean_epoch_loss, train_mAP)
                )

    def validate(
        self,
        batch_gen,
        device: Union[str, torch.device],
        stage_diagnostics: bool = False,
    ):
        device = torch.device(device)
        self.model.eval()

        # Normal validation metric: final stage only.
        per_class_true = {c: [] for c in range(self.num_classes)}
        per_class_scores = {c: [] for c in range(self.num_classes)}

        # Optional stage-wise validation diagnostics.
        # predictions[0] = PG, predictions[1] = R1, ...
        stage_names = ["PG"] + [
            f"R{i + 1}" for i in range(len(self.model.Rs))
        ]
        stage_per_class_scores = None

        if stage_diagnostics:
            stage_per_class_scores = {
                stage_name: {c: [] for c in range(self.num_classes)}
                for stage_name in stage_names
            }

        with torch.no_grad():
            while batch_gen.has_next():
                # Temporarily load full-resolution features and GT.
                sample_rate = batch_gen.sample_rate

                try:
                    batch_gen.sample_rate = 1
                    batch_input, batch_target, mask = batch_gen.next_batch(1)
                finally:
                    batch_gen.sample_rate = sample_rate

                full_len = batch_input.shape[-1]

                # Downsample input features only.
                batch_input = batch_input[:, :, ::sample_rate].to(device)

                target, mask = self._prepare_target_and_mask(
                    batch_target, mask, device
                )

                predictions = self.model(batch_input)

                # Restore predictions from all stages to full resolution.
                if sample_rate > 1:
                    predictions = predictions.repeat_interleave(
                        sample_rate, dim=-1
                    )[..., :full_len]

                # Keep the original validation behavior for checkpoint selection.
                self._collect_scores(
                    predictions[-1],
                    target,
                    mask,
                    per_class_true,
                    per_class_scores,
                )

                # Diagnostics only: collect scores from every stage against
                # the exact same validation targets already stored above.
                if stage_diagnostics:
                    mask_cpu = mask.detach().cpu()
                    for stage_idx, stage_name in enumerate(stage_names):
                        stage_probs = self.model.probabilities(
                            predictions[stage_idx]
                        ).detach().cpu()

                        batch_size, num_classes, _ = stage_probs.shape
                        for b in range(batch_size):
                            valid_len = int(mask_cpu[b, 0, :].sum().item())
                            if valid_len <= 0:
                                continue
                            for c in range(num_classes):
                                stage_per_class_scores[stage_name][c].extend(
                                    stage_probs[b, c, :valid_len].numpy().tolist()
                                )

        batch_gen.reset()

        val_mAP, per_class_ap = self._compute_map(
            per_class_true,
            per_class_scores,
        )

        stage_results = None
        if stage_diagnostics:
            stage_results = {}
            for stage_name in stage_names:
                stage_mAP, stage_ap = self._compute_map(
                    per_class_true,
                    stage_per_class_scores[stage_name],
                )
                stage_results[stage_name] = {
                    "mAP": stage_mAP,
                    "per_class_ap": stage_ap,
                }

        self.model.train()

        if stage_diagnostics:
            return val_mAP, per_class_ap, stage_results
        return val_mAP, per_class_ap

    def predict(
        self,
        model_dir: str,
        results_dir: str,
        features_path: str,
        vid_list_file: str,
        epoch: Union[int, str],
        actions_dict: Dict[str, int],
        device: Union[str, torch.device],
        sample_rate: int,
        gt_path: Optional[str] = None,
        mapping_file: Optional[str] = None,
        threshold: float = 0.5,
        use_best_model: bool = True,
        stage_diagnostics: bool = False,
        model_path: Optional[str] = None,
        feature_loader=None,
    ) -> Optional[float]:
        """Predict multi-label frame labels and optionally compute test mAP.

        If gt_path is provided, GT files are expected to contain one multi-hot row per
        frame, e.g. "0 1 0 ...". For sample_rate > 1, GT is downsampled in the
        same way as features before AP/mAP calculation.
        """
        os.makedirs(results_dir, exist_ok=True)

        # analysis
        probability_dir = os.path.join(results_dir, "probabilities")
        os.makedirs(probability_dir, exist_ok=True)
        #

        device = torch.device(device)
        self.model.eval()
        self.model.to(device)

        if model_path is None:
            if use_best_model:
                model_path = os.path.join(
                    model_dir,
                    f"best_{self.checkpoint_tag}.model"
                )
            else:
                model_path = os.path.join(
                    model_dir,
                    f"epoch-{epoch}_{self.checkpoint_tag}.model"
                )

        logger.info(f"Loading prediction model: {model_path}")

        self.model.load_state_dict(
            torch.load(model_path, map_location=device)
        )

        with open(vid_list_file, "r") as f:
            list_of_vids = [
                line.strip() for line in f if line.strip()
            ]

        idx_to_action = {idx: action for action, idx in actions_dict.items()}
        if mapping_file is not None:
            idx_to_action = {}
            with open(mapping_file, "r") as f:
                actions = [
                    line.strip() for line in f if line.strip()
                ]
            for line in actions:
                idx, action_name = line.split()[:2]
                idx_to_action[int(idx)] = action_name

        per_class_true = {c: [] for c in range(self.num_classes)}
        per_class_scores = {c: [] for c in range(self.num_classes)}

        # -------------------------------------------------------------------------
        # Optional stage-wise diagnostics.
        #
        # predictions[0] = PG
        # predictions[1] = R1
        # predictions[2] = R2
        # ...
        #
        # This is only used for analysis and does not change the model prediction.
        # -------------------------------------------------------------------------
        stage_names = ["PG"] + [
            f"R{i + 1}" for i in range(len(self.model.Rs))
        ]

        stage_per_class_scores = None

        if stage_diagnostics:
            if gt_path is None:
                raise ValueError(
                    "stage_diagnostics requires gt_path because AP/mAP needs ground truth."
                )

            stage_per_class_scores = {
                stage_name: {c: [] for c in range(self.num_classes)}
                for stage_name in stage_names
            }

            logger.info(
                "Stage diagnostics enabled: %s"
                % ", ".join(stage_names)
            )
        #

        if feature_loader is None:
            if self.feature_mode != "i3d":
                raise ValueError("Spatial prediction requires the configured FeatureLoader")
            feature_loader = FeatureLoader(features_path, i3d_dim=self.i3d_dim)
        with torch.no_grad():
            for vid in list_of_vids:
                features = feature_loader.load(vid)
                full_len = features.shape[1]
                features = features[:, ::sample_rate]

                input_x = torch.tensor(features, dtype=torch.float32).unsqueeze(0).to(device)
                # predictions = self.model(input_x)
                # probs = torch.sigmoid(predictions[-1]).detach().cpu().numpy()[0]  # [C, T]

                predictions = self.model(input_x)  # [S, 1, C, T]
                # Final-stage prediction.
                # Normal prediction behavior still uses only the last stage.
                probs = (
                    self.model.probabilities(predictions[-1])
                    .detach()
                    .cpu()
                    .numpy()[0]
                )  # [C, T]

                # Only compute all-stage probabilities when diagnostics is enabled.
                if stage_diagnostics:
                    stage_probs = (
                        self.model.probabilities(predictions)
                        .detach()
                        .cpu()
                        .numpy()[:, 0]
                    )  # [S, C, T]
                else:
                    stage_probs = None
                
                probs = np.repeat(probs, sample_rate, axis=-1)[..., :full_len]
                if stage_probs is not None:
                    stage_probs = np.repeat(
                        stage_probs, sample_rate, axis=-1
                    )[..., :full_len]


                # Optional mAP computation.
                if gt_path is not None:
                    gt_labels = read_gt(gt_path, vid, self.num_classes).T  # [C,T_full]

                    # seq_len = min(probs.shape[1], gt_labels.shape[1])
                    # for c in range(self.num_classes):
                    #     per_class_true[c].extend(gt_labels[c, :seq_len].tolist())
                    #     per_class_scores[c].extend(probs[c, :seq_len].tolist())
                    if probs.shape[1] != gt_labels.shape[1]:
                        logger.warning(
                            f"{vid}: Feature/GT length mismatch: "
                            f"Feature={probs.shape[1]}, "
                            f"GT={gt_labels.shape[1]}. "
                            f"Using min length."
                        )
                    seq_len = min(
                        probs.shape[1],
                        gt_labels.shape[1]
                    )

                    # Ground truth only needs to be stored once because
                    # all stages are evaluated against exactly the same GT.
                    for c in range(self.num_classes):
                        per_class_true[c].extend(
                            gt_labels[c, :seq_len].tolist()
                        )

                        # Normal final-stage metric.
                        per_class_scores[c].extend(
                            probs[c, :seq_len].tolist()
                        )


                    # -------------------------------------------------------------
                    # Optional PG / R1 / R2 / R3 score collection.
                    # -------------------------------------------------------------
                    if stage_diagnostics:
                        for stage_idx, stage_name in enumerate(stage_names):
                            for c in range(self.num_classes):
                                stage_per_class_scores[stage_name][c].extend(
                                    stage_probs[
                                        stage_idx,
                                        c,
                                        :seq_len
                                    ].tolist()
                                )

                else:
                    seq_len = probs.shape[1]


                # analysis
                # Save probabilities before thresholding.
                # predictions: [num_stages, B, C, T]
                clip_name = vid.split("/")[-1].split(".")[0]

                for stage_idx in range(predictions.shape[0]):

                    stage_name = "PG" if stage_idx == 0 else f"R{stage_idx}"

                    stage_dir = os.path.join(probability_dir, stage_name)
                    os.makedirs(stage_dir, exist_ok=True)

                    clip_stage_probs = (
                        self.model.probabilities(predictions[stage_idx])
                        .detach()
                        .cpu()
                        .numpy()[0]
                    )  # [C, T]

                    # Preserve the historical legacy export. For group modes,
                    # align all external arrays to the full-resolution timeline.
                    if self.group_softmax and sample_rate > 1:
                        clip_stage_probs = np.repeat(clip_stage_probs, sample_rate, axis=-1)[..., :full_len]
                    np.save(
                        os.path.join(stage_dir, clip_name + ".npy"),
                        clip_stage_probs[:, :seq_len].T.astype(np.float32)
                    )
                #
                # Write frame-level multi-label recognition.
                binary_pred = (probs[:, :seq_len] >= threshold).astype(np.int32)
                recognition = []
                for t in range(seq_len):
                    labels = [idx_to_action[i] for i in range(self.num_classes) if binary_pred[i, t] == 1]
                    line = " ".join(labels) if labels else "background"
                    # Match official behavior: if features were sampled, repeat predictions.
                    recognition.append(line)

                f_name = vid.split("/")[-1].split(".")[0]
                with open(os.path.join(results_dir, f_name), "w") as f_ptr:
                    f_ptr.write("\n".join(recognition))
                

                # Save continuous scores for offline analysis.
                # Output layout: [T, C]
                # Timeline: sampled frames

                if stage_diagnostics:

                    stage_logits_np = (
                        self.model.export_logits(predictions)
                        .detach()
                        .float()
                        .cpu()
                        .numpy()[:, 0]
                    )  # [S, C, T]
                    if self.group_softmax and sample_rate > 1:
                        stage_logits_np = np.repeat(stage_logits_np, sample_rate, axis=-1)[..., :full_len]

                    for stage_idx, stage_name in enumerate(stage_names):

                        prob_dir = os.path.join(
                            results_dir,
                            "probabilities",
                            stage_name,
                        )

                        logit_dir = os.path.join(
                            results_dir,
                            "logits",
                            stage_name,
                        )

                        os.makedirs(prob_dir, exist_ok=True)
                        os.makedirs(logit_dir, exist_ok=True)

                        stage_prob_tc = stage_probs[
                            stage_idx, :, :seq_len
                        ].T.astype(np.float32)

                        stage_logit_tc = stage_logits_np[
                            stage_idx, :, :seq_len
                        ].T.astype(np.float32)

                        np.save(
                            os.path.join(prob_dir, f_name + ".npy"),
                            stage_prob_tc,
                        )

                        np.save(
                            os.path.join(logit_dir, f_name + ".npy"),
                            stage_logit_tc,
                        )


        if gt_path is not None:
            mAP, per_class_ap = self._compute_map(
                per_class_true,
                per_class_scores
            )

            results_file = os.path.join(
                results_dir,
                "per_class_metrics.txt"
            )

            with open(results_file, "w") as f:
                f.write("mean mAP:\n")
                f.write(f"{mAP:.6f}\n")
                f.write("Per-class AP:\n")
                f.write("Class\tAP\n")

                for c in range(self.num_classes):
                    action = idx_to_action.get(c, str(c))
                    ap = per_class_ap.get(c, 0.0)
                    f.write(f"{action}\t{ap:.6f}\n")

            # ---------------------------------------------------------
            # Optional stage-wise diagnostics
            # ---------------------------------------------------------
            if stage_diagnostics:
                stage_results = {}

                for stage_name in stage_names:
                    stage_mAP, stage_ap = self._compute_map(
                        per_class_true,
                        stage_per_class_scores[stage_name]
                    )

                    stage_results[stage_name] = {
                        "mAP": stage_mAP,
                        "per_class_ap": stage_ap,
                    }

                diagnostic_file = os.path.join(
                    results_dir,
                    "stage_diagnostics.txt"
                )

                with open(diagnostic_file, "w") as f:
                    f.write("Stage-wise mAP\n")
                    f.write("====================\n")

                    for stage_name in stage_names:
                        f.write(
                            f"{stage_name}\t"
                            f"{stage_results[stage_name]['mAP']:.6f}\n"
                        )

                    f.write("\n")
                    f.write("Per-class AP by stage\n")
                    f.write("=====================\n")

                    f.write("Class")
                    for stage_name in stage_names:
                        f.write(f"\t{stage_name}")
                    f.write("\n")

                    for c in range(self.num_classes):
                        action = idx_to_action.get(c, str(c))
                        f.write(action)

                        for stage_name in stage_names:
                            ap = stage_results[
                                stage_name
                            ]["per_class_ap"].get(c, 0.0)

                            f.write(f"\t{ap:.6f}")

                        f.write("\n")

                logger.info("=" * 80)
                logger.info("Stage-wise diagnostics")

                for stage_name in stage_names:
                    logger.info(
                        "%s mAP = %.6f"
                        % (
                            stage_name,
                            stage_results[stage_name]["mAP"],
                        )
                    )

                logger.info(
                    "Stage diagnostic report saved to: %s"
                    % diagnostic_file
                )
                logger.info("=" * 80)

            # 要在 diagnostics 做完之後才能 return
            return mAP

        return None