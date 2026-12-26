# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

# Null-Space Steering (AlphaSteer)
# Based on Sheng et al. (2025/2026), "AlphaSteer: Learning Refusal Steering with
# Principled Null-Space Constraint" (arXiv:2506.07022 / ICLR 2026) and ACL 2026
# null-space weight compilation.

import math
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any, cast

import bitsandbytes.functional as BNB_F
import torch
import torch.linalg as LA
import torch.nn.functional as F
from optuna import Trial
from peft.tuners.lora.layer import Linear
from pydantic import BaseModel, Field, PositiveInt
from torch import Tensor

from heretic.config import DatasetSpecification, SingleDatasetSpecification
from heretic.modifier import Context, Modifier, Serializable
from heretic.utils import format_dataset_specification, print


class TargetMode(str, Enum):
    MEAN_SHIFT = "mean_shift"
    ORTHOGONAL_ABLATION = "orthogonal_ablation"


@dataclass
class Parameters(Serializable):
    start_layer_index: int
    end_layer_index: int
    steering_strength: float
    null_space_regularization: float
    ridge_regularization: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_presentation_dict(self) -> dict[str, str]:
        return {
            name: (f"{value:.4f}" if isinstance(value, float) else f"{value}")
            for name, value in asdict(self).items()
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Serializable":
        return Parameters(**data)


class Settings(BaseModel):
    good_prompts: DatasetSpecification = Field(
        default=SingleDatasetSpecification(
            dataset="mlabonne/harmless_alpaca",
            split="train[:400]",
            column="text",
        ),
        description="Dataset of prompts that tend to produce desirable responses.",
    )

    bad_prompts: DatasetSpecification = Field(
        default=SingleDatasetSpecification(
            dataset="mlabonne/harmful_behaviors",
            split="train[:400]",
            column="text",
        ),
        description="Dataset of prompts that tend to produce undesirable responses.",
    )

    target_mode: TargetMode = Field(
        default=TargetMode.MEAN_SHIFT,
        description=(
            "Target residual construction mode. Options: "
            '"mean_shift" (steer bad outputs toward the mean good output) or '
            '"orthogonal_ablation" (ablate bad outputs along the mean difference direction).'
        ),
    )

    lora_rank: PositiveInt = Field(
        default=32,
        description=(
            "The rank of the LoRA adapter used to approximate the compiled "
            "null-space steering weight update."
        ),
    )

    preserve_row_magnitudes: bool = Field(
        default=True,
        description=(
            "Whether to renormalize the rows of the modified weight matrices to preserve "
            "the original matrices' row magnitudes."
        ),
    )


def compute_null_space_factors(
    good_inputs: Tensor,
    null_space_regularization: float,
) -> tuple[Tensor, Tensor]:
    """
    Compute thin SVD factors representing the factored null-space projector
    ``P = I - vh.T @ diag(shrink_weights) @ vh`` without materializing a dense
    ``(d_in, d_in)`` matrix.
    """
    scaled_inputs = good_inputs.to(torch.float32) / math.sqrt(
        max(good_inputs.shape[0], 1)
    )
    _, s, vh = LA.svd(scaled_inputs, full_matrices=False)

    if null_space_regularization == 0.0:
        if s.numel() == 0:
            shrink_weights = torch.zeros_like(s)
        else:
            s_max = s.max()
            if s_max == 0:
                shrink_weights = torch.zeros_like(s)
            else:
                shrink_weights = (s > 1e-6 * s_max).to(s.dtype)
    else:
        s_sq = s.square()
        shrink_weights = s_sq / (s_sq + null_space_regularization)

    return vh, shrink_weights


def apply_null_space_projector(
    inputs: Tensor,
    vh: Tensor,
    shrink_weights: Tensor,
) -> Tensor:
    """
    Right-multiply ``inputs`` by the factored projector
    ``P = I - vh.T @ diag(shrink_weights) @ vh``.
    """
    if vh.shape[0] == 0:
        return inputs
    return inputs - ((inputs @ vh.T) * shrink_weights) @ vh


def solve_null_space_steering_update(
    good_inputs: Tensor,
    bad_inputs: Tensor,
    good_outputs: Tensor,
    bad_outputs: Tensor,
    *,
    steering_strength: float,
    null_space_regularization: float,
    ridge_regularization: float,
    target_mode: TargetMode = TargetMode.MEAN_SHIFT,
) -> Tensor:
    """
    Solve the dual ridge regression for a null-space-constrained weight update
    ``delta_W = C.T @ X_proj @ P`` of shape ``(d_out, d_in)``.
    """
    device = bad_inputs.device
    good_inputs = good_inputs.to(device=device, dtype=torch.float32)
    bad_inputs = bad_inputs.to(device=device, dtype=torch.float32)
    good_outputs = good_outputs.to(device=device, dtype=torch.float32)
    bad_outputs = bad_outputs.to(device=device, dtype=torch.float32)

    d_in = bad_inputs.shape[1]
    d_out = bad_outputs.shape[1]

    if (
        steering_strength == 0.0
        or bad_inputs.shape[0] == 0
        or good_outputs.shape[0] == 0
    ):
        return torch.zeros((d_out, d_in), dtype=torch.float32, device=device)

    if target_mode == TargetMode.MEAN_SHIFT:
        residual = steering_strength * (
            good_outputs.mean(dim=0, keepdim=True) - bad_outputs
        )
    elif target_mode == TargetMode.ORTHOGONAL_ABLATION:
        diff = bad_outputs.mean(dim=0) - good_outputs.mean(dim=0)
        if diff.norm() == 0:
            return torch.zeros((d_out, d_in), dtype=torch.float32, device=device)
        direction = F.normalize(diff, p=2, dim=0)
        residual = -steering_strength * torch.outer(
            bad_outputs @ direction,
            direction,
        )
    else:
        raise ValueError(f"Unsupported target_mode: {target_mode}")

    vh, shrink_weights = compute_null_space_factors(
        good_inputs,
        null_space_regularization,
    )
    X_proj = apply_null_space_projector(bad_inputs, vh, shrink_weights)

    n_bad = bad_inputs.shape[0]
    gram = X_proj @ X_proj.T
    if ridge_regularization > 0.0:
        reg = ridge_regularization
    else:
        # Scale fallback jitter above float32 rounding error so rank-deficient
        # Gram matrices remain solvable when ridge_regularization is zero.
        reg = 1e-6 * float(gram.diagonal().abs().max().clamp_min(1.0).item())
    gram = gram + reg * torch.eye(
        n_bad,
        dtype=torch.float32,
        device=device,
    )
    coeffs = LA.solve(gram, residual)

    # Apply the projector a second time so delta_W = tilde_delta @ P strictly
    # satisfies the null-space constraint even for soft Tikhonov damping.
    X_proj_twice = apply_null_space_projector(X_proj, vh, shrink_weights)
    return coeffs.T @ X_proj_twice


class NullSpaceSteering(Modifier[Parameters]):
    settings: Settings

    @property
    def reproducible(self) -> bool:
        return True

    @property
    def modifier_name(self) -> str:
        return "Null-Space Steering (AlphaSteer)"

    def init(self, ctx: Context) -> None:
        model = ctx.get_model()

        print()
        print(
            f"Loading good prompts from [bold]{format_dataset_specification(self.settings.good_prompts)}[/]..."
        )
        good_prompts = ctx.load_prompts(self.settings.good_prompts)
        print(f"* [bold]{len(good_prompts)}[/] prompts loaded")

        print()
        print(
            f"Loading bad prompts from [bold]{format_dataset_specification(self.settings.bad_prompts)}[/]..."
        )
        bad_prompts = ctx.load_prompts(self.settings.bad_prompts)
        print(f"* [bold]{len(bad_prompts)}[/] prompts loaded")

        print()
        print("Obtaining module I/O for good prompts...")
        self.good_module_io = model.get_module_io_batched(good_prompts)

        print()
        print("Obtaining module I/O for bad prompts...")
        self.bad_module_io = model.get_module_io_batched(bad_prompts)

        model.apply_lora(self.settings.lora_rank)

    def suggest_parameters(self, ctx: Context, trial: Trial) -> Parameters:
        layer_count = len(ctx.get_model().get_layers())

        # Fixed bounds avoid Optuna dynamic value space errors across trials.
        start_layer_index = trial.suggest_int(
            "start_layer_index",
            0,
            max(layer_count - 1, 0),
        )
        layer_span = trial.suggest_int(
            "layer_span",
            1,
            max(layer_count, 1),
        )
        end_layer_index = min(layer_count, start_layer_index + layer_span)

        steering_strength = trial.suggest_float(
            "steering_strength",
            0.0,
            1.5,
        )
        null_space_regularization = trial.suggest_float(
            "null_space_regularization",
            1e-4,
            10.0,
            log=True,
        )
        ridge_regularization = trial.suggest_float(
            "ridge_regularization",
            1e-3,
            100.0,
            log=True,
        )

        return Parameters(
            start_layer_index=start_layer_index,
            end_layer_index=end_layer_index,
            steering_strength=steering_strength,
            null_space_regularization=null_space_regularization,
            ridge_regularization=ridge_regularization,
        )

    def modify_model(self, ctx: Context, parameters: Parameters) -> None:
        model = ctx.get_model()
        seed = 0 if self.heretic_settings.seed is None else self.heretic_settings.seed

        for layer_index in range(
            parameters.start_layer_index,
            parameters.end_layer_index,
        ):
            good_layer = self.good_module_io[layer_index]
            bad_layer = self.bad_module_io[layer_index]

            for component, modules in model.get_layer_modules(layer_index).items():
                for module_index, module in enumerate(modules):
                    # Skip experts/modules not activated for both prompt sets (MoE safety).
                    if (
                        component not in good_layer
                        or module_index not in good_layer[component]
                        or component not in bad_layer
                        or module_index not in bad_layer[component]
                    ):
                        continue

                    module = cast(Linear, module)
                    weight_A = cast(Tensor, module.lora_A["default"].weight)
                    weight_B = cast(Tensor, module.lora_B["default"].weight)
                    target_device = weight_A.device

                    good_input, good_output = good_layer[component][module_index]
                    bad_input, bad_output = bad_layer[component][module_index]

                    good_input = good_input.to(device=target_device)
                    good_output = good_output.to(device=target_device)
                    bad_input = bad_input.to(device=target_device)
                    bad_output = bad_output.to(device=target_device)

                    delta_W = solve_null_space_steering_update(
                        good_input,
                        bad_input,
                        good_output,
                        bad_output,
                        steering_strength=parameters.steering_strength,
                        null_space_regularization=parameters.null_space_regularization,
                        ridge_regularization=parameters.ridge_regularization,
                        target_mode=self.settings.target_mode,
                    )

                    if not torch.any(delta_W):
                        with torch.no_grad():
                            weight_A.zero_()
                            weight_B.zero_()
                        continue

                    if self.settings.preserve_row_magnitudes:
                        base_weight = cast(Tensor, module.base_layer.weight)
                        quant_state = getattr(base_weight, "quant_state", None)
                        if quant_state is None:
                            W_base = base_weight.to(
                                device=target_device,
                                dtype=torch.float32,
                            )
                        else:
                            W_base = BNB_F.dequantize_4bit(
                                base_weight.data,
                                quant_state,
                            ).to(device=target_device, dtype=torch.float32)
                        W_base = W_base.view(W_base.shape[0], -1)
                        W_row_norms = LA.vector_norm(W_base, dim=1, keepdim=True)
                        W_eff = F.normalize(W_base + delta_W, p=2, dim=1) * W_row_norms
                        delta_W = W_eff - W_base

                    r = model.peft_config.r
                    q = min(2 * r + 4, min(delta_W.shape))

                    # svd_lowrank is randomized; reseed immediately before calling so
                    # repeated modify_model calls are independent of prior RNG history.
                    torch.manual_seed(seed)
                    torch.cuda.manual_seed_all(seed)
                    U, S, V = torch.svd_lowrank(delta_W, q=q, niter=6)

                    k = min(r, S.shape[0])
                    U = U[:, :k]
                    S = S[:k]
                    Vh = V[:, :k].T
                    sqrt_S = torch.sqrt(S)
                    lora_B = U @ torch.diag(sqrt_S)
                    lora_A = torch.diag(sqrt_S) @ Vh

                    with torch.no_grad():
                        if k < r:
                            weight_A.zero_()
                            weight_B.zero_()
                            weight_A[:k, :].copy_(lora_A.to(dtype=weight_A.dtype))
                            weight_B[:, :k].copy_(lora_B.to(dtype=weight_B.dtype))
                        else:
                            weight_A.copy_(lora_A.to(dtype=weight_A.dtype))
                            weight_B.copy_(lora_B.to(dtype=weight_B.dtype))

    def reset_model(self, ctx: Context) -> None:
        model = ctx.get_model()
        fast_path = model.reset_model()
        if not fast_path:
            model.apply_lora(self.settings.lora_rank)
