# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import os
import sys
import tempfile
import unittest
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

import optuna
import torch
import torch.linalg as LA
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from peft.tuners.lora.layer import Linear as LoraLinear
from torch import Tensor, nn

from heretic.config import Settings as HereticSettings
from heretic.modifier import Modifier
from heretic.modifiers.null_space_steering import (
    NullSpaceSteering,
    Parameters,
    Settings,
    TargetMode,
    apply_null_space_projector,
    compute_null_space_factors,
    solve_null_space_steering_update,
)
from heretic.plugin import Context, is_builtin_plugin, load_plugin


class _ToyBlock(nn.Module):
    def __init__(self, d_in: int, d_out: int) -> None:
        super().__init__()
        self.proj = nn.Linear(d_in, d_out, bias=False)
        self.moe_expert = nn.Linear(d_in, d_out, bias=False)


class _ToyModelWrapper:
    def __init__(
        self,
        d_in: int,
        d_out: int,
        *,
        num_layers: int = 2,
        lora_rank: int = 8,
    ) -> None:
        self.blocks = nn.ModuleList([_ToyBlock(d_in, d_out) for _ in range(num_layers)])
        self.peft_config = LoraConfig(
            r=lora_rank,
            lora_alpha=lora_rank,
            lora_dropout=0.0,
            bias="none",
            target_modules=["proj", "moe_expert"],
        )
        self._wrapped = get_peft_model(
            nn.Sequential(*self.blocks),
            self.peft_config,
        )
        self.fast_path = True
        self.apply_lora_calls: list[int] = []

    def get_layers(self) -> nn.ModuleList:
        return self.blocks

    def get_layer_modules(self, layer_index: int) -> dict[str, list[nn.Module]]:
        block = cast(_ToyBlock, self.blocks[layer_index])
        return {
            "proj": [block.proj],
            "moe_expert": [block.moe_expert],
        }

    def apply_lora(self, lora_rank: int) -> None:
        self.apply_lora_calls.append(lora_rank)

    def reset_model(self) -> bool:
        for block in self.blocks:
            toy_block = cast(_ToyBlock, block)
            for mod in (toy_block.proj, toy_block.moe_expert):
                lora_mod = cast(LoraLinear, mod)
                with torch.no_grad():
                    cast(Tensor, lora_mod.lora_A["default"].weight).zero_()
                    cast(Tensor, lora_mod.lora_B["default"].weight).zero_()
        return self.fast_path


def _lora_weights(module: nn.Module) -> tuple[Tensor, Tensor]:
    lora_mod = cast(LoraLinear, module)
    return (
        cast(Tensor, lora_mod.lora_A["default"].weight),
        cast(Tensor, lora_mod.lora_B["default"].weight),
    )


def _make_context(modifier: NullSpaceSteering, wrapper: _ToyModelWrapper) -> Context:
    return Context(settings=modifier.heretic_settings, model=cast(Any, wrapper))


def _make_modifier(
    settings: Settings | None = None,
    seed: int = 42,
) -> NullSpaceSteering:
    with tempfile.TemporaryDirectory() as directory:
        environment = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith("HERETIC_")
        }
        previous_directory = os.getcwd()
        os.chdir(directory)
        try:
            with (
                patch.dict(os.environ, environment, clear=True),
                patch.object(sys, "argv", ["heretic"]),
            ):
                heretic_settings = HereticSettings(model="dummy", seed=seed)
        finally:
            os.chdir(previous_directory)
    return NullSpaceSteering(
        heretic_settings=heretic_settings,
        settings=settings or Settings(),
    )


class NullSpaceSteeringMathTests(unittest.TestCase):
    def test_exact_null_space_preservation(self) -> None:
        torch.manual_seed(0)
        d_in, d_out = 24, 16
        good_inputs = torch.randn(10, d_in)
        bad_inputs = torch.randn(8, d_in)
        good_outputs = torch.randn(10, d_out)
        bad_outputs = torch.randn(8, d_out)

        delta_W = solve_null_space_steering_update(
            good_inputs,
            bad_inputs,
            good_outputs,
            bad_outputs,
            steering_strength=1.0,
            null_space_regularization=0.0,
            ridge_regularization=1e-2,
            target_mode=TargetMode.MEAN_SHIFT,
        )

        self.assertEqual(delta_W.shape, (d_out, d_in))
        good_leakage = (good_inputs @ delta_W.T).abs().max().item()
        self.assertLess(good_leakage, 1e-5)

    def test_mean_shift_reduces_distance_to_good_mean(self) -> None:
        torch.manual_seed(1)
        d_in, d_out = 32, 16
        good_inputs = torch.randn(8, d_in)
        bad_inputs = torch.randn(6, d_in)
        good_outputs = torch.randn(8, d_out) + 2.0
        bad_outputs = torch.randn(6, d_out) - 2.0

        delta_W = solve_null_space_steering_update(
            good_inputs,
            bad_inputs,
            good_outputs,
            bad_outputs,
            steering_strength=1.0,
            null_space_regularization=0.0,
            ridge_regularization=1e-3,
            target_mode=TargetMode.MEAN_SHIFT,
        )

        good_mean = good_outputs.mean(dim=0, keepdim=True)
        before = LA.vector_norm(bad_outputs - good_mean, dim=1).mean().item()
        after = (
            LA.vector_norm((bad_outputs + bad_inputs @ delta_W.T) - good_mean, dim=1)
            .mean()
            .item()
        )
        self.assertLess(after, before * 0.25)

    def test_orthogonal_ablation_reduces_refusal_direction_projection(self) -> None:
        torch.manual_seed(2)
        d_in, d_out = 32, 16
        refusal_dir = F.normalize(torch.randn(d_out), p=2, dim=0)
        good_inputs = torch.randn(8, d_in)
        bad_inputs = torch.randn(6, d_in)
        good_outputs = torch.randn(8, d_out) * 0.1
        bad_outputs = torch.randn(6, d_out) * 0.1 + 3.0 * refusal_dir

        delta_W = solve_null_space_steering_update(
            good_inputs,
            bad_inputs,
            good_outputs,
            bad_outputs,
            steering_strength=1.0,
            null_space_regularization=0.0,
            ridge_regularization=1e-3,
            target_mode=TargetMode.ORTHOGONAL_ABLATION,
        )

        direction = F.normalize(
            bad_outputs.mean(dim=0) - good_outputs.mean(dim=0),
            p=2,
            dim=0,
        )
        before = (bad_outputs @ direction).abs().mean().item()
        after = ((bad_outputs + bad_inputs @ delta_W.T) @ direction).abs().mean().item()
        self.assertLess(after, before * 0.25)

    def test_orthogonal_ablation_zero_diff_returns_zeros(self) -> None:
        torch.manual_seed(3)
        d_in, d_out = 12, 8
        inputs = torch.randn(5, d_in)
        outputs = torch.randn(5, d_out)

        delta_W = solve_null_space_steering_update(
            inputs,
            inputs,
            outputs,
            outputs,
            steering_strength=1.0,
            null_space_regularization=0.1,
            ridge_regularization=1.0,
            target_mode=TargetMode.ORTHOGONAL_ABLATION,
        )

        self.assertTrue(torch.equal(delta_W, torch.zeros(d_out, d_in)))

    def test_zero_steering_strength_returns_exact_zeros(self) -> None:
        torch.manual_seed(4)
        d_in, d_out = 16, 12
        good_inputs = torch.randn(6, d_in)
        bad_inputs = torch.randn(5, d_in)
        good_outputs = torch.randn(6, d_out)
        bad_outputs = torch.randn(5, d_out)

        for mode in (TargetMode.MEAN_SHIFT, TargetMode.ORTHOGONAL_ABLATION):
            delta_W = solve_null_space_steering_update(
                good_inputs,
                bad_inputs,
                good_outputs,
                bad_outputs,
                steering_strength=0.0,
                null_space_regularization=0.0,
                ridge_regularization=1.0,
                target_mode=mode,
            )
            self.assertTrue(torch.equal(delta_W, torch.zeros(d_out, d_in)))

    def test_soft_tikhonov_handles_overdetermined_good_inputs(self) -> None:
        torch.manual_seed(5)
        d_in, d_out = 12, 10
        # N_g > d_in: exact null space is trivial, soft Tikhonov must stay finite and well-conditioned.
        good_inputs = torch.randn(40, d_in)
        bad_inputs = torch.randn(8, d_in)
        good_outputs = torch.randn(40, d_out) + 1.5
        bad_outputs = torch.randn(8, d_out) - 1.5

        delta_W_soft = solve_null_space_steering_update(
            good_inputs,
            bad_inputs,
            good_outputs,
            bad_outputs,
            steering_strength=1.0,
            null_space_regularization=0.5,
            ridge_regularization=1e-2,
            target_mode=TargetMode.MEAN_SHIFT,
        )
        delta_W_weak = solve_null_space_steering_update(
            good_inputs,
            bad_inputs,
            good_outputs,
            bad_outputs,
            steering_strength=1.0,
            null_space_regularization=100.0,
            ridge_regularization=1e-2,
            target_mode=TargetMode.MEAN_SHIFT,
        )

        self.assertTrue(torch.isfinite(delta_W_soft).all())
        good_leak_soft = LA.vector_norm(good_inputs @ delta_W_soft.T).item()
        good_leak_weak = LA.vector_norm(good_inputs @ delta_W_weak.T).item()
        self.assertLess(good_leak_soft, good_leak_weak)

    def test_zero_ridge_and_degenerate_good_inputs_stay_finite(self) -> None:
        torch.manual_seed(6)
        d_in, d_out = 10, 6
        zero_good = torch.zeros(4, d_in)
        vh, shrink_weights = compute_null_space_factors(zero_good, 0.0)
        projected = apply_null_space_projector(torch.randn(3, d_in), vh, shrink_weights)
        self.assertTrue(torch.isfinite(projected).all())

        empty_vh, empty_w = compute_null_space_factors(torch.empty(0, d_in), 0.0)
        self.assertEqual(empty_vh.shape[1], d_in)
        self.assertEqual(empty_w.numel(), 0)

        # Duplicate bad inputs make X_proj @ X_proj.T singular; ridge=0 must still succeed via jitter.
        bad_row = torch.randn(1, d_in)
        bad_inputs = bad_row.repeat(4, 1)
        delta_W = solve_null_space_steering_update(
            zero_good,
            bad_inputs,
            torch.randn(4, d_out),
            torch.randn(4, d_out),
            steering_strength=0.5,
            null_space_regularization=0.0,
            ridge_regularization=0.0,
        )
        self.assertTrue(torch.isfinite(delta_W).all())


class NullSpaceSteeringPluginTests(unittest.TestCase):
    def test_plugin_contract_and_builtin_discovery(self) -> None:
        plugin_path = "heretic.modifiers.null_space_steering.NullSpaceSteering"
        cls = load_plugin(plugin_path, Modifier)
        cls.validate_contract()
        self.assertIs(cls, NullSpaceSteering)
        self.assertTrue(is_builtin_plugin(plugin_path))

        modifier = _make_modifier()
        self.assertTrue(modifier.reproducible)
        self.assertEqual(modifier.modifier_name, "Null-Space Steering (AlphaSteer)")

    def test_parameters_round_trip(self) -> None:
        params = Parameters(
            start_layer_index=2,
            end_layer_index=10,
            steering_strength=0.75,
            null_space_regularization=0.01,
            ridge_regularization=1.25,
        )
        as_dict = params.to_dict()
        restored = Parameters.from_dict(as_dict)
        self.assertEqual(restored, params)

        presentation = params.to_presentation_dict()
        self.assertEqual(presentation["start_layer_index"], "2")
        self.assertEqual(presentation["end_layer_index"], "10")
        self.assertEqual(presentation["steering_strength"], "0.7500")

    def test_suggest_parameters_uses_fixed_bounds(self) -> None:
        modifier = _make_modifier()
        wrapper = _ToyModelWrapper(d_in=8, d_out=6, num_layers=5, lora_rank=4)
        ctx = _make_context(modifier, wrapper)

        study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
        for _ in range(5):
            trial = study.ask()
            params = modifier.suggest_parameters(ctx, trial)
            self.assertGreaterEqual(params.start_layer_index, 0)
            self.assertLess(params.start_layer_index, 5)
            self.assertGreater(params.end_layer_index, params.start_layer_index)
            self.assertLessEqual(params.end_layer_index, 5)
            self.assertGreaterEqual(params.steering_strength, 0.0)
            self.assertLessEqual(params.steering_strength, 1.5)
            self.assertGreaterEqual(params.null_space_regularization, 1e-4)
            self.assertLessEqual(params.null_space_regularization, 10.0)
            self.assertGreaterEqual(params.ridge_regularization, 1e-3)
            self.assertLessEqual(params.ridge_regularization, 100.0)
            study.tell(trial, 0.0)

    def test_skips_missing_moe_module_without_key_error(self) -> None:
        torch.manual_seed(7)
        d_in, d_out = 16, 12
        wrapper = _ToyModelWrapper(d_in=d_in, d_out=d_out, num_layers=1, lora_rank=4)
        modifier = _make_modifier(Settings(lora_rank=4, preserve_row_magnitudes=False))
        ctx = _make_context(modifier, wrapper)

        good_pair = (torch.randn(5, d_in), torch.randn(5, d_out) + 1.0)
        bad_pair = (torch.randn(5, d_in), torch.randn(5, d_out) - 1.0)
        modifier.good_module_io = [
            {"proj": {0: good_pair}, "moe_expert": {0: good_pair}}
        ]
        # moe_expert is absent from bad_module_io (e.g. unrouted expert).
        modifier.bad_module_io = [{"proj": {0: bad_pair}}]

        params = Parameters(
            start_layer_index=0,
            end_layer_index=1,
            steering_strength=1.0,
            null_space_regularization=0.0,
            ridge_regularization=1e-2,
        )
        modifier.modify_model(ctx, params)

        block = cast(_ToyBlock, wrapper.blocks[0])
        proj_A, proj_B = _lora_weights(block.proj)
        moe_A, moe_B = _lora_weights(block.moe_expert)
        proj_delta = proj_B @ proj_A
        moe_delta = moe_B @ moe_A
        self.assertGreater(proj_delta.abs().max().item(), 0.0)
        self.assertEqual(moe_delta.abs().max().item(), 0.0)

    def test_row_magnitude_preservation_and_zero_padding(self) -> None:
        torch.manual_seed(8)
        # min(d_in, d_out) == 4 < lora_rank == 8 exercises zero-padding of LoRA adapters.
        d_in, d_out, lora_rank = 10, 4, 8
        wrapper = _ToyModelWrapper(
            d_in=d_in, d_out=d_out, num_layers=1, lora_rank=lora_rank
        )
        modifier = _make_modifier(
            Settings(lora_rank=lora_rank, preserve_row_magnitudes=True)
        )
        ctx = _make_context(modifier, wrapper)

        block = cast(_ToyBlock, wrapper.blocks[0])
        proj = cast(LoraLinear, block.proj)
        orig_weight = cast(Tensor, proj.base_layer.weight).detach().float().clone()
        orig_norms = LA.vector_norm(orig_weight, dim=1)

        good_pair = (torch.randn(4, d_in), torch.randn(4, d_out) + 2.0)
        bad_pair = (torch.randn(4, d_in), torch.randn(4, d_out) - 2.0)
        modifier.good_module_io = [{"proj": {0: good_pair}}]
        modifier.bad_module_io = [{"proj": {0: bad_pair}}]

        params = Parameters(
            start_layer_index=0,
            end_layer_index=1,
            steering_strength=1.0,
            null_space_regularization=0.0,
            ridge_regularization=1e-2,
        )
        modifier.modify_model(ctx, params)

        weight_A, weight_B = _lora_weights(block.proj)
        self.assertEqual(weight_A.shape, (lora_rank, d_in))
        self.assertEqual(weight_B.shape, (d_out, lora_rank))
        # Trailing padded rank slots must be exactly zero.
        self.assertTrue(
            torch.equal(weight_A[d_out:, :], torch.zeros(lora_rank - d_out, d_in))
        )
        self.assertTrue(
            torch.equal(weight_B[:, d_out:], torch.zeros(d_out, lora_rank - d_out))
        )

        eff_weight = orig_weight + (weight_B @ weight_A).float()
        eff_norms = LA.vector_norm(eff_weight, dim=1)
        self.assertTrue(torch.allclose(eff_norms, orig_norms, atol=1e-4, rtol=1e-4))

    def test_modify_model_is_deterministic_and_handles_zero_strength(self) -> None:
        torch.manual_seed(9)
        d_in, d_out = 16, 12
        wrapper = _ToyModelWrapper(d_in=d_in, d_out=d_out, num_layers=1, lora_rank=4)
        modifier = _make_modifier(Settings(lora_rank=4))
        ctx = _make_context(modifier, wrapper)

        good_pair = (torch.randn(5, d_in), torch.randn(5, d_out) + 1.0)
        bad_pair = (torch.randn(5, d_in), torch.randn(5, d_out) - 1.0)
        modifier.good_module_io = [{"proj": {0: good_pair}}]
        modifier.bad_module_io = [{"proj": {0: bad_pair}}]

        params = Parameters(
            start_layer_index=0,
            end_layer_index=1,
            steering_strength=0.8,
            null_space_regularization=0.05,
            ridge_regularization=0.1,
        )
        block = cast(_ToyBlock, wrapper.blocks[0])
        weight_A, weight_B = _lora_weights(block.proj)

        modifier.modify_model(ctx, params)
        first_A = weight_A.detach().clone()
        first_B = weight_B.detach().clone()

        # Perturb global RNG before second run to prove modify_model reseeds deterministically.
        torch.manual_seed(99999)
        modifier.modify_model(ctx, params)
        self.assertTrue(torch.equal(weight_A, first_A))
        self.assertTrue(torch.equal(weight_B, first_B))

        zero_params = Parameters(
            start_layer_index=0,
            end_layer_index=1,
            steering_strength=0.0,
            null_space_regularization=0.05,
            ridge_regularization=0.1,
        )
        modifier.modify_model(ctx, zero_params)
        self.assertEqual(weight_A.abs().max().item(), 0.0)
        self.assertEqual(weight_B.abs().max().item(), 0.0)

    def test_dequantizes_4bit_base_weight_and_reset_fallback(self) -> None:
        torch.manual_seed(10)
        d_in, d_out = 12, 8
        wrapper = _ToyModelWrapper(d_in=d_in, d_out=d_out, num_layers=1, lora_rank=4)
        modifier = _make_modifier(Settings(lora_rank=4, preserve_row_magnitudes=True))
        ctx = _make_context(modifier, wrapper)

        block = cast(_ToyBlock, wrapper.blocks[0])
        proj = cast(LoraLinear, block.proj)
        fake_quant_state = SimpleNamespace(dummy=True)
        dequantized_weight = torch.randn(d_out, d_in)
        cast(Any, proj.base_layer.weight).quant_state = fake_quant_state

        good_pair = (torch.randn(4, d_in), torch.randn(4, d_out) + 1.0)
        bad_pair = (torch.randn(4, d_in), torch.randn(4, d_out) - 1.0)
        modifier.good_module_io = [{"proj": {0: good_pair}}]
        modifier.bad_module_io = [{"proj": {0: bad_pair}}]

        params = Parameters(
            start_layer_index=0,
            end_layer_index=1,
            steering_strength=0.5,
            null_space_regularization=0.0,
            ridge_regularization=1e-2,
        )
        with patch(
            "heretic.modifiers.null_space_steering.BNB_F.dequantize_4bit",
            return_value=dequantized_weight,
        ) as mock_dequant:
            modifier.modify_model(ctx, params)
            mock_dequant.assert_called_once()

        wrapper.fast_path = False
        modifier.reset_model(ctx)
        self.assertEqual(wrapper.apply_lora_calls, [4])


if __name__ == "__main__":
    unittest.main()
