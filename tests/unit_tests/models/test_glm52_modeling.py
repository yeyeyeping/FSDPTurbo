# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""Unit tests for the GLM-5.2 (glm_moe_dsa) FSDPTurbo modeling adapter."""

import os
import unittest

import torch
from transformers.masking_utils import create_causal_mask

from fsdp_turbo.models.glm.glm52 import (
    Glm52Attention,
    Glm52ForCausalLM,
    pop_indexer_loss_mean,
    restore_glm52_fp32_modules,
)
from tests.unit_tests.fake_parallel_state import (
    FakeParallelState,
    clear_parallel_state,
    inject_parallel_state,
)
from tests.unit_tests.models.glm52_test_utils import (
    build_config,
    build_inputs,
    example_fsdp_plan,
    force_cpu_ops,
)

# These tests run on CPU: force the operator registry to pick the torch
# implementations even when torch_npu is importable on the host.
force_cpu_ops()


class TestGlm52ForCausalLM(unittest.TestCase):
    def _train_forward_backward(self, **config_overrides):
        torch.manual_seed(42)
        model = Glm52ForCausalLM(build_config(**config_overrides))
        model.train()
        input_ids, attention_mask, labels = build_inputs()
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        outputs.loss.backward()
        return model, outputs

    def test_eager_reference_path(self):
        model, outputs = self._train_forward_backward()
        self.assertTrue(torch.isfinite(outputs.loss))
        self.assertIsNotNone(outputs.logits)
        without_grad = [
            name
            for name, parameter in model.named_parameters()
            if parameter.grad is None or parameter.grad.abs().sum() == 0
        ]
        # Exactly the indexer projections stay outside the graph on the
        # reference path (5 parameters per full-indexer layer, layers 0 and 2).
        self.assertEqual(len(without_grad), 10)
        for name in without_grad:
            self.assertIn("indexer", name)

    def test_absorbed_path_matches_eager_reference(self):
        _, eager_outputs = self._train_forward_backward()
        _, absorbed_outputs = self._train_forward_backward(use_sparse_flash_attn=True, indexer_loss_coeff=0.1)
        torch.testing.assert_close(eager_outputs.logits, absorbed_outputs.logits, rtol=1e-3, atol=1e-3)

    def test_indexer_kl_loss_trained_and_tracked(self):
        model, _ = self._train_forward_backward(use_sparse_flash_attn=True, indexer_loss_coeff=0.1)
        indexer_loss = pop_indexer_loss_mean()
        self.assertIsNotNone(indexer_loss)
        self.assertGreater(indexer_loss, 0.0)
        self.assertIsNone(pop_indexer_loss_mean(), "the tracker must reset on pop")
        for layer in model.model.layers:
            if layer.self_attn.indexer is not None:
                weight = layer.self_attn.indexer.weights_proj.weight
                self.assertIsNotNone(weight.grad)
                self.assertGreater(weight.grad.abs().sum(), 0)

    def test_chunk_loss_matches_full_cross_entropy(self):
        model, outputs = self._train_forward_backward(
            use_sparse_flash_attn=True, enable_chunk_loss=True, chunk_loss_size=5
        )
        self.assertIsNone(outputs.logits)
        input_ids, attention_mask, labels = build_inputs()
        with torch.no_grad():
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        reference = torch.nn.functional.cross_entropy(
            logits[:, :-1, :].float().reshape(-1, logits.shape[-1]),
            labels[:, 1:].reshape(-1),
            ignore_index=-100,
        )
        torch.testing.assert_close(outputs.loss, reference, rtol=1e-4, atol=1e-5)


class TestGlm52StockParity(unittest.TestCase):
    """The adapter with every knob off must reproduce stock transformers exactly."""

    def _build_stock_model(self):
        from transformers.models.glm_moe_dsa.modeling_glm_moe_dsa import GlmMoeDsaForCausalLM

        torch.manual_seed(7)
        stock = GlmMoeDsaForCausalLM(build_config())
        stock.eval()
        return stock

    def _build_ours(self, stock, **config_overrides):
        torch.manual_seed(7)
        ours = Glm52ForCausalLM(build_config(**config_overrides))
        ours.load_state_dict(stock.state_dict())
        ours.eval()
        return ours

    def test_forward_matches_stock_model(self):
        stock = self._build_stock_model()
        ours = self._build_ours(stock)
        input_ids, attention_mask, labels = build_inputs()
        with torch.no_grad():
            stock_outputs = stock(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            ours_outputs = ours(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        torch.testing.assert_close(ours_outputs.logits, stock_outputs.logits, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(ours_outputs.loss, stock_outputs.loss, rtol=1e-5, atol=1e-5)

    def test_greedy_generate_matches_stock_model(self):
        stock = self._build_stock_model()
        ours = self._build_ours(stock)
        # The fused path exercises the absorbed prefill and the cached eager decode.
        ours_fused = self._build_ours(stock, use_sparse_flash_attn=True, use_grouped_expert_matmul=True)
        input_ids, attention_mask, _ = build_inputs()
        prompt, prompt_mask = input_ids[:, :8], attention_mask[:, :8]
        generate_kwargs = dict(max_new_tokens=8, do_sample=False)
        with torch.no_grad():
            stock_ids = stock.generate(input_ids=prompt, attention_mask=prompt_mask, **generate_kwargs)
            ours_ids = ours.generate(input_ids=prompt, attention_mask=prompt_mask, **generate_kwargs)
            fused_ids = ours_fused.generate(input_ids=prompt, attention_mask=prompt_mask, **generate_kwargs)
        self.assertTrue(torch.equal(ours_ids, stock_ids))
        self.assertTrue(torch.equal(fused_ids, stock_ids))


class TestGlm52Helpers(unittest.TestCase):
    def test_restore_glm52_fp32_modules(self):
        model = Glm52ForCausalLM(build_config())
        for parameter in model.parameters():
            parameter.data = parameter.data.to(torch.bfloat16)
        for buffer in model.buffers():
            buffer.data = buffer.data.to(torch.bfloat16)
        restore_glm52_fp32_modules(model)
        for layer in model.model.layers:
            # The indexer projection follows the model dtype (bf16 training
            # keeps it bf16 — HF `_keep_in_fp32_modules` only applies to fp16).
            if layer.self_attn.indexer is not None:
                self.assertEqual(layer.self_attn.indexer.weights_proj.weight.dtype, torch.bfloat16)
            if hasattr(layer.mlp, "gate"):
                self.assertEqual(layer.mlp.gate.e_score_correction_bias.dtype, torch.float32)


class TestGlm52ContextParallelMasks(unittest.TestCase):
    """The CP mask builders must reproduce the full-sequence eager masks."""

    def _build_attention(self):
        torch.manual_seed(11)
        attention = Glm52Attention(build_config(), 0)
        attention.eval()
        return attention

    def test_cp_attention_mask_equals_full_sequence_mask(self):
        attention = self._build_attention()
        batch_size, sequence_length = 2, 16
        positions = torch.arange(sequence_length).unsqueeze(0).expand(batch_size, -1)
        padding = torch.ones(batch_size, sequence_length, dtype=torch.long)
        padding[1, 12:] = 0
        topk_indices = (
            torch.stack([torch.randperm(sequence_length)[:6] for _ in range(batch_size * sequence_length)])
            .view(batch_size, sequence_length, 6)
            .to(torch.int32)
        )
        # Clamp selections to the causal past so both paths share valid inputs.
        causal_limit = positions.unsqueeze(-1).expand(-1, -1, 6)
        topk_indices = torch.minimum(topk_indices, causal_limit.to(torch.int32))

        full_mask = create_causal_mask(
            config=build_config(),
            inputs_embeds=torch.zeros(batch_size, sequence_length, 64),
            attention_mask=padding,
            past_key_values=None,
            position_ids=positions,
        )
        eager_mask = attention._topk_attention_mask(
            topk_indices,
            torch.float32,
            sequence_length,
            base_mask=full_mask,
            query_positions=positions,
        )
        cp_mask = attention._topk_attention_mask(
            topk_indices,
            torch.float32,
            sequence_length,
            query_positions=positions,
            padding=padding,
        )
        dtype_min = torch.finfo(torch.float32).min
        self.assertEqual(tuple(cp_mask.shape), (batch_size, 1, sequence_length, sequence_length))
        self.assertTrue(torch.equal(eager_mask == dtype_min, cp_mask == dtype_min))
        self.assertTrue(torch.equal(eager_mask == 0.0, cp_mask == 0.0))


class TestGlm52FsdpWrap(unittest.TestCase):
    """FSDP2 wrapping must not change greedy generation on a single-rank gloo mesh."""

    def test_generate_after_fsdp_wrap(self):
        import torch.distributed as dist

        if not dist.is_available():
            self.skipTest("torch.distributed unavailable")

        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29532")
        dist.init_process_group(backend="gloo", rank=0, world_size=1)
        try:
            inject_parallel_state(FakeParallelState())
            try:
                from torch.distributed.device_mesh import DeviceMesh

                from fsdp_turbo.distributed.fully_shard_parallel.fully_shard_parallel import (
                    fully_shard_parallel_modules,
                )

                fsdp_plan = example_fsdp_plan()

                torch.manual_seed(42)
                model = Glm52ForCausalLM(build_config(use_sparse_flash_attn=True, use_grouped_expert_matmul=True))
                model.eval()
                input_ids, attention_mask, _ = build_inputs()
                prompt, prompt_mask = input_ids[:, :8], attention_mask[:, :8]
                generate_kwargs = dict(max_new_tokens=8, do_sample=False)
                with torch.no_grad():
                    unwrapped_ids = model.generate(input_ids=prompt, attention_mask=prompt_mask, **generate_kwargs)
                    model = fully_shard_parallel_modules(model, DeviceMesh("cpu", [0]), fsdp_plan)
                    wrapped_ids = model.generate(input_ids=prompt, attention_mask=prompt_mask, **generate_kwargs)
                self.assertTrue(torch.equal(wrapped_ids, unwrapped_ids))
            finally:
                clear_parallel_state()
        finally:
            dist.destroy_process_group()


if __name__ == "__main__":
    unittest.main()
