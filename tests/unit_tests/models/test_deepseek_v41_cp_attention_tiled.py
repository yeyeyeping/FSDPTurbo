"""CP attention query tiling must preserve the eager output and gradients."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from fsdp_turbo.models.deepseek.deepseek_v41 import context_parallel
from fsdp_turbo.models.deepseek.deepseek_v41.layers import apply_rotary_emb
from fsdp_turbo.ops.registry import set_ops_backend_config
from fsdp_turbo.ops.sparse_flash_mla import indexed_sparse_attention
from fsdp_turbo.ops.sparse_flash_mla.sparse_flash_mla_eager import _indexed_sparse_attention
from fsdp_turbo.utils.env import env_flag


@pytest.mark.parametrize("tile_size", [0, 3, 4, 32])
def test_tiled_attention_matches_eager_forward_and_backward(monkeypatch, tile_size):
    if tile_size == 0:
        monkeypatch.setattr(context_parallel, "checkpoint", lambda *a, **kw: pytest.fail("unnecessary checkpoint"))
    torch.manual_seed(7)
    query = torch.randn(2, 9, 3, requires_grad=True)
    key_value = torch.randn(2, 13, 4, requires_grad=True)
    indices = (torch.arange(4, 13)[:, None] + torch.arange(-4, 1)).expand(2, -1, -1).clone().int()
    indices[:, :, -1] = -1
    indices[:, 2, 1] = indices[:, 2, 0]  # Repeated KV rows must accumulate gradients.
    freqs = torch.polar(torch.ones(9, 1), torch.arange(9).float().unsqueeze(-1) * 0.1)

    class Attention(nn.Module):
        def __init__(self):
            super().__init__()
            self.attn_sink = nn.Parameter(torch.randn(4))
            self.wq_b = nn.Linear(3, 16, bias=False)
            self.n_local_heads = 4
            self.head_dim = 4
            self.wo_a = nn.Linear(8, 6, bias=False)
            self.wo_b = nn.Linear(6, 5)
            self.n_local_groups = 2
            self.o_lora_rank = 3
            self.rope_head_dim = 2
            self.softmax_scale = 0.2
            self.compress_ratio = 0
            self.window_size = 5

    attention = Attention()
    attention.query_tile_size = tile_size
    upstream = torch.randn(2, 9, 5)
    projected_lengths = []
    hook = attention.wq_b.register_forward_hook(
        lambda module, inputs, output: projected_lengths.append(inputs[0].shape[1])
    )

    tiled = context_parallel._tiled_indexed_attention(attention, query, key_value, indices, freqs, shard_start=4)
    tiled_grads = torch.autograd.grad(tiled, (query, key_value, *attention.parameters()), upstream)
    hook.remove()
    if tile_size:
        assert projected_lengths and max(projected_lengths) <= tile_size
    else:
        assert projected_lengths == [query.shape[1]]

    reference_query = query.detach().requires_grad_()
    reference_kv = key_value.detach().requires_grad_()
    reference_attention = Attention()
    reference_attention.load_state_dict(attention.state_dict())
    full_query = reference_attention.wq_b(reference_query).unflatten(-1, (4, 4))
    apply_rotary_emb(full_query[..., -reference_attention.rope_head_dim :], freqs)
    eager = indexed_sparse_attention(
        full_query, reference_kv, reference_attention.attn_sink, indices, reference_attention.softmax_scale
    ).clone()
    apply_rotary_emb(eager[..., -reference_attention.rope_head_dim :], freqs, True)
    eager = eager.reshape(2, 9, reference_attention.n_local_groups, -1)
    weight = reference_attention.wo_a.weight.view(
        reference_attention.n_local_groups, reference_attention.o_lora_rank, -1
    )
    eager = reference_attention.wo_b(torch.einsum("bsgd,grd->bsgr", eager, weight).flatten(2))
    eager_grads = torch.autograd.grad(
        eager, (reference_query, reference_kv, *reference_attention.parameters()), upstream
    )

    torch.testing.assert_close(tiled, eager)
    for actual, expected in zip(tiled_grads, eager_grads, strict=True):
        torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize(
    ("rank", "tile_size", "batch", "ratio", "index_width"),
    [
        pytest.param(0, 3, 1, 4, 4, id="before-first-compressed-key"),
        pytest.param(1, 3, 1, 0, 4, id="window-halo-across-tiles"),
        pytest.param(1, 3, 1, 4, 512, id="compressed-offset-top512"),
        pytest.param(1, 0, 2, 4, 4, id="batched-compressed-untiled"),
        pytest.param(0, 0, 2, 0, 4, id="batched-window-untiled"),
    ],
)
def test_cp_flash_query_tiles_keep_global_positions_and_gradients(
    monkeypatch, rank, tile_size, batch, ratio, index_width
):
    """Inspect the kernel contract on replay, including a tile preceding the first compressed key."""
    torch.manual_seed(11)
    length, total, window = 8, 16, 3
    start = rank * length
    attention = SimpleNamespace(
        query_tile_size=tile_size,
        compress_ratio=ratio,
        window_size=window,
        wq_b=nn.Linear(3, 16),
        wo_a=nn.Linear(8, 6, bias=False),
        wo_b=nn.Linear(6, 5),
        attn_sink=torch.randn(4, requires_grad=True),
        n_local_heads=4,
        head_dim=4,
        n_local_groups=2,
        o_lora_rank=3,
        rope_head_dim=2,
        softmax_scale=0.5,
    )
    query = torch.randn(batch, length, 3, requires_grad=True)
    kv = torch.randn(batch, total, 4, requires_grad=True)
    compressed = torch.randn(batch, total // ratio, 4, requires_grad=True) if ratio else None
    freqs = torch.polar(torch.ones(length, 1), torch.arange(start, start + length).float()[:, None] * 0.1)
    rows = torch.arange(start, start + length).view(1, -1, 1)
    raw_indices = rows + torch.arange(1 - window, 1)
    raw_indices = raw_indices.clamp_min(-1).expand(batch, -1, -1).int()
    keys = torch.arange(index_width).expand(batch, length, -1)
    topk = torch.where(keys < (rows + 1) // ratio, keys + total, -1).sort().values.int() if ratio else None
    inputs = (query, kv, attention.attn_sink, attention.wq_b.weight, attention.wo_b.weight)
    if ratio:
        inputs += (compressed,)
    raw_lengths = []

    def check_tile(q, raw_prefix, sinks, indices, scale, **kwargs):
        expected_end = int(indices[0, -1, -1]) + 1
        assert kwargs["window_size"] == window
        # On the window-only path indices are relative to the cropped KV.
        raw_lengths.append(raw_prefix.size(1))
        assert raw_prefix.size(1) == expected_end
        assert raw_prefix.stride(0) == expected_end * raw_prefix.size(-1)
        cmp_prefix, selected = kwargs["compressed_key_value"], kwargs["compressed_topk_indices"]
        if not ratio or expected_end < ratio:
            assert cmp_prefix is selected is None
        else:
            assert cmp_prefix.size(1) == expected_end // ratio
            assert cmp_prefix.stride(0) == cmp_prefix.size(1) * cmp_prefix.size(-1)
            assert ((selected < cmp_prefix.size(1)) & (selected >= -1)).all()
            assert not ((selected < 0).cummax(-1).values & (selected >= 0)).any()
        return indexed_sparse_attention(q, raw_prefix, sinks, indices, scale, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(context_parallel, "indexed_sparse_attention", check_tile)
        if not ratio and tile_size:
            checkpoint = context_parallel.checkpoint
            shard_views = []

            def check_checkpoint(fn, latent, window_ids, rotary, raw_kv, *args, **kwargs):
                assert raw_kv.size(1) == length + min(start, window - 1)
                if shard_views:
                    assert raw_kv is shard_views[0]
                else:
                    shard_views.append(raw_kv)
                return checkpoint(fn, latent, window_ids, rotary, raw_kv, *args, **kwargs)

            patch.setattr(context_parallel, "checkpoint", check_checkpoint)
        actual = context_parallel._tiled_indexed_attention(
            attention, query, kv, raw_indices, freqs, shard_start=start, compress_kv=compressed, topk_idxs=topk
        )
        tile = tile_size or length
        assert raw_lengths == [
            start + min(offset + tile, length) - (0 if ratio else max(0, start + offset - window + 1))
            for offset in range(0, length, tile)
        ]
        grad_output = torch.randn_like(actual)
        actual_grads = torch.autograd.grad(actual, inputs, grad_output)
    attention.query_tile_size = 0
    projected = attention.wq_b(query).unflatten(-1, (attention.n_local_heads, attention.head_dim))
    apply_rotary_emb(projected[..., -attention.rope_head_dim :], freqs)
    expected = indexed_sparse_attention(
        projected,
        torch.cat((kv, compressed), dim=1) if ratio else kv,
        attention.attn_sink,
        torch.cat((raw_indices, topk), dim=-1) if ratio else raw_indices,
        attention.softmax_scale,
    )
    expected = expected.clone()
    apply_rotary_emb(expected[..., -attention.rope_head_dim :], freqs, True)
    expected = expected.reshape(batch, length, attention.n_local_groups, -1)
    weight = attention.wo_a.weight.view(attention.n_local_groups, attention.o_lora_rank, -1)
    expected = attention.wo_b(torch.einsum("bsgd,grd->bsgr", expected, weight).flatten(2))
    torch.testing.assert_close(actual, expected)
    for got, want in zip(actual_grads, torch.autograd.grad(expected, inputs, grad_output), strict=True):
        torch.testing.assert_close(got, want)


@pytest.mark.skipif(not env_flag("RUN_NPU_TESTS"), reason="requires Ascend and SparseFlashMla forward/backward")
@pytest.mark.parametrize(("ratio", "full_topk"), [(0, False), (1, False), (2, False), (1, True), (2, True)])
def test_bsnd_cp_flash_npu_window_and_gradients(ratio, full_topk):
    """Compare actual BSND kernels to explicit global indices on two tiles of CP rank 1."""
    device = torch.accelerator.current_accelerator()
    assert device is not None and device.type == "npu"
    set_ops_backend_config({"sparse_flash_mla": "ascendc"})
    torch.manual_seed(7)
    total, tile, heads, dim, window = 4096, 32, 64, 512, 128
    kv = torch.randn(1, total, dim, device=device, dtype=torch.bfloat16, requires_grad=True)
    compressed = torch.randn_like(kv[:, : total // ratio], requires_grad=True) if ratio else None
    sinks = torch.randn(heads, device=device, requires_grad=True)
    attention = SimpleNamespace(compress_ratio=ratio, window_size=window, attn_sink=sinks, softmax_scale=dim**-0.5)
    for start in (total // 2, total // 2 + tile):
        end = start + tile
        q = torch.randn(1, tile, heads, dim, device=device, dtype=kv.dtype, requires_grad=True)
        rows = torch.arange(start, end, device=device)[:, None]
        window_ids = (rows + torch.arange(1 - window, 1, device=device)).unsqueeze(0).int()
        topk = None
        ref_kv, ref_ids = kv, window_ids
        inputs = (q, kv, sinks)
        if ratio:
            # Include a key from the start of the sequence and the newest visible compressed key.
            latest = (rows + 1) // ratio - 1
            selected = torch.cat((torch.full_like(rows, -1), torch.full_like(rows, total), total + latest), dim=-1)
            if full_topk:
                selected = (torch.arange(512, device=device) + total).expand(tile, -1)
            topk = selected.unsqueeze(0).int()
            ref_kv, ref_ids = torch.cat((kv, compressed), dim=1), torch.cat((window_ids, topk), dim=-1)
            inputs += (compressed,)
        actual = context_parallel._bsnd_cp_flash_attention(attention, q, kv, window_ids, compressed, topk, end)
        expected = _indexed_sparse_attention(q, ref_kv, sinks, ref_ids, attention.softmax_scale)
        grad_output = torch.randn_like(actual)
        actual_grads = torch.autograd.grad(actual, inputs, grad_output)
        reference_grads = torch.autograd.grad(expected, inputs, grad_output)
        torch.testing.assert_close(actual.float(), expected.float(), atol=0.008, rtol=0.04)
        for got, want in zip(actual_grads, reference_grads, strict=True):
            torch.testing.assert_close(got.float(), want.float(), atol=0.04, rtol=0.05)
