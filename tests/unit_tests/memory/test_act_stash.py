import copy
from unittest.mock import Mock

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from fsdp_turbo import fsdp_turbo as turbo_module
from fsdp_turbo.fsdp_turbo_config import load_config_from_yaml
from fsdp_turbo.memory.act_stash.act_stash import (
    ActStashHooks,
    _stashable,
    apply_act_stash_modules,
    get_act_stash_modules,
)
from fsdp_turbo.memory.swap.slab_arena import SlabArena
from fsdp_turbo.memory.swap.swap_core import SwapCache, SwapHandle
from fsdp_turbo.utils.device import get_accelerator_name


pytestmark = pytest.mark.skipif(
    torch.accelerator.current_accelerator() is None,
    reason="swap requires a usable device (fast fail on CPU-only hosts)",
)


def _get_device():
    return torch.device(get_accelerator_name())


def _skip_if_cpu():
    if _get_device().type == 'cpu':
        pytest.skip("act stash requires cuda/npu tensors")


def _make_cache(*args, **kwargs):
    """SwapCache with a default on-demand arena; pass cpu_arena to override."""
    kwargs.setdefault("cpu_arena", SlabArena.on_demand())
    return SwapCache(*args, **kwargs)


def _make_evicting_cache(**kwargs):
    """capacity=1B (soft limit defaults to 0): every put is evicted to DDR
    immediately — the pop path must read back from DDR.
    """
    kwargs.setdefault("capacity_bytes", 1)
    return _make_cache(**kwargs)


class TinyModel(torch.nn.Module):
    def __init__(self, depth=2, width=64):
        super().__init__()
        self.layers = torch.nn.ModuleList([torch.nn.Linear(width, width) for _ in range(depth)])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


def _run_fwd_bwd(model, x):
    model.zero_grad(set_to_none=True)
    if x.requires_grad:
        x.grad = None
    model(x).sum().backward()


def _grads_of(model, x):
    grads = [p.grad.clone() for p in model.parameters()]
    if x.requires_grad:
        grads.append(x.grad.clone())
    return grads


class TestStashable:
    """Eligibility predicate: device tensor worth moving, nothing else"""

    def test_device_tensor_is_stashable(self):
        _skip_if_cpu()
        assert _stashable(torch.randn(4, 4, device=_get_device())) is True

    def test_cpu_tensor_passes_through(self):
        assert _stashable(torch.randn(4, 4)) is False

    def test_parameter_and_its_view_are_skipped(self):
        _skip_if_cpu()
        param = torch.nn.Parameter(torch.randn(4, 4, device=_get_device()))
        assert _stashable(param) is False
        assert _stashable(param.t()) is False  # view: _base is the Parameter

    def test_empty_storage_is_skipped(self):
        _skip_if_cpu()
        assert _stashable(torch.empty(0, device=_get_device())) is False

    def test_sparse_tensor_passes_through(self):
        _skip_if_cpu()
        # non-strided layouts have no flat storage; storage() would raise
        sparse = torch.sparse_coo_tensor([[0]], [1.0], (4,), device=_get_device())
        assert _stashable(sparse) is False


class TestPackUnpack:
    """Token discipline of the hooks: handle token vs pass-through token"""

    def test_device_tensor_roundtrip_bitwise(self):
        _skip_if_cpu()
        cache = _make_evicting_cache()  # forced real D2H + H2D
        hooks = ActStashHooks(cache)
        x = torch.randn(64, 64, dtype=torch.bfloat16, device=_get_device())
        x_copy = x.clone()

        token = hooks._pack(x)
        assert isinstance(token.handle, SwapHandle)
        del x  # drop the last strong ref so eviction frees HBM for real
        out = hooks._unpack(token)
        assert torch.equal(out, x_copy)  # D2H/H2D copies are byte-exact

    def test_ineligible_tensor_is_its_own_token(self):
        cache = _make_evicting_cache()
        hooks = ActStashHooks(cache)
        cpu_t = torch.randn(4, 4)
        token = hooks._pack(cpu_t)
        assert token.data_ptr() == cpu_t.data_ptr()
        assert torch.equal(token, cpu_t)
        assert hooks._unpack(token) is token
        assert cache._iter_stats['put_cnt'] == 0

    def test_unpack_missing_token_raises(self):
        _skip_if_cpu()
        cache = _make_evicting_cache()
        hooks = ActStashHooks(cache)
        token = hooks._pack(torch.randn(4, 4, device=_get_device()))
        cache.pop(token.handle)  # consume it; the handle leaves the storage
        with pytest.raises(RuntimeError, match="cleared before restoration"):
            hooks._unpack(token)


class TestForwardBackward:
    """Install point: put on (grad-enabled) forward, pop on backward;
    gradients bitwise-identical to the no-hooks reference
    """

    def _make_pair(self, depth=2):
        device = _get_device()
        torch.manual_seed(42)
        model = TinyModel(depth=depth).to(device)
        reference = copy.deepcopy(model)
        return model, reference

    def test_grads_bitwise_with_forced_eviction(self):
        _skip_if_cpu()
        model, reference = self._make_pair()
        cache = _make_evicting_cache()
        apply_act_stash_modules(model, ["layers.{*}"], cache)

        x = torch.randn(8, 64, device=_get_device(), requires_grad=True)
        _run_fwd_bwd(model, x)
        _run_fwd_bwd(reference, x)

        for g, g_ref in zip(_grads_of(model, x), _grads_of(reference, x)):
            assert torch.equal(g, g_ref)

    def test_put_on_forward_pop_on_backward(self):
        _skip_if_cpu()
        model, _ = self._make_pair()
        cache = _make_evicting_cache()
        apply_act_stash_modules(model, ["layers.{*}"], cache)

        # eval / no-grad forward: no autograd graph, the hooks never fire
        with torch.no_grad():
            model(torch.randn(8, 64, device=_get_device()))
        assert cache._iter_stats['put_cnt'] == 0

        x = torch.randn(8, 64, device=_get_device(), requires_grad=True)
        model(x).sum().backward()
        # each Linear saves exactly one stashable tensor (its input; the
        # weight/bias Parameters are filtered) and unpacks it once
        assert cache._iter_stats['put_cnt'] == 2
        assert cache._iter_stats['pop_cnt'] == 2

    def test_no_match_raises(self):
        _skip_if_cpu()
        model, _ = self._make_pair()
        with pytest.raises(RuntimeError, match="No module named"):
            get_act_stash_modules(model, ["nonexistent.{*}"])


class TestCheckpointJurisdiction:
    """Stash hooks outside a non-reentrant checkpoint (the production wiring
    order): coverage = checkpoint boundary inputs only; internal saved tensors
    belong to the checkpoint frame hooks; kwargs tensors are a blind spot
    """

    def _run(self, x, extra_kwargs=None, with_hooks=True):
        cache = _make_evicting_cache()
        torch.manual_seed(42)
        layer = torch.nn.Linear(64, 64).to(x.device)

        def fn(inp, pos=None):
            out = layer(inp)
            return out if pos is None else out + pos

        kwargs = extra_kwargs or {}
        if with_hooks:
            with ActStashHooks(cache):
                y = checkpoint(fn, x, use_reentrant=False, **kwargs)
        else:
            y = checkpoint(fn, x, use_reentrant=False, **kwargs)
        y.sum().backward()
        return layer, cache

    def test_coverage_is_boundary_inputs_only(self):
        _skip_if_cpu()
        device = _get_device()
        x = torch.randn(8, 64, device=device, requires_grad=True)
        x_ref = x.detach().clone().requires_grad_()

        layer, cache = self._run(x)
        # Exactly one put: the boundary input x. The checkpoint frame's
        # inner hooks handle tensors saved inside the checkpoint.
        assert cache._iter_stats['put_cnt'] == 1
        assert cache._iter_stats['pop_cnt'] == 1

        layer_ref, _ = self._run(x_ref, with_hooks=False)
        assert torch.equal(x.grad, x_ref.grad)
        assert torch.equal(layer.weight.grad, layer_ref.weight.grad)

    def test_kwargs_tensors_never_packed(self):
        _skip_if_cpu()
        device = _get_device()
        x = torch.randn(8, 64, device=device, requires_grad=True)
        pos = torch.randn(64, device=device)
        _, cache = self._run(x, extra_kwargs={"pos": pos})
        # documented blind spot: tensors inside kwargs stay outside the hooks
        assert cache._iter_stats['put_cnt'] == 1


@pytest.mark.parametrize("op_replay", [False, True])
def test_configured_swap_core_offloads_checkpoint_inputs(tmp_path, monkeypatch, op_replay):
    _skip_if_cpu()

    class Layer(torch.nn.Module):
        def forward(self, value, *, scale):
            return (value * scale).square()

    config_path = tmp_path / "config.yaml"
    yaml_text = """memory:
  recompute: true
  recompute_plan:
    apply_modules: ['']
    flatten_inputs: true
    swap_inputs: true
  swap_plan:
    capacity_mb: 0
    cpu_arena_slab_size_mb: null
"""
    if op_replay:
        yaml_text += """  op_replay_scopes:
    - apply_modules: ['']
      cache_ops: [aten.mul.Tensor]
      save_rng: false
"""
    config_path.write_text(yaml_text, encoding="utf-8")

    parallel_state = Mock()
    parallel_state.get_cp_group_size.return_value = 1
    parallel_state.get_kvallgather_group_size.return_value = 1
    monkeypatch.setattr(turbo_module, "init_parallel_state", lambda config: parallel_state)
    monkeypatch.setattr(turbo_module, "fully_shard_parallel_modules", lambda model, *_: model)
    model = turbo_module.FSDPTurbo(load_config_from_yaml(config_path), Layer())

    value = torch.randn(8, 64, device=_get_device(), requires_grad=True)
    scale = torch.randn_like(value)
    reference_value = value.detach().clone().requires_grad_()
    output = model(value, scale=scale)
    reference_output = Layer()(reference_value, scale=scale)
    output.sum().backward()
    reference_output.sum().backward()
    torch.testing.assert_close(output, reference_output)
    torch.testing.assert_close(value.grad, reference_value.grad)

    cache = model.swap_manager.get_cache("act_stash")
    model.swap_manager.step_end()
    expected_count = 3 if op_replay else 2
    assert cache.stats["put_cnt"] == expected_count
    assert cache.stats["ddr_load"] == expected_count


class TestPrefetchArmsOnReversePops:
    """Tenant self-driven prefetch: the backward pop order (reverse of the
    forward put order) is learned in the first iteration; the second
    iteration's pops trigger chain prefetch, and prefetched tensors hit
    """

    def test_second_iteration_prefetch(self):
        _skip_if_cpu()
        device = _get_device()
        torch.manual_seed(42)
        model = TinyModel(depth=3).to(device)
        # capacity is a hard cap: 4096B < 3x2048B total, so the oldest put's
        # D2H is waited out during forward (DDR_ONLY), while the remaining
        # budget admits one in-flight prefetch in the second iteration
        cache = _make_cache(capacity_bytes=4096)
        cache.enable_prefetch = True
        apply_act_stash_modules(model, ["layers.{*}"], cache)

        x = torch.randn(8, 64, device=device, requires_grad=True)
        _run_fwd_bwd(model, x)  # iteration 1: learns the pop order
        cache.clear()  # step boundary (SwapManager.step_end)
        _run_fwd_bwd(model, x)  # iteration 2: prefetch armed

        stats = cache._iter_stats
        assert stats['prefetch_issued'] == 1
        assert stats['hbm_hit'] >= 1  # the prefetched tensor is consumed from HBM

    def test_zero_capacity_hard_cap_blocks_prefetch(self):
        _skip_if_cpu()
        device = _get_device()
        torch.manual_seed(42)
        model = TinyModel(depth=2).to(device)
        # capacity>=0 is a hard cap: 0 is zero budget, so prefetch admission
        # is refused for every handle; pops still swap in on demand (ddr_load)
        cache = _make_cache(capacity_bytes=0)
        cache.enable_prefetch = True
        apply_act_stash_modules(model, ["layers.{*}"], cache)

        x = torch.randn(8, 64, device=device, requires_grad=True)
        _run_fwd_bwd(model, x)  # iteration 1: learns the pop order
        cache.clear()
        _run_fwd_bwd(model, x)  # iteration 2: graph armed, budget zero

        stats = cache._iter_stats
        assert stats['prefetch_issued'] == 0
        assert stats['prefetch_skip_capacity'] == 1
        assert stats['ddr_load'] == 2  # both pops read back from DDR on demand
