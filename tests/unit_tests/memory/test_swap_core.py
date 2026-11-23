"""White-box tests for SwapCore's stream/event anchoring.

D2H is ordered after the handle's put event (recorded at put, the contract
point where the tensor's content becomes final), never after the
eviction-time ambient stream. Release ordering anchors the put stream (the
HBM block returns to its allocation pool, which the allocator binds to the
allocation stream's pool), never the release-time ambient; swap_in lands in
the put stream's pool with the H2D waiting the put stream; _wait_h2d settles
on both the consume stream and the put stream, so a zero-cost
REPLICATED eviction needs no wait of its own. These tests spy the
stream/event calls; they do not depend on race probabilities and need no
device.
"""

import contextlib
from collections import OrderedDict
import weakref

import torch

from fsdp_turbo.memory.swap.slab_arena import SlabArena
from fsdp_turbo.memory.swap.swap_core import SwapCache, SwapHandle, SwapState


class _SpyEvent:
    """No-arg record/wait (as the production code calls them): the bound
    stream is the ambient stream captured from the patched layer's state.
    """

    def __init__(self, state):
        self._state = state
        self.recorded_on = None
        self.wait_calls = []
        self.synchronize_calls = 0
        self.completed = False

    def record(self):
        self.recorded_on = self._state['cur']

    def wait(self):
        self.wait_calls.append(self._state['cur'])

    def query(self):
        return self.completed

    def synchronize(self):
        self.synchronize_calls += 1
        self.completed = True


class _SpyStream:
    def __init__(self, name):
        self.name = name
        self.wait_stream_calls = []
        self.wait_event_calls = []

    def wait_stream(self, stream):
        self.wait_stream_calls.append(stream)

    def wait_event(self, event):
        self.wait_event_calls.append(event)


class _FakeBuf:
    def __init__(self, state=None):
        self._state = state
        self.landing_allocated_on = None

    def store_from(self, tensor, non_blocking=True):
        pass

    def prepare_landing(self):
        if self._state is not None:
            self.landing_allocated_on = self._state['cur']
        return torch.zeros(16)

    def load_into(self, landing, non_blocking=True):
        return landing


class _FakeArena:
    def __init__(self, state=None):
        self._state = state
        self.buf = None

    def payload_bytes(self, tensor):
        return tensor.nbytes

    def register(self, tensor):
        self.buf = _FakeBuf(self._state)
        return self.buf

    def free(self, buf):
        pass


def _patch_stream_layer(monkeypatch):
    """Replace the torch.accelerator stream/event layer with spies; returns a
    mutable holder whose 'cur' is the ambient stream. torch.accelerator.stream
    really switches the ambient (and restores on exit). raising=False: native
    torch.accelerator lacks Stream/Event/stream pre-injection, and these tests
    must stay device-free.
    """
    state = {'cur': _SpyStream('ambient-at-put')}
    monkeypatch.setattr(torch.accelerator, 'Event', lambda: _SpyEvent(state), raising=False)
    monkeypatch.setattr(torch.accelerator, 'current_stream', lambda: state['cur'], raising=False)

    @contextlib.contextmanager
    def _switch(stream):
        prev = state['cur']
        state['cur'] = stream
        try:
            yield
        finally:
            state['cur'] = prev

    monkeypatch.setattr(torch.accelerator, 'stream', _switch, raising=False)
    return state


def test_put_anchor_captured_on_put_time_ambient(monkeypatch):
    state = _patch_stream_layer(monkeypatch)
    handle = SwapHandle(
        torch.zeros(16), h2d_stream=_SpyStream('swap'), d2h_stream=_SpyStream('swap'), cpu_arena=_FakeArena()
    )
    assert handle._put_stream is state['cur']
    assert handle._put_event.recorded_on is state['cur']


def test_swap_out_waits_put_event_not_eviction_ambient(monkeypatch):
    state = _patch_stream_layer(monkeypatch)
    d2h = _SpyStream('d2h')
    handle = SwapHandle(torch.zeros(16), h2d_stream=d2h, d2h_stream=d2h, cpu_arena=_FakeArena())

    # Eviction fires later, under an unrelated ambient context (e.g. another
    # put inside a model stream region forked off the compute stream).
    state['cur'] = _SpyStream('ambient-at-eviction')
    handle.swap_out()

    assert d2h.wait_event_calls == [handle._put_event]
    assert not d2h.wait_stream_calls


def test_wait_d2h_anchors_put_stream_under_foreign_ambient(monkeypatch):
    # Releasing (trim/clear) under a foreign ambient must still order
    # the put stream after the D2H read — the freed block returns to the
    # allocation stream's pool regardless of the free-time ambient.
    state = _patch_stream_layer(monkeypatch)
    put_stream = state['cur']
    swap = _SpyStream('swap')
    handle = SwapHandle(torch.zeros(16), h2d_stream=swap, d2h_stream=swap, cpu_arena=_FakeArena())
    handle.swap_out()

    foreign = _SpyStream('ambient-at-release')
    state['cur'] = foreign
    handle.wait()

    assert handle._d2h_event.wait_calls == [foreign, put_stream]
    assert handle.state() is SwapState.DDR_ONLY


def test_wait_d2h_single_stream_settles_once(monkeypatch):
    state = _patch_stream_layer(monkeypatch)
    put_stream = state['cur']
    swap = _SpyStream('swap')
    handle = SwapHandle(torch.zeros(16), h2d_stream=swap, d2h_stream=swap, cpu_arena=_FakeArena())
    handle.swap_out()

    handle.wait()  # same ambient as put: the put-stream anchor degenerates

    assert handle._d2h_event.wait_calls == [put_stream]


def _offloaded_handle(monkeypatch):
    """A handle whose tensor has reached DDR_ONLY (D2H settled at put)."""
    state = _patch_stream_layer(monkeypatch)
    swap = _SpyStream('swap')
    arena = _FakeArena(state)
    handle = SwapHandle(torch.zeros(16), h2d_stream=swap, d2h_stream=swap, cpu_arena=arena)
    handle.swap_out()
    handle.wait()
    assert handle.state() is SwapState.DDR_ONLY
    return state, swap, arena, handle


def test_swap_in_lands_in_put_stream_pool_and_waits_put_stream(monkeypatch):
    # The landing is allocated under the put stream's context (its pool),
    # and the H2D waits the put stream — never the consume-time ambient.
    state, swap, arena, handle = _offloaded_handle(monkeypatch)
    put_stream = state['cur']

    state['cur'] = _SpyStream('ambient-at-consume')
    handle.swap_in()

    assert arena.buf.landing_allocated_on is put_stream
    assert swap.wait_stream_calls == [put_stream]
    assert handle.state() is SwapState.H2D_IN_PROGRESS


def test_wait_h2d_dual_settle_covers_zero_cost_eviction(monkeypatch):
    # _wait_h2d settles on both the consume stream and the put
    # stream, so the later zero-cost REPLICATED eviction can drop the tensor
    # with no wait of its own.
    state, swap, arena, handle = _offloaded_handle(monkeypatch)
    put_stream = state['cur']

    consume = _SpyStream('ambient-at-consume')
    state['cur'] = consume
    handle.swap_in()
    handle.wait()

    assert handle._h2d_event.wait_calls == [consume, put_stream]
    assert handle.state() is SwapState.REPLICATED

    # Zero-cost eviction: no D2H issued, no further ordering edges.
    handle.swap_out()
    assert handle.state() is SwapState.DDR_ONLY
    assert len(handle._d2h_event.wait_calls) == 1  # only the settle above
    assert swap.wait_event_calls == [handle._put_event]


def test_consume_d2h_in_progress_settles_both_and_accounts(monkeypatch):
    # consume() from D2H_IN_PROGRESS: the tensor is captured before clear and
    # handed out with BOTH orderings settled (consume stream for the
    # consumer, put stream for the pool the block returns to); accounting
    # releases both sides and the handle ends EMPTY.
    state = _patch_stream_layer(monkeypatch)
    put_stream = state['cur']
    swap = _SpyStream('swap')
    handle = SwapHandle(torch.zeros(16), h2d_stream=swap, d2h_stream=swap, cpu_arena=_FakeArena())
    handle.swap_out()

    consume = _SpyStream('ambient-at-consume')
    state['cur'] = consume
    tensor, delta = handle.consume()

    assert tensor is not None
    assert handle._d2h_event.wait_calls == [consume, put_stream]
    assert handle.state() is SwapState.EMPTY
    assert (delta.hbm, delta.ddr) == (-64, -64)  # float32 zeros(16) = 64 B


def _shared_cache(monkeypatch, capacity_bytes=0, **kwargs):
    state = _patch_stream_layer(monkeypatch)
    monkeypatch.setattr(torch.accelerator, 'is_available', lambda: True)
    stream = _SpyStream('swap')
    cache = SwapCache(
        capacity_bytes=capacity_bytes,
        h2d_stream=stream,
        d2h_stream=stream,
        cpu_arena=SlabArena.on_demand(pin_memory=False),
        enable_prefetch=False,
        **kwargs,
    )
    return cache, state


def test_size_order_evicts_largest_payload_before_older_small_values(monkeypatch):
    cache, _ = _shared_cache(monkeypatch, capacity_bytes=64, soft_limit_bytes=64, eviction_policy='size_order')
    sources = [torch.arange(4.0), torch.arange(4.0), torch.arange(16.0)]
    saved = [cache.put_shared(source) for source in sources]
    assert [value.handle.state() for value in saved] == [SwapState.HBM_ONLY, SwapState.HBM_ONLY, SwapState.DDR_ONLY]
    assert (cache.hbm_bytes, cache.ddr_bytes) == (32, 64)
    for source, value in zip(sources, saved):
        torch.testing.assert_close(cache.restore_shared(value), source)
    assert (cache.hbm_bytes, cache.ddr_bytes) == (0, 0)


def test_stash_size_changes_preserve_put_positions_and_prefetch(monkeypatch):
    from fsdp_turbo.memory.act_stash import act_stash

    cache, _ = _shared_cache(monkeypatch, capacity_bytes=64, eviction_policy='size_order')
    cache.enable_prefetch = True
    monkeypatch.setattr(act_stash, '_stashable', lambda tensor: True)
    hooks = act_stash.ActStashHooks(cache)
    for iteration, sizes in enumerate([(7, 9, 12), (9, 7, 12)]):
        sources = [torch.arange(float(size)) for size in sizes]
        saved = [hooks._pack(source) for source in sources]
        assert all(value.handle in cache.handles for value in saved)
        for source, value in reversed(list(zip(sources, saved))):
            torch.testing.assert_close(hooks._unpack(value), source)
        assert cache._iter_stats['put_cnt'] == cache._iter_stats['pop_cnt'] == 3
        assert cache._iter_stats['prefetch_skip_unknown'] == 0
        assert cache._iter_stats['prefetch_issued'] == (0 if iteration == 0 else 2)
        assert (cache.hbm_bytes, cache.ddr_bytes) == (0, 0)
        cache.clear()
        assert cache._transitions == [2, 1, 0]


def test_shared_restore_orders_each_consumer_stream(monkeypatch):
    state = _patch_stream_layer(monkeypatch)
    monkeypatch.setattr(torch.accelerator, 'is_available', lambda: True)
    recorded_streams = []
    monkeypatch.setattr(torch.Tensor, 'record_stream', lambda tensor, stream: recorded_streams.append(stream))
    cache = SwapCache(h2d_stream=_SpyStream('swap'), cpu_arena=_FakeArena())
    saved = cache.put_shared(torch.empty(8, device='meta'))
    first = _SpyStream('first-consumer')
    second = _SpyStream('second-consumer')
    state['cur'] = first
    restored = cache.restore_shared(saved)
    state['cur'] = second
    assert cache.restore_shared(saved) is restored
    assert saved.handle._put_event.wait_calls == [first]
    assert saved.ready_event.recorded_on is first
    assert saved.ready_event.wait_calls == [second]
    assert recorded_streams == [first, second]
    assert cache._iter_stats['pop_cnt'] == 1


def test_independent_stash_hooks_share_cache_saved_values(monkeypatch):
    from fsdp_turbo.memory.act_stash import act_stash

    cache, _ = _shared_cache(monkeypatch)
    monkeypatch.setattr(act_stash, '_stashable', lambda tensor: True)
    source = torch.randn(8, requires_grad=True)
    reference = source.detach().clone().requires_grad_()
    with act_stash.ActStashHooks(cache):
        squared = source.square()
    with act_stash.ActStashHooks(cache):
        cubed = source.pow(3)
    assert cache._iter_stats['put_cnt'] == 1
    loss = (squared + cubed).sum()
    for retain_graph in (True, False):
        loss.backward(retain_graph=retain_graph)
        (reference.square() + reference.pow(3)).sum().backward()
    torch.testing.assert_close(source.grad, reference.grad)
    assert cache._iter_stats['pop_cnt'] == 1


def _device_shared_cache(monkeypatch, capacity_bytes=0):
    state = _patch_stream_layer(monkeypatch)
    monkeypatch.setattr(torch.accelerator, 'is_available', lambda: True)
    recorded_streams = []
    monkeypatch.setattr(torch.Tensor, 'record_stream', lambda tensor, stream: recorded_streams.append(stream))

    def prepare_landing(buf):
        buf.landing_allocated_on = state['cur']
        return torch.empty(16, device='meta')

    monkeypatch.setattr(_FakeBuf, 'prepare_landing', prepare_landing)
    cache = SwapCache(
        capacity_bytes=capacity_bytes,
        h2d_stream=_SpyStream('swap'),
        cpu_arena=_FakeArena(state),
        enable_prefetch=False,
    )
    return cache, state, recorded_streams


class _SpyNode:
    def __init__(self):
        self.metadata = {}
        self.hooks = OrderedDict()

    def register_hook(self, hook):
        handle = torch.utils.hooks.RemovableHandle(self.hooks)
        self.hooks[handle.id] = hook
        return handle

    def finish(self):
        for hook in list(self.hooks.values()):
            hook()


def test_one_stash_node_tracks_each_consumer_stream(monkeypatch):
    from fsdp_turbo.memory.act_stash.act_stash import ActStashHooks

    cache, state, recorded_streams = _device_shared_cache(monkeypatch)
    allocation_stream = state['cur']
    saved = cache.put_shared(torch.empty(16, device='meta'))
    node = _SpyNode()
    monkeypatch.setattr(torch._C, '_current_autograd_node', lambda: node)
    hooks = ActStashHooks(cache)
    consumers = [_SpyStream('first-consumer'), _SpyStream('second-consumer')]
    for stream in consumers:
        state['cur'] = stream
        restored = hooks._unpack(saved)
    restored_ref = weakref.ref(restored)
    del saved, restored
    state['cur'] = _SpyStream('post-hook')
    node.finish()
    assert not recorded_streams
    assert [event.recorded_on for event in allocation_stream.wait_event_calls] == consumers
    assert restored_ref() is None
    assert not node.metadata


def test_real_autograd_nodes_report_each_retained_graph_read(monkeypatch):
    from fsdp_turbo.memory.act_stash.act_stash import ActStashHooks

    cache, state, recorded_streams = _device_shared_cache(monkeypatch)
    allocation_stream = state['cur']
    hooks = ActStashHooks(cache)
    source = torch.empty(16, device='meta', requires_grad=True)
    with torch.autograd.graph.saved_tensors_hooks(cache.put_shared, hooks._unpack):
        loss = (source.square() + source.pow(3)).sum()
    state['cur'] = _SpyStream('backward')
    loss.backward(retain_graph=True)
    assert len(allocation_stream.wait_event_calls) == 2
    loss.backward()
    assert len(allocation_stream.wait_event_calls) == 4
    assert not recorded_streams
    assert cache._iter_stats['put_cnt'] == cache._iter_stats['pop_cnt'] == 1
