# Copyright 2026 Huawei Technologies Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""ActStash: activation offload as a saved_tensors_hooks tenant of the shared
SwapCache (HBM<->DDR async swap).

pack   = SwapCache.put_shared (cache-wide deduplication)
unpack = SwapCache.restore_shared (restoration shared by consumers)

Physical resources (capacity, streams, CPU arena, eviction/prefetch policy)
are owned once by the SwapManager and shared with the other tenants;
ActStash tracks autograd consumers; the iteration boundary
is driven by the caller via SwapManager.step_end().

Jurisdiction and contracts:
- A saved_tensors_hooks tenant covers exactly what autograd saves while the
  hook context is active: with the ActStash wrapper applied outside a
  non-reentrant checkpoint (the intended wiring order), the checkpoint frame
  owns the tensors saved inside it. ActStash covers tensors saved outside
  checkpoints and checkpoint boundary inputs.
- Checkpoint only saves direct positional tensor arguments. Enable recompute
  input flattening to expose tensor leaves inside kwargs and containers.
- A put tensor's source storage must not be mutated in place until all
  saved-tensor consumers finish, even after its D2H copy completes.
  saved_tensors_hooks bypasses ordinary saved-variable version checks, so the
  caller must enforce this ordering. In particular, inverse RoPE must use a
  clone rather than mutate the SparseAttention result saved for backward.
- Identical storage/layout/version saves using the same cache share a token.
  Its restored value lives until the last autograd consumer releases it;
  the deduplication index itself holds only weak references. Retaining the
  graph also retains restored device tensors.
- Handle model: eviction only drops the cache's own reference. An externally
  retained tensor simply cannot be physically freed (benign degradation:
  correct gradients, no HBM saved).
"""

from __future__ import annotations

import functools
from collections.abc import Iterable, Sequence
from itertools import chain
import logging
from typing import TYPE_CHECKING
from weakref import finalize

import torch
from torch.autograd.graph import saved_tensors_hooks
from torch.distributed.tensor import DTensor
from torch.utils._pytree import tree_leaves

from fsdp_turbo.utils.log import print_rank
from fsdp_turbo.utils.str_match import module_name_match
from fsdp_turbo.utils.inflight import InflightQueue

if TYPE_CHECKING:
    from ..swap.swap_core import SharedSwapHandle, SwapCache


logger = logging.getLogger(__name__)


def _stashable(tensor: torch.Tensor) -> bool:
    """A tensor enters the swap cache iff it is a device tensor worth moving:
    skip non-device tensors, Parameters (and their views), non-strided layouts
    and empty-storage tensors; those pass through the hooks as their own
    token.
    """
    # Tensor subclasses may have storage semantics unsupported by the swap cache.
    # pylint: disable-next=unidiomatic-typecheck
    if type(tensor) is not torch.Tensor or tensor.device.type in ('cpu', 'meta'):
        return False
    if isinstance(tensor, torch.nn.parameter.Parameter) or isinstance(tensor._base, torch.nn.parameter.Parameter):
        return False
    if tensor.layout != torch.strided or tensor.is_quantized:
        # Non-strided layouts (e.g. sparse) have no flat storage to swap;
        # untyped_storage() below would raise, so pass them through instead.
        return False
    return tensor.untyped_storage().size() > 0


class RestoredState:
    """Keep one node's saved values alive for its reads on one consumer stream."""

    def __init__(self, cache, queue):
        self.tokens = {}
        self.complete = finalize(self, self._complete, cache, queue, self.tokens, torch.accelerator.current_stream())
        self.complete.atexit = False

    @staticmethod
    def _complete(cache, queue, tokens, consumer_stream):
        # GC takes the same path if a failed backward never runs its post-hook.
        with torch.accelerator.stream(consumer_stream):
            event = torch.accelerator.Event()
            event.record()
            for token in tokens.values():
                cache.finish_shared_consumer(token, event)
        if queue is not None:
            queue.record(event, sum(token.handle.bytes() for token in tokens.values()))
        tokens.clear()


class RestoreTracker:
    """Track consumer lifetimes and optionally bound submitted restore bytes."""

    def __init__(self, cache):
        self.cache = cache
        self.capacity_bytes = cache.capacity_bytes
        self.queue = InflightQueue()
        self._metadata_key = f"fsdp_turbo_restore_{id(self)}"

    def prepare(self, token):
        if self.capacity_bytes is None:
            return
        size_bytes = token.handle.bytes()
        node = torch._C._current_autograd_node()
        states = node.metadata.get(self._metadata_key) if node is not None else None
        if states is not None:
            tokens = {id(token): token}
            for state in states.values():
                tokens.update(state.tokens)
            size_bytes = sum(saved.handle.bytes() for saved in tokens.values())
        self.queue.wait_for_capacity(capacity_bytes=self.capacity_bytes, incoming_bytes=size_bytes)

    def track(self, token):
        node = torch._C._current_autograd_node()
        if node is None:
            return False
        metadata = node.metadata
        states = metadata.setdefault(self._metadata_key, {})
        consumer_stream = torch.accelerator.current_stream()
        state = states.get(consumer_stream)
        if state is None:
            state = RestoredState(self.cache, self.queue if self.capacity_bytes is not None else None)
            states[consumer_stream] = state

            def completed(*unused):
                # Completion must cover the node's reads, not just H2D readiness.
                state.complete()
                del states[consumer_stream]
                if not states:
                    metadata.pop(self._metadata_key)
                hook.remove()

            hook = node.register_hook(completed)
        state.tokens[id(token)] = token
        return True


class ActStashHooks(saved_tensors_hooks):
    """Offload saved activations, preserving layouts and repeated unpack reads.

    ``parameters`` excludes their entire storages, including detached/transposed
    FSDP weight views. ``module`` resolves live parameter storages at save time,
    supporting installation before FSDP. ``parameter_inputs`` protects explicit
    parent weights passed to stateless modules. Offloaded tensors must not be
    mutated until all saved-tensor consumers finish, since the cache may retain
    and return their source storage even after a D2H copy completes.
    Identical saves in the same cache share one copy, including restoration.
    Different views or tensor versions remain separate; the index retains neither source storage
    nor restored device tensors after the last saved-value consumer is released.
    A shared restore budget limits submitted backward consumers using the
    cache's capacity. Under pressure it waits older consumer completions on
    the host; it does not bound graph-retained tensors or cache prefetch.
    Consumer lifetime tracking remains active without a capacity limit. H2D
    landings use completion events; original storage keeps record_stream.
    """

    def __init__(
        self,
        cache: SwapCache,
        module: torch.nn.Module | None = None,
        parameter_inputs: Sequence[torch.Tensor] = (),
        *,
        parameters: Iterable[torch.Tensor] = (),
        restore_tracker: RestoreTracker | None = None,
    ) -> None:
        self._cache = cache
        self._module = module
        self._parameter_inputs = parameter_inputs
        self._restore_tracker = restore_tracker if restore_tracker is not None else RestoreTracker(cache)
        self._parameter_storages = set()
        for parameter in parameters:
            local_parameter = parameter.to_local() if isinstance(parameter, DTensor) else parameter
            if not local_parameter.is_meta:
                self._parameter_storages.add((local_parameter.device, local_parameter.untyped_storage().data_ptr()))
        super().__init__(self._pack, self._unpack)

    def _pack(self, tensor: torch.Tensor) -> torch.Tensor | SharedSwapHandle:
        if not _stashable(tensor):
            return tensor.detach()
        storage = tensor.untyped_storage()
        if (tensor.device, storage.data_ptr()) in self._parameter_storages:
            return tensor.detach()
        # Framework stash is installed before FSDP; parameters may acquire new
        # storage after the hook context starts. Stateless MHC receives its
        # parent-owned parameters as explicit inputs instead of owning copies.
        storage_id = storage._cdata
        with torch.no_grad():
            owned_parameters = self._module.parameters() if self._module is not None else ()
            for parameter in chain(owned_parameters, self._parameter_inputs):
                local_parameter = parameter.to_local() if isinstance(parameter, DTensor) else parameter
                if local_parameter.layout == torch.strided and not local_parameter.is_meta:
                    if local_parameter.untyped_storage()._cdata == storage_id:
                        return tensor.detach()
        return self._cache.put_shared(tensor)

    def _unpack(self, token: torch.Tensor | SharedSwapHandle) -> torch.Tensor:
        if isinstance(token, torch.Tensor):
            return token
        self._restore_tracker.prepare(token)
        return self._cache.restore_shared(token, register_consumer=self._restore_tracker.track)


def get_act_stash_modules(model: torch.nn.Module, apply_modules: Sequence[str]) -> list[tuple[str, torch.nn.Module]]:
    """Match every requested pattern, rejecting misses and deduplicating overlaps."""
    matched_modules: dict[str, torch.nn.Module] = {}
    for plan_name in apply_modules:
        modules = [(name, module) for name, module in model.named_modules() if module_name_match(plan_name, name)]
        if not modules:
            raise RuntimeError(f'[ActStash] No module named {plan_name}.')
        matched_modules.update(modules)
    return list(matched_modules.items())


def _act_stash_wrapper(module, forward_func, cache, parameter_ancestors, restore_tracker):
    @functools.wraps(forward_func)
    def wrapper(*args, **kwargs):
        parameter_inputs = tuple(
            value for value in tree_leaves((args, kwargs)) if isinstance(value, (torch.nn.Parameter, DTensor))
        )
        with ActStashHooks(
            cache,
            module=module,
            parameter_inputs=parameter_inputs,
            # Parent FSDP hooks already ran before this child forward. Their
            # registered weights may be plain tensors, not Parameter objects.
            parameters=chain.from_iterable(owner.parameters(recurse=False) for owner in parameter_ancestors),
            restore_tracker=restore_tracker,
        ):
            return forward_func(*args, **kwargs)

    return wrapper


def apply_act_stash_modules(
    model: torch.nn.Module,
    apply_modules: list[str],
    cache: SwapCache,
) -> torch.nn.Module:
    """Wrap each matched module's forward with ActStashHooks (in place).

    Must be wired after the recompute wrap, so the hook context sits outside
    the checkpoint wrap and sees checkpoint boundary inputs and tensors saved
    outside checkpoints. Module parameters and explicit Parameter/DTensor inputs
    are excluded at save time, so installation before FSDP is supported. Matched
    scopes use the cache's weak deduplication index, including separate MHC pre/post
    modules. The caller must clear the cache only after outstanding backwards,
    including when an exception discards the graph.
    Eligible tensors of every size enter the cache; its eviction policy decides
    which payloads to offload without filtering the put/pop history by size.
    """
    selected = get_act_stash_modules(model, apply_modules)
    restore_tracker = RestoreTracker(cache)
    all_modules = dict(model.named_modules())
    for name, module in selected:
        print_rank(logger.info, f'Applying act stash to module: {name}')
        ancestor_name = name
        parameter_ancestors = []
        while ancestor_name:
            ancestor_name = ancestor_name.rpartition(".")[0]
            parameter_ancestors.append(all_modules[ancestor_name])
        module.forward = _act_stash_wrapper(module, module.forward, cache, parameter_ancestors, restore_tracker)
    return model
