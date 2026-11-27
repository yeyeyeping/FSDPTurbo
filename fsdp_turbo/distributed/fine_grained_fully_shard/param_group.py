# Copyright 2025 Huawei Technologies Co., Ltd.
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

# pylint cannot see the attributes initialized by torch's FSDPParamGroup
# (torch is not importable in the lint environment), so it reports
# attribute-defined-outside-init / access-member-before-definition for
# inherited state such as _all_gather_result and _post_reduce_event.
# pylint: disable=attribute-defined-outside-init,access-member-before-definition
import inspect
from typing import TYPE_CHECKING, Any

import torch
from torch.profiler import record_function
from torch.distributed.fsdp._fully_shard._fsdp_common import (
    TrainingState,
    compiled_autograd_enabled,
    _from_local_no_grad,
)
from torch.distributed.fsdp._fully_shard._fsdp_collectives import (
    foreach_all_gather_copy_out,
    foreach_reduce,
)
from torch.distributed.fsdp._fully_shard._fsdp_param import FSDPParam
from torch.distributed.fsdp._fully_shard._fsdp_param_group import (
    FSDPParamGroup as PyTorchFSDPParamGroup,
    AllReduceState,
    logger,
)

from fsdp_turbo.distributed.fine_grained_fully_shard.state import (
    AllGatherState,
    ReduceScatterState,
)
from fsdp_turbo.utils.inflight import InflightQueue
from fsdp_turbo.utils.log import print_rank

if TYPE_CHECKING:
    from torch.distributed.fsdp._fully_shard._fsdp_param_group import FSDPCommContext


def _get_foreach_reduce_sig() -> inspect.Signature:
    """
    Return the real ``inspect.Signature`` of ``foreach_reduce``.

    ``foreach_reduce`` is wrapped by ``@torch.no_grad()`` which produces a
    ``context_decorator`` wrapper.  Although the wrapper uses
    ``functools.wraps`` (setting ``__wrapped__``), some Python/torch
    combinations do not make ``inspect.signature`` follow that chain, yielding
    a useless ``(*args, **kwargs)``.  We explicitly ``inspect.unwrap`` first
    so the true parameter list is always obtained.
    """
    return inspect.signature(inspect.unwrap(foreach_reduce))


_FOREACH_REDUCE_SIG = _get_foreach_reduce_sig()


def _call_foreach_reduce(**kwargs: Any):
    """
    Call ``foreach_reduce`` with only the keyword arguments that the installed
    PyTorch version actually accepts.

    ``foreach_reduce``'s signature evolves across releases (params renamed,
    added, or removed).  Instead of branching on version, we build a *superset*
    of all candidate arguments and rely on ``Signature.bind`` to keep only the
    ones the live function declares, discarding the rest.  This gives a single
    code path that works on every version with zero if/else.

    Returns the raw tuple from ``foreach_reduce`` (6 elements on 2.6–2.8,
    7 elements on ``main`` where ``post_reduce_stream`` was added).
    """
    valid = _FOREACH_REDUCE_SIG.parameters
    filtered = {k: v for k, v in kwargs.items() if k in valid}
    return foreach_reduce(**filtered)


def get_inflight_queue(comm_contexts: list["FSDPCommContext"], name: str) -> InflightQueue:
    """Get or create a shared queue owned by the first communication context."""
    owner = comm_contexts[0]
    queue = getattr(owner, name, None)
    if queue is None:
        queue = InflightQueue()
        setattr(owner, name, queue)
    return queue


class FSDPParamGroup(PyTorchFSDPParamGroup):
    """
    FSDPTurbo Extended FSDP Parameter Group

    Compared to PyTorch's native FSDPParamGroup, the new features include:
    - hook_module: Supports associating hook modules
    - global_comm_ctx: Supports multiple communication contexts
    - Overrides wait_for_unshard and post_backward methods
    """

    def __init__(
        self,
        *args: object,
        max_inflight_all_gathers: int = 2,
        max_inflight_reductions: int = 2,
        **kwargs: object,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.max_inflight_all_gathers = max_inflight_all_gathers
        self.max_inflight_reductions = max_inflight_reductions
        # ``reduce_scatter_reduce_op`` was renamed to ``gradient_divide_factor``
        # in PyTorch 2.8.0.  Newer torch initialises both in the parent
        # ``__init__``; older versions do not, so initialise whichever
        # attribute the installed ``foreach_reduce`` signature expects.
        _params = _FOREACH_REDUCE_SIG.parameters
        if "reduce_scatter_reduce_op" in _params and not hasattr(self, "reduce_scatter_reduce_op"):
            self.reduce_scatter_reduce_op = None
        if "gradient_divide_factor" in _params and not hasattr(self, "gradient_divide_factor"):
            self.gradient_divide_factor = None

    def unshard(self, async_op: bool = False) -> None:
        """Admit another all-gather after bounding older copy-out consumers.

        The shared queue covers completed copy-outs across communication
        contexts; configured prefetches still control not-yet-consumed gathers.
        """
        if self._all_gather_result is None and not self.is_unsharded and self.mesh_info.shard_mesh_size > 1:
            all_gather_queue = get_inflight_queue(self.global_comm_ctx, "inflight_all_gathers")
            all_gather_queue.wait_for_capacity(max_pending=self.max_inflight_all_gathers)
        super().unshard(async_op)

    def wait_for_unshard(self) -> None:
        """
        Waits for preceding All-Gather operations to complete before unsharding.

        Specifically checks global_comm_ctx for events generated by DIFFERENT hook_modules.

        This enables overlapping communication: Layer N can start computing while layer N+1
        is still gathering, provided they use different streams/contexts.
        """

        if not self._all_gather_result:
            return  # no preceding unshard

        if self.mesh_info.shard_mesh_size == 1:
            for fsdp_param in self.fsdp_params:
                src = fsdp_param._sharded_local_tensor
                existing = getattr(fsdp_param, '_unsharded_param', None)
                if existing is not None:
                    target = existing._local_tensor if fsdp_param.is_dtensor else existing
                    if target.device == self.device:
                        target.data.copy_(src, non_blocking=True)
                        continue
                with torch.no_grad():
                    unsharded_param = src.to(self.device, non_blocking=True)
                if fsdp_param.is_dtensor:
                    unsharded_param = _from_local_no_grad(unsharded_param, fsdp_param._tp_spec)
                fsdp_param._unsharded_param = unsharded_param
            self._to_unsharded()
            self._all_gather_result = None
            return

        async_op = self._all_gather_result.all_gather_work is not None
        if self._training_state == TrainingState.FORWARD:  # implicit prefetch
            for comm_ctx in self.global_comm_ctx:
                if prev_all_gather_state := comm_ctx.all_gather_state:
                    # Only wait if the previous operation belongs to a DIFFERENT hook_module.
                    # If it's the same module, dependencies are handled differently or sequentially.
                    # Note: Logic assumes self.hook_module is available on the param group
                    if prev_all_gather_state.hook_module != self.hook_module:
                        self._wait_all_gather_streams_on_event(prev_all_gather_state.event)
                        comm_ctx.all_gather_state = None  # free the all-gather result

        with record_function(self._with_fqn("FSDP::all_gather_copy_out")):
            foreach_all_gather_copy_out(
                self._all_gather_result,
                self.fsdp_params,
                self._all_gather_process_group,
            )
        for fsdp_param in self.fsdp_params:
            fsdp_param.init_unsharded_param()
        self._to_unsharded()
        all_gather_copy_out_event = self.device_handle.Event()
        all_gather_copy_out_event.record()
        all_gather_queue = get_inflight_queue(self.global_comm_ctx, "inflight_all_gathers")
        all_gather_queue.record(all_gather_copy_out_event, 0)
        if not async_op and self._training_state == TrainingState.FORWARD:
            # Defer free to allow for overlap of this copy-out with next
            # all-gather collective
            self.comm_ctx.all_gather_state = AllGatherState(
                self._all_gather_result, all_gather_copy_out_event, self.hook_module
            )
        else:
            self._wait_all_gather_streams_on_event(all_gather_copy_out_event)
        self._all_gather_result = None  # free unless saved in `all_gather_state`

    def post_backward(self, *unused: object) -> None:
        """
        Custom post-backward logic for gradient reduction and resharding.

        Ensures that the current stream waits for Reduce-Scatter events from
        OTHER communication contexts (different hook_modules) before starting
        its own reduction. Each communication context retains only its latest
        AllReduce buffer, with reuse ordered after post-reduction processing.
        """

        if not compiled_autograd_enabled():
            print_rank(logger.debug, self._with_fqn("FSDP::post_backward"))
        self._training_state = TrainingState.POST_BACKWARD
        with record_function(self._with_fqn("FSDP::post_backward_accumulate")):
            for fsdp_param in self.fsdp_params:
                fsdp_param.accumulate_unsharded_grad_if_needed()
        with record_function(self._with_fqn("FSDP::post_backward_reshard")):
            if not self.reduce_grads:
                if self.reshard_after_backward:
                    self.reshard()
                for fsdp_param in self.fsdp_params:
                    fsdp_param.to_accumulated_grad_if_needed()
                return
            # Save the autograd-computed gradients before resharding to only
            # access the unsharded parameters when their data is present
            fsdp_params_with_grad: list[FSDPParam] = []
            unsharded_grads: list[torch.Tensor] = []
            for fsdp_param in self.fsdp_params:
                if not hasattr(fsdp_param, "_unsharded_param"):
                    continue
                # May have an accumulated gradient of the reduce dtype if the
                # previous backward did not reduce-scatter
                if fsdp_param.unsharded_accumulated_grad is not None:
                    fsdp_params_with_grad.append(fsdp_param)
                    unsharded_grads.append(fsdp_param.unsharded_accumulated_grad_data)
                    fsdp_param.unsharded_accumulated_grad = None
                elif fsdp_param.unsharded_param.grad is not None:
                    fsdp_params_with_grad.append(fsdp_param)
                    unsharded_grads.append(fsdp_param.unsharded_grad_data)
                    fsdp_param.unsharded_param.grad = None
            if self.reshard_after_backward:
                self.reshard()
        if len(fsdp_params_with_grad) == 0:
            return
        with record_function(self._with_fqn("FSDP::post_backward_reduce")):
            if self.comm_ctx.all_reduce_state is not None:
                # The buffer is allocated on the RS stream and consumed on the
                # AllReduce stream. Wait through division/dtype conversion
                # before returning it to the RS stream's allocator pool.
                self.comm_ctx.reduce_scatter_stream.wait_event(self.comm_ctx.all_reduce_state.event)
                self.comm_ctx.all_reduce_state = None

            # Wait for local context reduce-scatter
            if self.comm_ctx.reduce_scatter_state is not None:
                self.device_handle.current_stream().wait_event(self.comm_ctx.reduce_scatter_state.event)
                self.comm_ctx.reduce_scatter_state = None

            # Wait for GLOBAL context reduce-scatters from DIFFERENT hook modules
            for comm_ctx in self.global_comm_ctx:
                if comm_ctx.reduce_scatter_state and comm_ctx.reduce_scatter_state.hook_module != self.hook_module:
                    self.device_handle.current_stream().wait_event(comm_ctx.reduce_scatter_state.event)
                    comm_ctx.reduce_scatter_state = None

            all_reduce_pg = self._all_reduce_process_group if self._is_hsdp else None
            all_reduce_stream: torch.Stream
            _all_reduce_hook_stream = getattr(self, "_all_reduce_hook_stream", None)
            if all_reduce_pg is None and _all_reduce_hook_stream is not None:
                # this means the native HSDP is not enabled,
                # but user may want to have a custom HSDP setup
                _all_reduce_hook = getattr(self, "_all_reduce_hook", None)
                if _all_reduce_hook is None:
                    raise AssertionError("all reduce hook stream is specified but hook itself is missing.")
                all_reduce_stream = _all_reduce_hook_stream
            else:
                all_reduce_stream = self.comm_ctx.all_reduce_stream

            self._wait_for_post_backward()
            reduce_queue = get_inflight_queue(self.global_comm_ctx, "inflight_reductions")
            reduce_queue.wait_for_capacity(max_pending=self.max_inflight_reductions)

            # Pass a superset of all version-specific arguments; ``_call_foreach_reduce``
            # keeps only those the installed ``foreach_reduce`` actually accepts.
            # Note: on torch >= 2.8 the divide argument is ``gradient_divide_factor``
            # (not a reduce op) -- passing ``reduce_scatter_reduce_op`` (=None) there
            # would silently drop the factor set via ``set_gradient_divide_factor``,
            # leaving EP expert gradients SUM instead of MEAN.
            reduce_result = _call_foreach_reduce(
                fsdp_params=fsdp_params_with_grad,
                unsharded_grads=unsharded_grads,
                reduce_scatter_group=self._reduce_scatter_process_group,
                reduce_scatter_stream=self.comm_ctx.reduce_scatter_stream,
                reduce_scatter_comm=getattr(self, "_reduce_scatter_comm", None),
                orig_dtype=self._orig_dtype,
                reduce_dtype=self._reduce_dtype,
                device=self.device,
                reduce_scatter_reduce_op=getattr(self, "reduce_scatter_reduce_op", None),
                gradient_divide_factor=getattr(self, "gradient_divide_factor", None),
                all_reduce_group=self._all_reduce_process_group if self._is_hsdp else None,
                all_reduce_stream=all_reduce_stream,
                all_reduce_grads=self.all_reduce_grads,
                partial_reduce_output=self._partial_reduce_output,
                all_reduce_hook=getattr(self, "_all_reduce_hook", None),
                force_sum_reduction_for_comms=getattr(self, "force_sum_reduction_for_comms", False),
            )
            # ``main`` returns 7 values (adds ``post_reduce_stream``);
            # 2.6/2.7/2.8/2.9 return 6.  Unpack the common tail uniformly.
            (
                reduce_scatter_input,
                reduce_scatter_event,
                *rest,
            ) = reduce_result
            # ``main`` inserts ``post_reduce_stream`` before ``_post_reduce_event``
            if len(rest) == 4:  # _post_reduce_event, all_reduce_input, all_reduce_event, _partial_reduce_output
                (
                    self._post_reduce_event,
                    all_reduce_input,
                    all_reduce_event,
                    self._partial_reduce_output,
                ) = rest
            else:  # len == 5 on ``main``: _post_reduce_stream, _post_reduce_event, ...
                (
                    _post_reduce_stream,
                    self._post_reduce_event,
                    all_reduce_input,
                    all_reduce_event,
                    self._partial_reduce_output,
                ) = rest
            self.comm_ctx.reduce_scatter_state = ReduceScatterState(
                reduce_scatter_input, reduce_scatter_event, self.hook_module
            )
            # Post-reduce completion covers RS, optional AR, division and casts.
            reduce_queue.record(self._post_reduce_event, 0)
            if all_reduce_input is not None:
                if all_reduce_event is None:
                    raise AssertionError("all_reduce_event cannot be None.")
                # A per-param-group reference would keep every layer's FP32
                # buffer alive until finalize_backward. Share one slot instead.
                self.comm_ctx.all_reduce_state = AllReduceState(all_reduce_input, self._post_reduce_event)
