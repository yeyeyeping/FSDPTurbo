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
import logging
import types
from functools import partial
from typing import Callable, Optional

import torch
from torch.distributed import DeviceMesh
from torch.distributed.tensor import Shard, DTensor, Replicate, distribute_module
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset

from fsdp_turbo.quantization import inject_quant_ep_callbacks
from fsdp_turbo.distributed.expert_parallel.dispatcher import (
    all2all_experts_forward_fn,
    alltoall_combine,
    alltoall_dispatch,
    dispatch_preprocess,
    experts_computation,
)
from fsdp_turbo.distributed.expert_parallel.ep_balance import initialize_ep_balance
from fsdp_turbo.distributed.expert_parallel.dispatcher_mc2 import mc2_experts_forward_fn
from fsdp_turbo.distributed.expert_parallel.domino_dispatcher import get_domino_experts_forward_fn
from fsdp_turbo.distributed.expert_parallel.dispatcher_chunkmoe import chunkmoe_experts_forward_fn
from fsdp_turbo.distributed.expert_parallel.dispatcher_all_gather import all_gather_experts_forward_fn
from fsdp_turbo.distributed.expert_parallel.utils import (
    DISPATCH_SPLIT_POLICY_ATTR,
    DispatchSplitPolicy,
    fixed_router_for_debug,
    get_num_global_tokens_per_local_expert,
    normalize_expert_args,
    record_last_expert_a2a_event,
)
from fsdp_turbo.fsdp_turbo_config import EPPlanConfig
from fsdp_turbo.ops.moe import permute, unpermute
from fsdp_turbo.utils.log import print_rank
from fsdp_turbo.utils.str_match import module_name_match
from fsdp_turbo.utils.env import SKIP_MOE_PAD_TOKENS

logger = logging.getLogger(__name__)


def expert_parallelize_modules(
    modules: torch.nn.Module,
    ep_mesh: DeviceMesh,
    plan: EPPlanConfig,
    edp_mesh: Optional[DeviceMesh] = None,
    dispatch_split_policy: Optional[DispatchSplitPolicy] = None,
    *,
    quantization_options: dict[str, object] | None = None,
) -> torch.nn.Module:
    """Shard experts and install EP transport, using the plan's split-cache settings by default."""
    ep_modules = get_ep_modules(modules, plan)

    if dispatch_split_policy is None:
        dispatch_split_policy = DispatchSplitPolicy(
            enabled=plan.reuse_dispatch_splits,
            cache_cap=getattr(plan, "dispatch_split_cache_cap", 8),
        )

    ep_group = ep_mesh.get_group()
    ep_rank = torch.distributed.get_rank(ep_group)
    ep_size = torch.distributed.get_world_size(ep_group)

    prepare_expert_modules(
        ep_modules,
        ep_size=ep_size,
        ep_rank=ep_rank,
        device=ep_mesh.device_type,
        dispatch_split_policy=dispatch_split_policy,
        quantization_options=quantization_options,
    )
    if plan.enable_ep_balance:
        for module in ep_modules:
            initialize_ep_balance(module, ep_group, plan.max_dup_experts_num)

    if plan.dispatcher == "moonep":
        from fsdp_turbo.distributed.expert_parallel.moonep import parallelize_moonep_model

        for module in ep_modules:
            distribute_experts_module(module, ep_mesh)
        parallelize_moonep_model(
            modules,
            ep_modules,
            ep_mesh,
            plan,
            edp_mesh=edp_mesh,
        )
        return modules

    for module in ep_modules:
        distribute_experts_module(module, ep_mesh)
        # Select the complete EP forward explicitly through the dispatcher plan.
        # replace forward with ep forward
        experts_forward_fn = get_experts_forward_fn(
            ep_group=ep_group, ep_plan=plan, dispatcher=plan.dispatcher, module=module
        )
        module.forward = types.MethodType(experts_forward_fn, module)
    return modules


def prepare_expert_modules(
    ep_modules: list[torch.nn.Module],
    *,
    ep_size: int,
    ep_rank: int,
    device: torch.device | str,
    dispatch_split_policy: DispatchSplitPolicy,
    quantization_options: dict[str, object] | None = None,
) -> None:
    """Populate EP metadata, quant callbacks, and split-reuse policy on expert containers."""
    for module in ep_modules:
        quant_config = getattr(module, "_quant_config", None)
        if quant_config is not None:
            inject_quant_ep_callbacks(
                quant_config,
                quantization_options,
                dispatch_preprocess,
                alltoall_dispatch,
                alltoall_combine,
                fixed_router_for_debug,
            )
        num_global_experts = getattr(module, "num_experts", None)
        if num_global_experts is None:
            num_global_experts = getattr(module, "num_global_experts", None)
        if num_global_experts is None:
            if hasattr(module, "__len__"):
                num_global_experts = len(module)
            else:
                local_weight = (
                    module.gate_up_proj.to_local() if isinstance(module.gate_up_proj, DTensor) else module.gate_up_proj
                )
                num_global_experts = int(local_weight.shape[0]) * ep_size
        module.num_global_experts = num_global_experts
        if module.num_global_experts % ep_size != 0:
            raise AssertionError(
                f"Number of experts({module.num_global_experts}) is not divisible by ep size({ep_size})."
            )
        module.num_local_experts = module.num_global_experts // ep_size
        local_expert_indices_offset = ep_rank * module.num_local_experts
        module.local_expert_indices = [local_expert_indices_offset + i for i in range(module.num_local_experts)]
        module.expert_ids_per_ep_rank = torch.arange(
            module.num_global_experts,
            dtype=torch.int32,
            device=device,
        ).remainder(module.num_local_experts)
        setattr(module, DISPATCH_SPLIT_POLICY_ATTR, dispatch_split_policy)


def get_local_experts_forward_fn(*, fused: bool) -> Callable:
    """Build a single-rank (ep_size == 1) expert forward backed by ``experts_computation``."""

    def local_experts_forward(
        self: torch.nn.Module,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
        **kwargs: object,
    ) -> torch.Tensor:
        del kwargs
        top_k_index, top_k_weights = normalize_expert_args(top_k_index, top_k_weights)
        hidden_states_shape = hidden_states.shape
        hidden_dim = getattr(self, "hidden_dim", None)
        hidden_dim = hidden_states.shape[-1] if hidden_dim is None else hidden_dim
        flat_hidden = hidden_states.reshape(-1, hidden_dim)

        gate_up_proj = self.gate_up_proj.to_local() if isinstance(self.gate_up_proj, DTensor) else self.gate_up_proj
        down_proj = self.down_proj.to_local() if isinstance(self.down_proj, DTensor) else self.down_proj

        if flat_hidden.shape[0] == 0:
            return (flat_hidden + gate_up_proj[:0].sum() + down_proj[:0].sum() + top_k_weights.sum()).view(
                *hidden_states_shape
            )

        num_experts = getattr(self, "num_global_experts", None) or getattr(self, "num_experts", gate_up_proj.shape[0])
        use_fused = fused and flat_hidden.device.type == "npu"
        permuted, row_ids = permute(flat_hidden, top_k_index.to(torch.int32), use_eager=not use_fused)
        if use_fused:
            counts = get_num_global_tokens_per_local_expert(top_k_index, num_experts)
        else:
            counts = torch.bincount(top_k_index.reshape(-1), minlength=num_experts)
        projected = experts_computation(
            permuted,
            counts,
            gate_up_proj,
            down_proj,
            fused=use_fused,
            act_limit=getattr(self, "limit", None),
            act_alpha=getattr(self, "alpha", None),
            quant_config=getattr(self, "_quant_config", None),
            weight_owner=self,
        )
        restored = unpermute(projected, row_ids, probs=top_k_weights, use_eager=not use_fused)
        return restored.view(*hidden_states_shape)

    return local_experts_forward


def bind_experts_forward(
    expert_modules: list[torch.nn.Module],
    *,
    ep_group: torch.distributed.ProcessGroup | None = None,
    ep_plan: EPPlanConfig | None = None,
    device: torch.device | str | None = None,
    quantization_options: dict[str, object] | None = None,
    reuse_dispatch_splits: bool = True,
) -> list[tuple[torch.nn.Module, bool, object]]:
    """Reversibly bind FSDPTurbo's EP or local expert forward without resharding weights."""
    ep_size = torch.distributed.get_world_size(ep_group) if ep_group is not None else 1
    ep_rank = torch.distributed.get_rank(ep_group) if ep_group is not None and ep_size > 1 else 0
    dispatch_policy = DispatchSplitPolicy(enabled=reuse_dispatch_splits)
    saved: list[tuple[torch.nn.Module, bool, object]] = []

    for module in expert_modules:
        target_device = device
        if target_device is None:
            local_weight = (
                module.gate_up_proj.to_local() if isinstance(module.gate_up_proj, DTensor) else module.gate_up_proj
            )
            target_device = local_weight.device
        prepare_expert_modules(
            [module],
            ep_size=ep_size,
            ep_rank=ep_rank,
            device=target_device,
            dispatch_split_policy=dispatch_policy,
            quantization_options=quantization_options,
        )
        had_instance_forward = "forward" in module.__dict__
        saved.append((module, had_instance_forward, module.__dict__.get("forward")))
        device_type = target_device.type if isinstance(target_device, torch.device) else str(target_device)
        use_fused = device_type.startswith("npu")
        if ep_group is not None and ep_size > 1:
            effective_plan = ep_plan or EPPlanConfig(
                dispatcher="all2all",
                use_fused_ops=use_fused,
                use_swiglu=True,
                reuse_dispatch_splits=reuse_dispatch_splits,
            )
            forward_fn = get_experts_forward_fn(
                ep_group=ep_group,
                ep_plan=effective_plan,
                dispatcher=effective_plan.dispatcher,
                module=module,
            )
        else:
            forward_fn = get_local_experts_forward_fn(fused=use_fused)
        module.forward = types.MethodType(forward_fn, module)

    return saved


def restore_experts_forward(saved: list[tuple[torch.nn.Module, bool, object]]) -> None:
    """Restore original ``forward`` attributes saved by :func:`bind_experts_forward`."""
    for module, had_instance_forward, previous_forward in saved:
        if had_instance_forward:
            module.__dict__["forward"] = previous_forward
        else:
            module.__dict__.pop("forward", None)
    saved.clear()


def get_ep_modules(modules: torch.nn.Module, plan: EPPlanConfig):
    ep_modules = []
    for plan_name in plan.apply_modules:
        for name, module in modules.named_modules():
            if module_name_match(plan_name, name):
                print_rank(logger.debug, f'[Expert Parallel]: Apply ep to module <{name}>')
                if module not in ep_modules:
                    ep_modules.append(module)
    if len(ep_modules) == 0:
        raise RuntimeError(f'[Expert Parallel] No module named {plan} or not be ModuleList')
    return ep_modules


def prepare_distribute_input_fn(module, inputs, device_mesh):
    inputs = list(inputs)
    for idx, input_tensor in enumerate(inputs):
        if not isinstance(input_tensor, DTensor):
            input_tensor = DTensor.from_local(input_tensor, device_mesh, (Replicate(),), run_check=False)
            inputs[idx] = input_tensor
    return (*inputs,)


def prepare_distribute_output_fn(module, outputs, device_mesh):
    return outputs.to_local()


def distribute_expert_weight(module_name, module, ep_mesh):
    placements = [Shard(0)]
    for name, param in module.named_parameters(recurse=False):
        local_shape, global_offset = compute_local_shape_and_global_offset(param.shape, ep_mesh, placements)
        slices = [slice(offset, offset + size) for offset, size in zip(global_offset, local_shape)]
        dist_param = torch.nn.Parameter(DTensor.from_local(param[tuple(slices)].detach().clone(), ep_mesh, placements))
        module.register_parameter(name, dist_param)

    for name, children_module in module.named_children():
        distribute_expert_weight(name, children_module, ep_mesh)


def distribute_experts_module(module: torch.nn.Module, ep_mesh: DeviceMesh):
    return distribute_module(
        module=module,
        device_mesh=ep_mesh,
        partition_fn=distribute_expert_weight,
    )


def get_experts_forward_fn(
    ep_group: torch.distributed.ProcessGroup,
    ep_plan: EPPlanConfig,
    dispatcher: str = "all2all",
    module: torch.nn.Module | None = None,
) -> Callable:
    """Wrap the initially converted expert compute method with the selected EP transport."""
    if module is not None and getattr(module, "_quant_config", None) is not None:
        if not callable(getattr(module, "experts_forward", None)):
            raise RuntimeError("Quantized experts must provide experts_forward before EP setup.")
        if dispatcher == "mc2":
            raise ValueError("MC2 fused GEMMs do not support quantized experts; use all2all, allgather or chunkmoe.")

    def experts_forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
        dispatch_fn: Callable = None,
        use_swiglu: bool = True,
        dispatch_overlap: Callable[[], None] | None = None,
        combine_overlap: Callable[[], None] | None = None,
        **kwargs,
    ):
        top_k_index, top_k_weights = normalize_expert_args(top_k_index, top_k_weights)
        hidden_states_shape = hidden_states.shape
        hidden_dim = getattr(self, "hidden_dim", None)
        hidden_dim = hidden_states.shape[-1] if hidden_dim is None else hidden_dim
        hidden_states = hidden_states.reshape(-1, hidden_dim)

        if ep_plan.fixed_router:
            top_k_index, top_k_weights = fixed_router_for_debug(top_k_index, top_k_weights, self.num_global_experts)

        gate_up_proj = self.gate_up_proj.to_local() if isinstance(self.gate_up_proj, DTensor) else self.gate_up_proj
        down_proj = self.down_proj.to_local() if isinstance(self.down_proj, DTensor) else self.down_proj
        act_limit = self.limit if hasattr(self, 'limit') else None
        act_alpha = self.alpha if hasattr(self, 'alpha') else None
        # the definition of situ of some models (e.g. kimi) is different from default, which should redefine this function.
        act_fn = None if use_swiglu else self.act_fn

        quant_config = getattr(self, '_quant_config', None)

        seq_mask = kwargs.get('seq_mask', None)
        if SKIP_MOE_PAD_TOKENS:
            if seq_mask is None:
                raise ValueError("seq_mask must be provided when skip_moe_pad_tokens is enabled.")
            seq_mask = seq_mask.view(-1)
            pad_indices = seq_mask == 0
            nonpad_indices = ~pad_indices
            original_hidden_states = hidden_states
            hidden_states = original_hidden_states[nonpad_indices, :]
            pad_hidden_states = original_hidden_states[pad_indices, :]
            top_k_index = top_k_index[nonpad_indices, :]
            top_k_weights = top_k_weights[nonpad_indices, :]

        hidden_states = dispatch_fn(
            hidden_states,
            top_k_index,
            top_k_weights,
            (gate_up_proj, down_proj),
            self.num_global_experts,
            self.expert_ids_per_ep_rank,
            ep_group,
            fused=ep_plan.use_fused_ops,
            act_fn=act_fn,
            act_limit=act_limit,
            act_alpha=act_alpha,
            ep_balance_strategy=getattr(self, "ep_balance_strategy", None),
            quant_config=quant_config,
            expert_module=self,
            ep_plan=ep_plan,
            dispatch_overlap=dispatch_overlap,
            combine_overlap=combine_overlap,
        )

        if SKIP_MOE_PAD_TOKENS:
            result = torch.zeros_like(original_hidden_states)
            result[nonpad_indices, :] = hidden_states
            result[pad_indices, :] = pad_hidden_states
            hidden_states = result
        return hidden_states.view(*hidden_states_shape)

    def get_dispatch_experts_forward_fn(dispatch_fn):
        return partial(experts_forward, dispatch_fn=dispatch_fn, use_swiglu=ep_plan.use_swiglu)

    forward_fn = None
    if isinstance(dispatcher, Callable):
        forward_fn = partial(dispatcher, ep_group)  # Note: keep original interface, should deprecate
    elif isinstance(dispatcher, str) and dispatcher.startswith('custom_'):
        method_name = dispatcher.removeprefix('custom_')

        def custom_ep_forward(self, hidden_states, top_k_index, top_k_weights):
            method = getattr(self, method_name, None)
            if not callable(method):
                raise RuntimeError(
                    f'EP dispatcher requires {type(self).__name__}.{method_name} to be a callable method.'
                )
            dispatch_kwargs = {}
            if method_name in ("ep_forward_eager", "ep_forward_fused") and hasattr(
                getattr(self, "_quant_config", None), "dispatch_preprocess_fn"
            ):
                dispatch_kwargs = dict(
                    dispatch_preprocess_fn=dispatch_preprocess,
                    alltoall_dispatch_fn=alltoall_dispatch,
                    alltoall_combine_fn=alltoall_combine,
                    fixed_router_fn=fixed_router_for_debug,
                )
            out = method(
                hidden_states,
                top_k_index,
                top_k_weights,
                ep_group=ep_group,
                fixed_router=ep_plan.fixed_router,
                **dispatch_kwargs,
            )
            record_last_expert_a2a_event(self, torch.accelerator.current_stream().record_event())
            return out

        forward_fn = custom_ep_forward
    elif isinstance(dispatcher, str) and dispatcher == 'domino':
        forward_fn = get_domino_experts_forward_fn(ep_group, fixed_router=ep_plan.fixed_router)
    elif isinstance(dispatcher, str):
        dispatch_fn = None
        if dispatcher == 'all2all':
            dispatch_fn = all2all_experts_forward_fn
        elif dispatcher == 'mc2':
            dispatch_fn = mc2_experts_forward_fn
        elif dispatcher == 'chunkmoe':
            dispatch_fn = chunkmoe_experts_forward_fn
        elif dispatcher == 'allgather':
            dispatch_fn = all_gather_experts_forward_fn
        if dispatch_fn is not None:
            forward_fn = get_dispatch_experts_forward_fn(dispatch_fn)

    if forward_fn is None:
        raise RuntimeError(f'Unsupported dispatcher {dispatcher}.')

    return forward_fn
