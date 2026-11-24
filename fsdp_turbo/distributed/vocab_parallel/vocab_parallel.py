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
"""Vocabulary-parallel (VP) sharding for huge embedding tables.

The VP analogue of ``expert_parallel/expert_parallel.py``: a ``[vocab, dim]``
embedding weight is ``distribute_tensor``-sharded along the vocab dim
(dim 0, ``Shard(0)`` on the ``vp`` mesh) exactly like MoE experts are split
along the expert dim.  The vp group doubles as a data-parallel group (ranks
embed DIFFERENT tokens), so the module's ``forward`` is replaced with the
all-to-all dispatcher in ``vp_dispatcher``.
"""

import logging
import types
from functools import partial

import torch
from torch.distributed import DeviceMesh
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Replicate, Shard, distribute_tensor

from fsdp_turbo.fsdp_turbo_config import VPPlanConfig
from fsdp_turbo.utils.log import print_rank
from fsdp_turbo.utils.str_match import module_name_match

from .vocab_sparse_grad import VocabRowGrad
from .vp_dispatcher import _prepare_lookup, vocab_parallel_embedding_forward

logger = logging.getLogger(__name__)


def get_vp_modules(model: torch.nn.Module, plan: VPPlanConfig) -> list[torch.nn.Embedding]:
    """Resolve each configured embedding once, in plan order."""
    modules = []
    seen = set()
    for pattern in plan.apply_modules:
        matched = []
        for name, module in model.named_modules():
            if module_name_match(pattern, name):
                if not isinstance(module, torch.nn.Embedding):
                    raise TypeError(f"[Vocabulary Parallel] Module <{name}> must be nn.Embedding.")
                matched.append((name, module))
        if not matched:
            raise RuntimeError(f"[Vocabulary Parallel] No module matched pattern <{pattern}>.")
        for name, module in matched:
            if id(module) in seen:
                continue
            seen.add(id(module))
            print_rank(logger.info, f"[Vocabulary Parallel]: Apply VP to module <{name}>")
            modules.append(module)
    return modules


def _get_forward_fn(vp_group):
    def forward(module, input_ids):
        return vocab_parallel_embedding_forward(module, input_ids, vp_group)

    return forward


def vocab_parallelize_modules(
    model: torch.nn.Module,
    vp_mesh: DeviceMesh,
    plan: VPPlanConfig,
) -> torch.nn.Module:
    """Shard matched embedding weights along the vocabulary dimension."""
    vp_group = vp_mesh.get_group()
    vp_rank = torch.distributed.get_rank(vp_group)
    vp_size = torch.distributed.get_world_size(vp_group)

    host_mesh = None
    replica_group = None
    if plan.host_by_cpu:
        replicas = torch.distributed.get_world_size() // vp_size
        host_mesh = init_device_mesh("cpu", (replicas, 1, vp_size), mesh_dim_names=("vdp", "vfsdp", "vp"))
        if host_mesh.get_local_rank("vp") != vp_rank:
            raise ValueError("Host VP requires the same rank ordering as the vdp/vfsdp/vp vocabulary mesh.")
        replica_group = host_mesh.get_group("vdp")

    for module in get_vp_modules(model, plan):
        if isinstance(module.weight, DTensor):
            raise RuntimeError("[Vocabulary Parallel] Embedding weight is already distributed.")
        if module.max_norm is not None:
            raise ValueError("[Vocabulary Parallel] nn.Embedding.max_norm is not supported.")
        if module.scale_grad_by_freq:
            raise ValueError("[Vocabulary Parallel] nn.Embedding.scale_grad_by_freq is not supported.")
        if module.sparse:
            raise ValueError("[Vocabulary Parallel] Sparse embedding gradients are not supported.")
        local_rows = (module.num_embeddings + vp_size - 1) // vp_size
        start = vp_rank * local_rows
        weight = module.weight.detach()
        if host_mesh is not None:
            if module.padding_idx is not None or not module.weight.requires_grad:
                raise ValueError("Host VP requires a trainable embedding without padding_idx.")
            local_weight = torch.empty(
                (local_rows, module.embedding_dim),
                device="cpu",
                dtype=weight.dtype,
                pin_memory=vp_mesh.device_type != "cpu",
            )
            valid = max(0, min(local_rows, module.num_embeddings - start))
            if weight.is_meta:
                seed = torch.empty((), dtype=torch.int64).random_().item()
                generator = torch.Generator().manual_seed(seed ^ vp_rank)
                torch.nn.init.normal_(local_weight[:valid], generator=generator)
            else:
                local_weight[:valid].copy_(weight.narrow(0, min(start, module.num_embeddings), valid))
            local_weight[valid:].zero_()
            if replicas > 1:
                source = torch.distributed.get_global_rank(replica_group, 0)
                torch.distributed.broadcast(local_weight, src=source, group=replica_group)
            distributed_weight = DTensor.from_local(
                local_weight,
                host_mesh,
                [Replicate(), Replicate(), Shard(0)],
                run_check=False,
                shape=torch.Size((local_rows * vp_size, module.embedding_dim)),
                stride=(module.embedding_dim, 1),
            )
        elif weight.device.type != vp_mesh.device_type and not weight.is_meta:
            # Transfer only rows owned by this rank, including any physical tail padding.
            valid = max(0, min(local_rows, module.num_embeddings - start))
            local_weight = weight.narrow(0, min(start, module.num_embeddings), valid)
            if valid != local_rows:
                local_weight = torch.nn.functional.pad(local_weight, (0, 0, 0, local_rows - valid))
            local_weight = local_weight.to(vp_mesh.device_type)
            distributed_weight = DTensor.from_local(
                local_weight,
                vp_mesh,
                [Shard(0)],
                run_check=False,
                shape=torch.Size((local_rows * vp_size, module.embedding_dim)),
                stride=(module.embedding_dim, 1),
            )
        else:
            if local_rows * vp_size != module.num_embeddings:
                weight = torch.nn.functional.pad(weight, (0, 0, 0, local_rows * vp_size - module.num_embeddings))
            distributed_weight = distribute_tensor(weight, vp_mesh, [Shard(0)])
        module.register_parameter(
            "weight",
            torch.nn.Parameter(distributed_weight, requires_grad=module.weight.requires_grad),
        )
        if host_mesh is not None:
            module.weight._vp_row_grad = VocabRowGrad(
                local_weight.shape,
                vp_group,
                plan.device_merge,
                plan.async_offload,
                replica_group if replicas > 1 else None,
                plan.device_sort,
            )
            module._vp_plan = plan
            if plan.prefetch:
                module.vp_prefetch = partial(_prepare_lookup, module, vp_group=vp_group)
        module._vp_vocab_start_index = start
        module._vp_vocab_end_index = start + local_rows
        # V-FSDP normally applies the global gradient divisor during its
        # reduce-scatter. The pure-VP path overrides this when V-FSDP is a
        # singleton and therefore skipped.
        module._vp_gradient_divide_factor = 1.0
        module._vp_output_dtype = None
        module.forward = types.MethodType(_get_forward_fn(vp_group), module)

        local_shape = tuple(module.weight.to_local().shape)
        print_rank(
            logger.info,
            f"[Vocabulary Parallel]: rank={vp_rank}/{vp_size}, local weight shape={local_shape}, "
            f"vocab range=[{module._vp_vocab_start_index}, {module._vp_vocab_end_index})",
        )
    return model
