"""Eight-rank host VP parity test; launch with torchrun and a shared empty checkpoint directory."""

import argparse
from pathlib import Path

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch import nn
from torch.distributed.device_mesh import init_device_mesh

from fsdp_turbo.distributed.vocab_parallel import (
    host_vocab_row_grads,
    vocab_parallelize_modules,
    vocab_fully_shard_modules,
)
from fsdp_turbo.optimizer.cpu_sparse_optimizer import VocabSparseAdam
from fsdp_turbo.fsdp_turbo_config import DistributedConfig, FSDPTurboConfig, OptimizerConfig, VPPlanConfig
from fsdp_turbo.training.clip_grads import clip_grad_norm
from fsdp_turbo.distributed.vocab_parallel.vocab_optimizer import VocabOptimizer
from fsdp_turbo.utils.env import get_local_rank
from fsdp_turbo.utils.device import get_accelerator_name, set_accelerator_compatible


def main() -> None:
    """Compare forward, clipped gradients, optimizer updates and a DCP restart."""
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--sparse-only", action="store_true")
    parser.add_argument("--prefetch", action="store_true")
    parser.add_argument("--split", action="store_true")
    parser.add_argument("--replicas", type=int, default=1)
    args = parser.parse_args()
    backend = set_accelerator_compatible()
    device = get_accelerator_name()
    torch.accelerator.set_device_index(get_local_rank())
    dist.init_process_group(backend=f"cpu:gloo,{device}:{backend}")
    world, rank = dist.get_world_size(), dist.get_rank()
    topology = init_device_mesh(device, (args.replicas, world // args.replicas), mesh_dim_names=("vdp", "vp"))
    mesh = topology["vp"]
    size, width = 2 * world + 1, 8
    reference = nn.Embedding(size, width, sparse=True)
    with torch.no_grad():
        reference.weight.copy_(torch.arange(size * width).view(size, width) / 100)
    if args.sparse_only:
        with torch.no_grad():
            reference.weight.copy_(reference.weight.bfloat16().float())
    oracle = torch.optim.SparseAdam(reference.parameters(), lr=0.01)
    if args.sparse_only:
        oracle.state[reference.weight].update(
            step=0,
            exp_avg=torch.zeros_like(reference.weight, dtype=torch.bfloat16),
            exp_avg_sq=torch.zeros_like(reference.weight, dtype=torch.bfloat16),
        )

    def build():
        model = nn.Module()
        initial = reference.weight.detach().clone()
        if args.sparse_only:
            initial = initial.bfloat16()
        model.table = nn.Embedding.from_pretrained(initial, freeze=False)
        model.clip_grad_norm_ = lambda *_: float("nan")
        if not args.sparse_only:
            model.bias = nn.Parameter(torch.zeros((), device=device))
        plan = VPPlanConfig(
            apply_modules=["table"], host_by_cpu=True, prefetch=args.prefetch or args.split, prefetch_split=args.split
        )
        config = FSDPTurboConfig(
            optimizer=OptimizerConfig(lr=0.01),
            distributed=DistributedConfig(
                vp_plan=plan,
                vocab_parallel_size=mesh.size(),
                vocab_data_parallel_size=args.replicas,
                vocab_fully_shard_parallel_size=1,
            ),
        )
        assert "table" in config.distributed.fsdp_plan.ignored_modules
        config.distributed.fsdp_plan.param_dtype = None
        config.distributed.fsdp_plan.output_dtype = None
        vocab_parallelize_modules(model, mesh, plan)
        vocab_fully_shard_modules(model, topology["vdp"], plan, config.distributed.fsdp_plan)
        assert model.table._vp_gradient_divide_factor == world
        sparse = VocabSparseAdam(
            [model.table.weight],
            row_grads=host_vocab_row_grads(model),
            lr=0.01,
            betas=(0.9, 0.999),
            eps=1e-8,
        )
        if args.sparse_only:
            return model, sparse
        return model, VocabOptimizer(torch.optim.AdamW([model.bias], lr=0.01), sparse)

    model, optimizer = build()
    for step in range(3):
        ids = torch.tensor([[r, r, size - 1, step] for r in range(world)])
        local_ids = ids[rank].to(device)
        value = model.table.vp_prefetch(local_ids)() if args.prefetch or args.split else model.table(local_ids)
        torch.testing.assert_close(value.float().cpu(), reference(ids[rank]))
        value.sum().backward()
        (reference(ids).sum() / world).backward()
        gradient = reference.weight.grad.coalesce()
        norm = torch.linalg.vector_norm(gradient.values().float()).item()
        measured = clip_grad_norm(model, max_norm=1.0)
        torch.testing.assert_close(torch.tensor(measured), torch.tensor(norm))
        gradient.values().mul_(1.0 / (norm + 1e-6))
        reference.weight.grad = gradient
        optimizer.step()
        oracle.step()
        if args.sparse_only:
            with torch.no_grad():
                reference.weight.copy_(reference.weight.bfloat16().float())
        local = model.table.weight.to_local()
        assert model.table.weight.size(0) == size
        chunk_rows = (size + mesh.size() - 1) // mesh.size()
        start = mesh.get_local_rank() * chunk_rows
        expected = reference.weight[start : start + chunk_rows]
        torch.testing.assert_close(local.float(), expected, atol=1e-6, rtol=0)
        optimizer.zero_grad()
        oracle.zero_grad()
        if step == 0:
            dcp.save(optimizer.dcp_state_dict(model), checkpoint_id=args.checkpoint)
            model, optimizer = build()
            with torch.no_grad():
                model.table.weight.to_local().zero_()
            state = optimizer.dcp_state_dict(model)
            dcp.load(state, checkpoint_id=args.checkpoint)
            optimizer.load_dcp_state_dict(state, model, strict=True)
            if args.sparse_only:
                assert optimizer.state[model.table.weight]["exp_avg"].dtype == model.table.weight.dtype
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
