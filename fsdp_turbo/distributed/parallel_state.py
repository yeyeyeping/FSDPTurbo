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
import types
import logging
from dataclasses import dataclass, asdict, fields
from functools import reduce
from typing import Optional

import torch
from torch.distributed import ProcessGroup
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh

from fsdp_turbo.fsdp_turbo_config import FSDPTurboConfig
from fsdp_turbo.utils.log import print_rank
from fsdp_turbo.utils.device import get_accelerator_name
from fsdp_turbo.utils.env import get_local_rank

logger = logging.getLogger(__name__)


class Singleton(type):
    _instances = {}

    def __call__(cls, *args, **kwargs):
        if cls not in cls._instances:
            cls._instances[cls] = super().__call__(*args, **kwargs)
        return cls._instances[cls]


def get_last_mesh_dim(mesh_shape):
    last_mesh = torch.distributed.get_world_size()

    for shape in mesh_shape:
        if last_mesh % shape != 0:
            raise AssertionError("World size is not divisible by mesh group {}".format(mesh_shape))
        last_mesh //= shape
    return last_mesh


def init_parallel_state(config: FSDPTurboConfig):
    field_names = {field.name for field in fields(ParallelState)}
    parallel_state_config = {k: v for k, v in asdict(config.distributed).items() if k in field_names}
    return ParallelState(**parallel_state_config)


@dataclass
class ParallelState(metaclass=Singleton):
    data_parallel_size: int = 1
    fully_shard_parallel_size: int = 1
    tensor_parallel_size: int = 1
    kv_allgather_parallel_size: int = 1
    kcp_parallel_size: int = 1
    ulysses_parallel_size: int = 1
    context_data_parallel_size: int = 1

    expert_parallel_size: int = 1
    expert_fully_shard_parallel_size: int = 1
    expert_data_parallel_size: int = 1

    vocab_parallel_size: int = 1
    vocab_fully_shard_parallel_size: Optional[int] = None
    vocab_data_parallel_size: int = 1

    device_mesh_map: dict[str, DeviceMesh] = None
    split_com_groups: bool = False
    kda_p2p_parallel_size: int = 1

    def __post_init__(self):
        from fsdp_turbo.utils.device import set_accelerator_compatible

        device_backend = set_accelerator_compatible()
        if not torch.distributed.is_initialized():
            device = get_accelerator_name()  # 'npu' | 'cuda'
            torch.distributed.init_process_group(backend=f"cpu:gloo,{device}:{device_backend}")
        if self.device_mesh_map is None:
            self.device_mesh_map = dict()

        # create DP/FSDP/TP groups (cp and ulysses are separated into their own mesh)
        self.data_parallel_size = self._create_mesh(
            ('dp', 'fsdp', 'tp'),
            (self.fully_shard_parallel_size, self.tensor_parallel_size),
        )

        # create EP_DP/EP groups
        self.expert_data_parallel_size = self._create_mesh(
            ('edp', 'efsdp', 'ep'),
            (self.expert_fully_shard_parallel_size, self.expert_parallel_size),
        )

        # create VDP/VFSDP/VP groups — vocabulary weights use an independent
        # mesh so VP can coexist with EP.
        if self.vocab_fully_shard_parallel_size is None:
            self.vocab_fully_shard_parallel_size = get_last_mesh_dim(
                (self.vocab_data_parallel_size, self.vocab_parallel_size)
            )
        self.vocab_data_parallel_size = self._create_mesh(
            ('vdp', 'vfsdp', 'vp'),
            (self.vocab_fully_shard_parallel_size, self.vocab_parallel_size),
        )

        state_size = max(self.kcp_parallel_size, self.kda_p2p_parallel_size)
        state_axis = "kda_p2p" if self.kda_p2p_parallel_size > 1 else "kcp_state"
        if state_size > 1 and self.kv_allgather_parallel_size > 1:
            raise ValueError("KDA state CP and KV-AllGather cannot be enabled together.")

        if state_size > 1:
            # U is the inner axis: cp_rank = k_rank * U + u_rank.
            self.context_data_parallel_size = self._create_mesh(
                ('data', 'kvallgather', state_axis, 'ulysses', 'ctp'),
                (
                    self.kv_allgather_parallel_size,
                    state_size,
                    self.ulysses_parallel_size,
                    self.tensor_parallel_size,
                ),
            )
            self.add_sub_device_mesh((state_axis, 'ulysses'), 'cp_2d', flatten=False)
            self.add_sub_device_mesh((state_axis, 'ulysses'), 'cp')
            if self.kcp_parallel_size > 1:
                # Model input sharding uses the complete KCP strategy domain.
                self.device_mesh_map['kcp'] = self.device_mesh_map['cp']
                self.add_method('kcp')
        else:
            self.context_data_parallel_size = self._create_mesh(
                ('data', 'kvallgather', 'ulysses', 'ctp'),
                (self.kv_allgather_parallel_size, self.ulysses_parallel_size, self.tensor_parallel_size),
            )
            self.add_sub_device_mesh(('kvallgather', 'ulysses'), 'cp')
        # Flatten the HSDP sub-mesh to 1D when the replicate dim (dp/edp) is
        # 1, so FSDP2 takes the pure FSDP path and avoids HSDP's extra memory.
        self.add_sub_device_mesh(('dp', 'fsdp'), 'dp_fsdp', flatten=self.data_parallel_size == 1)
        self.add_sub_device_mesh(('edp', 'efsdp'), 'edp_efsdp', flatten=self.expert_data_parallel_size == 1)
        self.add_sub_device_mesh(('vdp', 'vfsdp'), 'vdp_vfsdp', flatten=self.vocab_data_parallel_size == 1)

        print_rank(logger.info, f'Parallel state initialized:\n{self.__str__()}')

    def _create_mesh(self, mesh_dim_names, mesh_shape):
        """Create a device mesh with an auto-computed leading dimension.

        The first dimension in mesh_dim_names is computed as
        world_size // product(mesh_shape) and prepended to mesh_shape.

        Args:
            mesh_dim_names: Tuple of mesh dimension names, e.g. ('dp', 'fsdp', 'tp').
            mesh_shape: Tuple of sizes for all dimensions except the first,
                        e.g. (fsdp_size, tp_size).

        Returns:
            The size of the auto-computed leading dimension.
        """
        first_dim_size = get_last_mesh_dim(mesh_shape)
        full_shape = (first_dim_size,) + mesh_shape
        self.add_device_mesh_groups(mesh_dim_names, full_shape)
        return first_dim_size

    def __str__(self):
        sep = '=' * 60
        lines = [
            sep,
            f'{"Parallel State":^60}',
            sep,
            f'  {"Mesh":<10} {"Enabled":<10} {"Group Size":<12} {"Rank":<8} Device Mesh',
            '-' * 60,
        ]
        for name, _ in self.device_mesh_map.items():
            enable = self.is_group_enable(name)
            size = self.get_group_size(name)
            rank = self.get_rank(name)
            mesh = self.get_device_mesh(name)
            lines.append(f'  {name:<10} {str(enable):<10} {str(size):<12} {str(rank):<8} {mesh}')
        lines.append(sep)
        return '\n'.join(lines)

    @property
    def is_initialized(self) -> bool:
        return torch.distributed.is_initialized()

    @property
    def world_size(self) -> int:
        return 1 if not self.is_initialized else torch.distributed.get_world_size()

    @property
    def local_rank(self) -> int:
        return get_local_rank()

    @property
    def global_rank(self) -> int:
        return -1 if not self.is_initialized else torch.distributed.get_rank()

    def is_group_enable(self, mesh_name: str) -> bool:
        if mesh_name in self.device_mesh_map:
            # Enabled if any dimension is replicated (> 1).
            sizes = self.get_group_size(mesh_name)
            if isinstance(sizes, (list, tuple)):
                return any(size > 1 for size in sizes)
            return sizes > 1
        else:
            return False

    def get_group(self, mesh_name: str) -> torch.distributed.ProcessGroup | list[torch.distributed.ProcessGroup]:
        """Return the process group(s) of a registered mesh.

        For meshes registered under their own dimension name (e.g. 'tp',
        'cp') a single ProcessGroup is returned.  For sub-meshes that keep
        their original dimensions (e.g. the 2D 'dp_fsdp'/'edp_efsdp' mesh)
        one group per dimension is returned in a list, i.e. the group the
        current rank belongs to along each dimension (dp group, fsdp group,
        ...). The legacy 'kcp' alias covers the complete CP domain; the
        'kcp_state' dimension is its state group. Hybrid P2P uses the
        independent 'kda_p2p' dimension for its P2P state group.
        """
        if mesh_name in self.device_mesh_map:
            mesh = self.device_mesh_map[mesh_name]
            if mesh.ndim == 1:
                return mesh.get_group()
            if mesh_name in mesh.mesh_dim_names:
                return mesh.get_group(mesh_name)
            return [mesh.get_group(dim) for dim in mesh.mesh_dim_names]
        else:
            raise RuntimeError(f"Mesh group {mesh_name} not found.")

    def get_group_size(self, mesh_name: str) -> int | list[int]:
        """Return the group size(s) of a registered mesh.

        Mirrors ``get_group``: a single int for meshes registered under
        their own name, a list of ints (one per dimension) for multi-dim
        sub-meshes.
        """
        if mesh_name in self.device_mesh_map:
            mesh = self.device_mesh_map[mesh_name]
            if mesh.ndim == 1:
                return mesh.size()
            if mesh_name in mesh.mesh_dim_names:
                return torch.distributed.get_world_size(mesh.get_group(mesh_name))
            return [mesh.size(dim) for dim in range(mesh.ndim)]
        else:
            raise RuntimeError(f"Mesh group {mesh_name} not found.")

    def get_rank(self, mesh_name: str) -> int | list[int]:
        """Return the local rank(s) of a registered mesh.

        Mirrors ``get_group``: a single int for meshes registered under
        their own name, a list of ints (one per dimension) for multi-dim
        sub-meshes.
        """
        if mesh_name in self.device_mesh_map:
            mesh = self.device_mesh_map[mesh_name]
            if mesh.ndim == 1:
                return mesh.get_local_rank()
            if mesh_name in mesh.mesh_dim_names:
                return mesh.get_local_rank(mesh_name)
            return [mesh.get_local_rank(dim) for dim in range(mesh.ndim)]
        else:
            raise RuntimeError(f"Mesh group {mesh_name} not found.")

    def get_device_mesh(self, mesh_name: str):
        if mesh_name in self.device_mesh_map:
            mesh = self.device_mesh_map[mesh_name]
            if mesh_name in mesh.mesh_dim_names:
                return mesh[mesh_name]
            return mesh
        else:
            raise RuntimeError(f"Mesh group {mesh_name} not found.")

    def add_method(self, mesh_name):
        def get_methods(name):
            def is_enable_method(self):
                return self.is_group_enable(name)

            def get_group_method(self):
                return self.get_group(name)

            def get_size_method(self):
                return self.get_group_size(name)

            def get_rank_method(self):
                return self.get_rank(name)

            def get_mesh_method(self):
                return self.get_device_mesh(name)

            return is_enable_method, get_group_method, get_size_method, get_rank_method, get_mesh_method

        is_enable, get_group, get_size, get_rank, get_mesh = get_methods(mesh_name)
        setattr(self, 'is_{}_enable'.format(mesh_name), types.MethodType(is_enable, self))
        setattr(self, 'get_{}_group'.format(mesh_name), types.MethodType(get_group, self))
        setattr(self, 'get_{}_group_size'.format(mesh_name), types.MethodType(get_size, self))
        setattr(self, 'get_{}_rank'.format(mesh_name), types.MethodType(get_rank, self))
        setattr(self, 'get_{}_device_mesh'.format(mesh_name), types.MethodType(get_mesh, self))

    def add_device_mesh_groups(self, mesh_dim_names: tuple[str, ...], mesh_shape: tuple[int, ...]) -> None:
        """Register a mesh, optionally creating independent groups for its dimensions.

        With split_com_groups enabled, dimensions are created in the same order
        on every rank. Groups within each dimension are disjoint, allowing
        member-local initialization. Otherwise use the original DeviceMesh setup.
        """
        if reduce(lambda a, b: a * b, mesh_shape) != torch.distributed.get_world_size():
            raise AssertionError(
                f"Mesh groups {mesh_shape}({reduce(lambda a, b: a * b, mesh_shape)}) "
                f"!= world size({torch.distributed.get_world_size()})"
            )

        device_type = get_accelerator_name()
        if not self.split_com_groups:
            device_mesh = init_device_mesh(
                device_type=device_type, mesh_shape=mesh_shape, mesh_dim_names=mesh_dim_names
            )
        else:
            rank = torch.distributed.get_rank()
            rank_mesh = torch.arange(torch.distributed.get_world_size(), device='cpu').reshape(mesh_shape)
            dimension_groups = []
            for dimension, dimension_size in enumerate(mesh_shape):
                rank_partitions = rank_mesh.movedim(dimension, -1).reshape(-1, dimension_size).tolist()
                ranks = next(partition for partition in rank_partitions if rank in partition)
                dimension_groups.append(
                    torch.distributed.new_group(
                        ranks=ranks,
                        backend=torch.distributed.get_backend(),
                        use_local_synchronization=True,
                    )
                )
            device_mesh = DeviceMesh.from_group(
                dimension_groups,
                device_type=device_type,
                mesh=rank_mesh,
                mesh_dim_names=mesh_dim_names,
            )
            group_names = ', '.join(
                f'{name}={group.group_name}' for name, group in zip(mesh_dim_names, dimension_groups)
            )
            print_rank(logger.info, f'Created independent mesh groups: {group_names}')

        for mesh_name in mesh_dim_names:
            self.device_mesh_map[mesh_name] = device_mesh
            self.add_method(mesh_name)

    def add_sub_device_mesh(self, mesh_dim_names: tuple[str, ...], new_mesh_name: str, flatten: bool = True) -> None:
        """Register a flattened mesh or a view, honoring split_com_groups.

        Args:
            mesh_dim_names: Existing dimensions, in their intended rank order.
            new_mesh_name: Name used to register and access the result.
            flatten: If True, flatten to a 1D mesh. With split_com_groups enabled,
                force a fresh process group while retaining the root topology.
                Otherwise retain the original named dimensions and their groups
                as a view of the parent topology.
        """
        device_mesh = self.device_mesh_map[mesh_dim_names[0]]
        sub_mesh = device_mesh[tuple(mesh_dim_names)]
        if flatten:
            # Keep the root layout for FSDP to concatenate this mesh with EP/TP.
            # An explicit backend bypasses DeviceMesh's default WORLD-group reuse.
            flatten_options = {'backend_override': torch.distributed.get_backend()} if self.split_com_groups else {}
            flattened_mesh = sub_mesh._flatten(mesh_dim_name=new_mesh_name, **flatten_options)
            self.device_mesh_map[new_mesh_name] = flattened_mesh
            if self.split_com_groups:
                group = flattened_mesh.get_group()
                print_rank(logger.info, f'Created independent flattened group: {new_mesh_name}={group.group_name}')
        else:
            self.device_mesh_map[new_mesh_name] = sub_mesh
        self.add_method(new_mesh_name)

    def update_device_mesh_map(self, device_mesh_map: dict[str, DeviceMesh | ProcessGroup]):
        """Update registered device meshes with user-provided ones at runtime.

        Args:
            device_mesh_map: Mapping from mesh name to a DeviceMesh or a
                ProcessGroup. A ProcessGroup is wrapped into a 1D DeviceMesh
                whose dimension is named after the mesh name, reusing the
                existing group without creating new communicators. Only the
                given names are updated; all other registered meshes stay
                unchanged.
        """
        for mesh_name, mesh in device_mesh_map.items():
            if isinstance(mesh, ProcessGroup):
                mesh = DeviceMesh.from_group(mesh, device_type=get_accelerator_name(), mesh_dim_names=(mesh_name,))
            elif not isinstance(mesh, DeviceMesh):
                raise TypeError(f"Mesh '{mesh_name}' must be a DeviceMesh or ProcessGroup, got {type(mesh).__name__}.")
            self.device_mesh_map[mesh_name] = mesh
            self.add_method(mesh_name)
        print_rank(logger.info, f'Updated device meshes: {", ".join(device_mesh_map)}')


def get_parallel_state() -> ParallelState:
    return ParallelState()
