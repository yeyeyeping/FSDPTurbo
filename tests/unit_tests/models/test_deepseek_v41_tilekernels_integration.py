"""Model wiring tests for the DeepSeek-V4.1 TileKernels backends."""

import importlib.util
import sys
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch.nn.functional as F
from torch import nn


def _module(name, **attributes):
    module = ModuleType(name)
    module.__dict__.update(attributes)
    return module


@pytest.fixture(name="layers_module")
def fixture_layers_module(monkeypatch):
    """Load the real layers module without importing unrelated model families."""
    root = Path(__file__).parents[3]
    package_paths = {
        "fsdp_turbo.models": root / "fsdp_turbo/models",
        "fsdp_turbo.models.deepseek": root / "fsdp_turbo/models/deepseek",
        "fsdp_turbo.models.deepseek.deepseek_v41": root / "fsdp_turbo/models/deepseek/deepseek_v41",
    }
    for name, path in package_paths.items():
        package = ModuleType(name)
        package.__path__ = [str(path)]
        monkeypatch.setitem(sys.modules, name, package)

    package_name = "fsdp_turbo.models.deepseek.deepseek_v41"

    class Engram(nn.Module):
        def __init__(self, *_args):
            super().__init__()

    class TileKernelsEngram(nn.Module):
        def __init__(self, *_args):
            super().__init__()

    class FusedEngram(nn.Module):
        def __init__(self, *_args):
            super().__init__()

    class PlaceholderModule(nn.Module):
        def __init__(self, *_args):
            super().__init__()

    def silu_mul(gate, up):
        return F.silu(gate) * up

    dependencies = {
        f"{package_name}.activation": _module(
            f"{package_name}.activation",
            limited_swiglu=Mock(),
            silu_mul=silu_mul,
        ),
        f"{package_name}.engram": _module(
            f"{package_name}.engram",
            Engram=Engram,
            EngramLayout=object,
        ),
        f"{package_name}.experts": _module(
            f"{package_name}.experts",
            DeepSeekV41Experts=PlaceholderModule,
        ),
        f"{package_name}.model_args": _module(
            f"{package_name}.model_args",
            ModelArgs=object,
        ),
        f"{package_name}.runtime": _module(
            f"{package_name}.runtime",
            ContextParallelAttentionState=object,
            shared_attn=SimpleNamespace(chunk_window=lambda *_args: nullcontext()),
        ),
        f"{package_name}.utils": _module(
            f"{package_name}.utils",
            set_dtype=lambda _dtype: nullcontext(),
        ),
        f"{package_name}.tilekernels_engram": _module(
            f"{package_name}.tilekernels_engram",
            TileKernelsEngram=TileKernelsEngram,
        ),
        f"{package_name}.fused_engram": _module(
            f"{package_name}.fused_engram",
            FusedEngram=FusedEngram,
        ),
    }
    for name, module in dependencies.items():
        monkeypatch.setitem(sys.modules, name, module)

    path = package_paths[package_name] / "layers.py"
    spec = importlib.util.spec_from_file_location(f"{package_name}.layers_tilekernels_test", path)
    assert spec is not None and spec.loader is not None
    layers = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(layers)
    return layers, {"eager": Engram, "pypto": FusedEngram, "tilekernels": TileKernelsEngram}


@pytest.mark.parametrize("implementation", ["eager", "pypto", "tilekernels"])
def test_block_selects_engram_implementation(layers_module, monkeypatch, implementation):
    layers, backends = layers_module

    class PlaceholderModule(nn.Module):
        def __init__(self, *_args):
            super().__init__()

    monkeypatch.setattr(layers.Block, "attention_cls", PlaceholderModule)
    monkeypatch.setattr(layers, "MoE", PlaceholderModule)
    layout = SimpleNamespace(layer_ids=[3], max_ngram_size=2, n_heads=1, head_dim=128)
    common_args = {
        "norm_eps": 1e-6,
        "dim": 1024,
        "hc_mult": 4,
        "hc_sinkhorn_iters": 20,
        "hc_eps": 1e-6,
        "use_fused_mhc": False,
    }

    args = SimpleNamespace(
        **common_args,
        tilekernels={"tilekernels_mhc_post": False},
        engram_gate_impl=implementation,
    )
    assert isinstance(layers.Block(3, args, layout).engram, backends[implementation])
    assert layers.Block(2, args, layout).engram is None
    assert layers.Block(3, args).engram is None


@pytest.mark.parametrize(
    ("hc_mult", "dim", "message"),
    [
        (2, 256, "requires hc_mult=4"),
        (4, 384, "dim to be divisible by 256"),
    ],
)
def test_block_validates_tilekernels_engram_shape(layers_module, monkeypatch, hc_mult, dim, message):
    layers, _ = layers_module

    class PlaceholderModule(nn.Module):
        def __init__(self, *_args):
            super().__init__()

    monkeypatch.setattr(layers.Block, "attention_cls", PlaceholderModule)
    monkeypatch.setattr(layers, "MoE", PlaceholderModule)
    args = SimpleNamespace(
        norm_eps=1e-6,
        dim=dim,
        hc_mult=hc_mult,
        hc_sinkhorn_iters=20,
        hc_eps=1e-6,
        use_fused_mhc=False,
        tilekernels={"tilekernels_mhc_post": False},
        engram_gate_impl="tilekernels",
    )

    with pytest.raises(ValueError, match=message):
        layers.Block(3, args, SimpleNamespace(layer_ids=[3]))
