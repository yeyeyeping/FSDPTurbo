"""Model wiring tests for DeepSeek-V4.1 mHC and Engram backends."""

import importlib.util
import sys
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch.nn.functional as F
from torch import nn

from fsdp_turbo.models.deepseek.deepseek_v41 import mhc
from fsdp_turbo.models.deepseek.deepseek_v41.model_args import ModelArgs
from fsdp_turbo.ops import registry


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
            DispatchOverlapExperts=PlaceholderModule,
        ),
        f"{package_name}.model_args": _module(
            f"{package_name}.model_args",
            ModelArgs=ModelArgs,
        ),
        f"{package_name}.mhc": mhc,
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
    spec = importlib.util.spec_from_file_location(f"{package_name}.layers_backends_test", path)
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
    args = ModelArgs(dim=1024, engram_gate_impl=implementation)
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
    args = ModelArgs(dim=dim, hc_mult=hc_mult, engram_gate_impl="tilekernels")

    with pytest.raises(ValueError, match=message):
        layers.Block(3, args, SimpleNamespace(layer_ids=[3]))


def test_block_mhc_post_preserves_arguments_and_parameter_ownership(layers_module, monkeypatch):
    layers, _ = layers_module
    implementation = Mock(return_value=object())
    monkeypatch.setitem(registry._BACKEND_REGISTRY, "mhc_post", {"eager": {"*": implementation}})
    monkeypatch.setattr(registry, "_OPS_BACKEND_CONFIG", {})
    monkeypatch.setattr(registry, "_CALLABLE_CACHE", {})
    registry.set_ops_backend_config({"mhc_post": "eager"})
    block = SimpleNamespace(mhc_post=mhc.MHCPost())
    inputs = tuple(object() for _ in range(4))
    assert layers.Block.hc_post(block, *inputs) is implementation.return_value
    implementation.assert_called_once_with(*inputs)
    assert block.mhc_post.state_dict() == {}


@pytest.mark.parametrize(
    "selections,expected",
    [({}, "eager"), ({"partial_rope": None}, "eager"), ({"partial_rope": "triton"}, "triton")],
)
def test_model_args_preserves_partial_rope_default_and_copies_selections(selections, expected):
    original = selections.copy()
    args = ModelArgs(ops=selections)
    assert args.ops == {**selections, "partial_rope": expected}
    assert args.ops is not selections
    assert selections == original
