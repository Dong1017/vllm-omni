# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU regressions for the MiniMax-H3 QuACK BF16 gate and gate/up layout.

The GEMMs themselves need Hopper and ``quack``; these tests cover the decisions
that route a projection and the weight permutation the gated kernel relies on,
so a projection routed to the wrong kernel, or a weight permuted into the wrong
layout, fails without a GPU.
"""

import os

import pytest
import torch
from torch import nn

from vllm_omni.diffusion.data import DiffusionParallelConfig
from vllm_omni.diffusion.models.minimax_h3.ops import quack_bf16
from vllm_omni.quantization import quack_setup

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _fake_device(monkeypatch: pytest.MonkeyPatch, capability: tuple[int, int] | None) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: capability is not None)
    if capability is not None:
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: capability)


def _fake_quack(monkeypatch: pytest.MonkeyPatch, loaded: bool) -> None:
    monkeypatch.setattr(quack_bf16, "_gemm_interface", nn.Identity() if loaded else False)


@pytest.mark.parametrize(
    "capability, quack_available, expected",
    [
        ((9, 0), True, True),  # Hopper with quack: the supported configuration
        ((9, 0), False, False),  # Hopper without quack falls back to cuBLAS/Triton
        ((10, 0), True, False),  # Blackwell gathers its own kernels; not measured here
        ((12, 0), True, False),
        ((8, 9), True, False),
        (None, True, False),
    ],
)
def test_auto_gate_requires_hopper_and_quack(
    monkeypatch: pytest.MonkeyPatch,
    capability: tuple[int, int] | None,
    quack_available: bool,
    expected: bool,
) -> None:
    _fake_device(monkeypatch, capability)
    _fake_quack(monkeypatch, quack_available)
    options = quack_bf16.resolve_options({})
    assert options.gemm is expected
    assert options.out_proj is False


def test_explicit_enable_without_quack_stays_on_cublas(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_device(monkeypatch, (9, 0))
    _fake_quack(monkeypatch, False)
    assert quack_bf16.resolve_options({quack_bf16.GEMM_CONFIG: True}).gemm is False


def test_explicit_disable_wins_on_hopper(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_device(monkeypatch, (9, 0))
    _fake_quack(monkeypatch, True)
    assert quack_bf16.resolve_options({quack_bf16.GEMM_CONFIG: False}).gemm is False


def test_out_proj_requires_the_base_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_device(monkeypatch, (9, 0))
    _fake_quack(monkeypatch, True)
    options = quack_bf16.resolve_options({quack_bf16.OUT_PROJ_CONFIG: True})
    assert options.gemm is True
    assert options.out_proj is True

    _fake_quack(monkeypatch, False)
    options = quack_bf16.resolve_options({quack_bf16.GEMM_CONFIG: False, quack_bf16.OUT_PROJ_CONFIG: True})
    assert options.out_proj is False


@pytest.mark.parametrize("key", [quack_bf16.GEMM_CONFIG, quack_bf16.OUT_PROJ_CONFIG])
def test_non_boolean_option_is_rejected(key: str) -> None:
    with pytest.raises(ValueError, match=key):
        quack_bf16.resolve_options({key: "1"})


def test_interleave_parser_matches_paired_layout() -> None:
    gate = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    up = torch.tensor([[10.0, 20.0], [30.0, 40.0]])
    weight = torch.cat((gate, up), dim=0)
    quack_bf16.interleave_gate_up_(weight)
    # gemm_gated reads adjacent rows as (gate_i, up_i).
    assert torch.equal(weight[0::2], gate)
    assert torch.equal(weight[1::2], up)


def test_interleaved_swiglu_matches_half_split_math() -> None:
    torch.manual_seed(0)
    x = torch.randn(3, 4)
    gate = torch.randn(5, 4)
    up = torch.randn(5, 4)
    expected = torch.nn.functional.silu(x @ gate.T) * (x @ up.T)

    weight = torch.cat((gate, up), dim=0)
    quack_bf16.interleave_gate_up_(weight)
    assert torch.allclose(quack_bf16.gated_swiglu_interleaved(x, weight), expected, atol=1e-5)


def test_cache_dir_honours_an_existing_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QUACK_CACHE_DIR", "/tmp/keep-me")
    quack_setup.set_cache_dir()
    assert os.environ["QUACK_CACHE_DIR"] == "/tmp/keep-me"


def test_cache_dir_lands_under_the_vllm_cache_root(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("QUACK_CACHE_DIR", raising=False)
    monkeypatch.setenv("VLLM_CACHE_ROOT", "/tmp/vllm-cache")
    quack_setup.set_cache_dir()
    assert os.environ["QUACK_CACHE_DIR"] == os.path.join("/tmp/vllm-cache", "vllm_omni", "quack")


def test_auto_gate_enables_fc1_gated_alongside_gemm(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_device(monkeypatch, (9, 0))
    _fake_quack(monkeypatch, True)
    options = quack_bf16.resolve_options({})
    assert options.gemm is True
    assert options.fc1_gated is True
    assert options.out_proj is False


def _build_model(
    monkeypatch: pytest.MonkeyPatch,
    *,
    layers: int,
    parallel: DiffusionParallelConfig,
    additional_config: dict | None = None,
    lora_application: str | None = None,
):
    """Construct a tiny CPU DiT with QuACK forced on and every linear stubbed out."""
    from tests.diffusion.models.minimax_h3.test_minimax_h3_quantization import (
        _FakeAttention,
        _FakeLinear,
        _small_od_config,
    )
    from vllm_omni.diffusion.models.minimax_h3 import minimax_h3_blocks as blocks
    from vllm_omni.diffusion.models.minimax_h3 import minimax_h3_transformer as h3

    for owner, name in (
        (h3, "ColumnParallelLinear"),
        (h3, "RowParallelLinear"),
        (blocks, "ColumnParallelLinear"),
        (blocks, "MergedColumnParallelLinear"),
        (blocks, "QKVParallelLinear"),
        (blocks, "RowParallelLinear"),
    ):
        monkeypatch.setattr(owner, name, _FakeLinear)
    monkeypatch.setattr(blocks, "Attention", _FakeAttention)
    monkeypatch.setattr(h3, "get_tensor_model_parallel_world_size", lambda: 1)
    # A CUDA build with no visible device would still report the CUDA platform and
    # query device capability. The AdaLN offload default is not under test here.
    monkeypatch.setattr(h3.current_omni_platform, "is_cuda", lambda: False)
    monkeypatch.setattr(h3.current_omni_platform, "is_npu", lambda: False)
    monkeypatch.setattr(
        quack_bf16,
        "resolve_options",
        lambda config: quack_bf16.MiniMaxH3QuackOptions(gemm=True, fc1_gated=True),
    )

    od_config = _small_od_config()
    od_config.tf_model_config["num_layers"] = layers
    od_config.parallel_config = parallel
    od_config.additional_config = additional_config or {}
    if lora_application is not None:
        od_config.lora_application = lora_application
    return h3.MiniMaxH3DiTModel(od_config)


def _resident_parallel() -> DiffusionParallelConfig:
    return DiffusionParallelConfig(data_parallel_size=1)


def _fc1_gated(model) -> list[bool]:
    return [block.mlp._quack_options.fc1_gated for block in model.blocks]


def test_resident_blocks_keep_the_gated_gemm(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _build_model(monkeypatch, layers=4, parallel=_resident_parallel())
    assert _fc1_gated(model) == [True] * 4


def test_partial_hsdp_disables_the_gated_gemm_on_sharded_blocks_only(monkeypatch: pytest.MonkeyPatch) -> None:
    parallel = DiffusionParallelConfig(data_parallel_size=1, use_hsdp=True, hsdp_shard_size=4, hsdp_shard_layers=2)
    model = _build_model(monkeypatch, layers=4, parallel=parallel)

    assert _fc1_gated(model) == [False, False, True, True]
    # qkv_proj, fc2 and out_proj keep QuACK; only the in-place fc1 permutation is unsafe.
    assert all(block.attn.quack_options.gemm for block in model.blocks)
    assert all(block.mlp._quack_options.gemm for block in model.blocks)


def test_full_hsdp_disables_the_gated_gemm_everywhere(monkeypatch: pytest.MonkeyPatch) -> None:
    parallel = DiffusionParallelConfig(data_parallel_size=1, use_hsdp=True, hsdp_shard_size=4, hsdp_shard_layers=-1)
    model = _build_model(monkeypatch, layers=4, parallel=parallel)
    assert _fc1_gated(model) == [False] * 4


def test_file_backed_offload_disables_the_gated_gemm(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _build_model(
        monkeypatch,
        layers=4,
        parallel=_resident_parallel(),
        additional_config={"minimax_h3_file_backed_offload": True},
    )
    assert _fc1_gated(model) == [False] * 4


def test_merged_lora_keeps_fc1_unpermuted(monkeypatch: pytest.MonkeyPatch) -> None:
    """Merged adapters add [gate; up] deltas into the weight, so rows stay put."""
    model = _build_model(monkeypatch, layers=4, parallel=_resident_parallel(), lora_application="merged")
    assert _fc1_gated(model) == [False] * 4


def test_deinterleave_restores_the_gate_up_layout() -> None:
    gate = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    up = torch.tensor([[10.0, 20.0], [30.0, 40.0]])
    weight = torch.cat((gate, up), dim=0)
    original = weight.clone()
    quack_bf16.interleave_gate_up_(weight)
    quack_bf16.deinterleave_gate_up_(weight)
    assert torch.equal(weight, original)


def test_runtime_lora_restores_the_fc1_layout_before_adapting() -> None:
    """A request-time adapter installed after a gated call needs [gate; up] rows."""
    from vllm.lora.layers import BaseLayerWithLoRA

    from vllm_omni.diffusion.models.minimax_h3.minimax_h3_blocks import MiniMaxH3MLP

    class _Base(torch.nn.Module):
        def __init__(self, weight: torch.Tensor) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(weight, requires_grad=False)

    class _LoRA(BaseLayerWithLoRA):
        def __init__(self, base_layer: torch.nn.Module) -> None:
            torch.nn.Module.__init__(self)
            self.base_layer = base_layer

    original = torch.tensor([[1.0, 2.0], [3.0, 4.0], [10.0, 20.0], [30.0, 40.0]])
    weight = original.clone()
    quack_bf16.interleave_gate_up_(weight)

    mlp = MiniMaxH3MLP.__new__(MiniMaxH3MLP)
    torch.nn.Module.__init__(mlp)
    mlp.fc1 = _LoRA(_Base(weight))
    mlp._fc1_interleaved = True

    mlp._restore_fc1_layout()
    assert torch.equal(mlp.fc1.base_layer.weight, original)
    assert mlp._fc1_interleaved is False


def test_projection_applicable_rejects_unsupported_layers() -> None:
    from vllm.lora.layers import BaseLayerWithLoRA
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    class _Linear(torch.nn.Module):
        def __init__(self, bias: bool = False) -> None:
            super().__init__()
            self.quant_method = UnquantizedLinearMethod()
            self.bias = torch.nn.Parameter(torch.zeros(4)) if bias else None
            self.weight = torch.nn.Parameter(torch.zeros(4, 4))

    class _LoRA(BaseLayerWithLoRA):
        def __init__(self, base_layer: torch.nn.Module) -> None:
            torch.nn.Module.__init__(self)
            self.base_layer = base_layer

    x = torch.zeros(2, 4)
    assert not quack_bf16.projection_applicable(_Linear(), x, enabled=False)
    assert not quack_bf16.projection_applicable(_LoRA(_Linear()), x, enabled=True)
    assert not quack_bf16.projection_applicable(_Linear(bias=True), x, enabled=True)
    # A CPU tensor never takes the CUDA kernel, even on a supported layer.
    assert not quack_bf16.projection_applicable(_Linear(), x, enabled=True)


def test_hooked_projections_keep_the_module_call() -> None:
    """A forward hook must observe the call; the direct GEMM would skip it."""
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    class _Linear(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.quant_method = UnquantizedLinearMethod()
            self.bias = None
            self.weight = torch.nn.Parameter(torch.zeros(4, 4))

    module = _Linear()
    x = torch.zeros(2, 4)
    handle = module.register_forward_pre_hook(lambda *_: None)
    try:
        assert quack_bf16.module_has_hooks(module)
        assert not quack_bf16.projection_applicable(module, x, enabled=True)
    finally:
        handle.remove()
    assert not quack_bf16.module_has_hooks(module)


def test_hooked_fc1_restores_the_original_layout() -> None:
    """A hook installed after the first gated call needs [gate; up] rows back."""
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    from vllm_omni.diffusion.models.minimax_h3.minimax_h3_blocks import MiniMaxH3MLP

    class _Linear(torch.nn.Module):
        def __init__(self, weight: torch.Tensor) -> None:
            super().__init__()
            self.quant_method = UnquantizedLinearMethod()
            self.bias = None
            self.weight = torch.nn.Parameter(weight, requires_grad=False)

    original = torch.tensor([[1.0, 2.0], [3.0, 4.0], [10.0, 20.0], [30.0, 40.0]])
    weight = original.clone()
    quack_bf16.interleave_gate_up_(weight)

    mlp = MiniMaxH3MLP.__new__(MiniMaxH3MLP)
    torch.nn.Module.__init__(mlp)
    mlp.fc1 = _Linear(weight)
    mlp._fc1_interleaved = True
    handle = mlp.fc1.register_forward_hook(lambda *_: None)
    try:
        mlp._restore_fc1_layout()
        assert torch.equal(mlp.fc1.weight, original)
        assert mlp._fc1_interleaved is False
    finally:
        handle.remove()
