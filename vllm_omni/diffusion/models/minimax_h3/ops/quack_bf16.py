# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Optional QuACK (CuteDSL) BF16 GEMMs for the MiniMax-H3 DiT on Hopper.

The projections of a BF16 H3 block map one-to-one onto three QuACK kernels:
``qkv_proj``, ``fc1`` and ``fc2`` are plain GEMMs, and ``fc1`` plus the SiLU
multiply becomes one gated GEMM with a SwiGLU epilogue. On SM90 these kernels
reach 676-805 TFLOP/s on the H3 shapes, where cuBLAS and the separate Triton
activation do the same work in two launches.

``out_proj`` is opt-in because the win depends on the schedule length: QuACK
leads at 50 steps and trailing cuBLAS at 8 steps, so the default keeps cuBLAS.

``additional_config`` keys:

``minimax_h3_quack_bf16``
    ``bool``. Route ``qkv_proj``/``fc1``/``fc2`` through QuACK. Default: auto,
    enabled when ``quack`` imports on an SM90 device.
``minimax_h3_quack_out_proj``
    ``bool``. Also route ``out_proj``. Default: ``False``.

The gated GEMM pairs adjacent weight rows, so the first ``fc1`` call permutes
``fc1.weight`` in place from ``[gate; up]`` to ``[gate_0, up_0, gate_1, up_1,
...]``. ``MiniMaxH3MLP`` then keeps the Triton ``fc1_swiglu`` path disabled, so
one parameter layout never feeds two kernels. Loading original-layout weights
into the same storage afterwards is not supported (no in-place reload path
does that today).

``fc1_gated`` is resolved per block. HSDP-sharded blocks hold a row shard of
the ``[gate; up]`` layout, whose adjacent rows are not gate/up pairs, and
DiT-offloaded blocks re-materialize weights every step, so both keep
``fc1_gated`` False and run ``fc1`` plus the Triton SwiGLU instead. The other
QuACK projections stay enabled for those blocks.

Only the DiT blocks run on these kernels. The token refiner keeps cuBLAS: its
rows are small and its output parity is measured on that path.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch
from vllm.logger import init_logger
from vllm.lora.layers import BaseLayerWithLoRA
from vllm.model_executor.layers.linear import UnquantizedLinearMethod

from vllm_omni.quantization import quack_setup

logger = init_logger(__name__)

GEMM_CONFIG = "minimax_h3_quack_bf16"
OUT_PROJ_CONFIG = "minimax_h3_quack_out_proj"

_gemm_interface: Any = None


@dataclass(frozen=True)
class MiniMaxH3QuackOptions:
    """Which H3 projections run on QuACK, resolved once per model."""

    gemm: bool = False
    fc1_gated: bool = False
    out_proj: bool = False


DISABLED = MiniMaxH3QuackOptions()


def _hopper_quack() -> Any:
    """Return ``quack.gemm_interface`` on SM90, or ``None``."""
    try:
        # ROCm reports Hopper-shaped capabilities for MI300/MI325 through the
        # CUDA shim; quack there is a different, unmeasured path.
        if torch.version.hip is not None or not torch.cuda.is_available():
            return None
        if torch.cuda.get_device_capability()[0] != 9:
            return None
    except Exception:  # noqa: BLE001
        return None
    return _load_quack()


def _load_quack() -> Any:
    global _gemm_interface
    if _gemm_interface is not None:
        return _gemm_interface or None
    try:
        quack_setup.set_cache_dir()
        # CuteDSL exports ``Arch`` through ``cutlass.base_dsl.arch`` only in
        # some releases, while ``quack`` imports it from ``cutlass.base_dsl``.
        import cutlass
        import cutlass.base_dsl
        import cutlass.base_dsl.arch as arch

        if not hasattr(cutlass.base_dsl, "Arch"):
            cutlass.base_dsl.Arch = arch.Arch

        import quack.gemm_interface as gemm_interface

        quack_setup.configure_compilation()
        _gemm_interface = gemm_interface
        logger.info("Quack BF16 GEMM enabled for MiniMax-H3 (CuteDSL, SM90).")
        return gemm_interface
    except Exception as exc:  # noqa: BLE001
        logger.info("Quack BF16 GEMM unavailable, keeping cuBLAS/Triton: %s", exc)
        _gemm_interface = False
        return None


def resolve_options(additional_config: Mapping[str, Any] | None) -> MiniMaxH3QuackOptions:
    """Resolve the per-model QuACK selection from ``additional_config``."""
    config = additional_config or {}
    enabled = config.get(GEMM_CONFIG)
    if enabled is not None and type(enabled) is not bool:
        raise ValueError(f"MiniMax H3 additional_config.{GEMM_CONFIG} must be a boolean")
    out_proj = config.get(OUT_PROJ_CONFIG, False)
    if type(out_proj) is not bool:
        raise ValueError(f"MiniMax H3 additional_config.{OUT_PROJ_CONFIG} must be a boolean")
    if enabled is None:
        enabled = _hopper_quack() is not None
    elif enabled:
        available = _hopper_quack() is not None
        if not available:
            logger.warning(
                "MiniMax H3 additional_config.%s is set, but quack is unavailable on this device; "
                "keeping cuBLAS/Triton kernels.",
                GEMM_CONFIG,
            )
        enabled = available
    return MiniMaxH3QuackOptions(gemm=enabled, fc1_gated=enabled, out_proj=enabled and out_proj)


def module_has_hooks(module: torch.nn.Module) -> bool:
    """Whether a forward or pre-forward hook would observe this module's call."""
    from torch.nn.modules import module as module_hooks

    return bool(
        getattr(module, "_forward_hooks", None)
        or getattr(module, "_forward_pre_hooks", None)
        or module_hooks._global_forward_hooks
        or module_hooks._global_forward_pre_hooks
    )


def projection_applicable(
    module: torch.nn.Module,
    x: torch.Tensor,
    *,
    enabled: bool,
    require_tp1: bool = False,
) -> bool:
    """Whether ``module`` (an unquantized BF16 projection) may run on QuACK.

    ``enabled`` comes from the resolved options. LoRA, hooks, quantization, a
    bias or an active ``torch.compile`` graph all keep the original module: the
    replacement path owns none of them.
    """
    if not enabled or torch.compiler.is_compiling():
        return False
    if isinstance(module, BaseLayerWithLoRA):
        return False
    if module_has_hooks(module):
        return False
    if type(getattr(module, "quant_method", None)) is not UnquantizedLinearMethod:
        return False
    weight = getattr(module, "weight", None)
    if weight is None or getattr(module, "bias", None) is not None:
        return False
    if not (x.is_cuda and x.dtype is torch.bfloat16 and weight.dtype is torch.bfloat16):
        return False
    return not (require_tp1 and getattr(module, "tp_size", 1) != 1)


def linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``x @ weight.T`` through QuACK, keeping ``x``'s leading dimensions."""
    gemm = _load_quack()
    rows = x.reshape(-1, x.shape[-1]).contiguous()
    return gemm.gemm(rows, weight.t()).view(*x.shape[:-1], weight.shape[0])


def interleave_gate_up_(weight: torch.Tensor) -> None:
    """Permute ``[gate; up]`` rows into the adjacent pairs ``gemm_gated`` reads."""
    half = weight.shape[0] // 2
    with torch.no_grad():
        weight.copy_(torch.stack((weight[:half], weight[half:]), dim=1).reshape_as(weight))


def deinterleave_gate_up_(weight: torch.Tensor) -> None:
    """Restore ``[gate; up]`` rows after an in-place gated permutation."""
    half = weight.shape[0] // 2
    with torch.no_grad():
        paired = weight.reshape(half, 2, -1)
        weight.copy_(torch.cat((paired[:, 0], paired[:, 1]), dim=0))


def gemm_gated_swiglu(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``fc1`` + ``silu(gate) * up`` in one gated GEMM; ``weight`` must be interleaved."""
    gemm = _load_quack()
    rows = x.reshape(-1, x.shape[-1]).contiguous()
    _, out = gemm.gemm_gated(rows, weight.t(), activation="swiglu", store_preact=False)
    return out.view(*x.shape[:-1], weight.shape[0] // 2)


def gated_swiglu_interleaved(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Same math as ``gemm_gated_swiglu`` without QuACK, for an interleaved weight.

    Used when the weight storage was permuted by an earlier call and the kernel
    is unavailable in this context (an active ``torch.compile`` graph).
    """
    paired = torch.nn.functional.linear(x, weight).unflatten(-1, (-1, 2))
    return torch.nn.functional.silu(paired[..., 0]) * paired[..., 1]


__all__ = [
    "DISABLED",
    "GEMM_CONFIG",
    "OUT_PROJ_CONFIG",
    "MiniMaxH3QuackOptions",
    "deinterleave_gate_up_",
    "gated_swiglu_interleaved",
    "gemm_gated_swiglu",
    "module_has_hooks",
    "interleave_gate_up_",
    "linear",
    "projection_applicable",
    "resolve_options",
]
