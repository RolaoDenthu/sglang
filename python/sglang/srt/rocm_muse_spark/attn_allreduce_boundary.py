"""Muse Spark decode / verify attention-output all-reduce fused with the attention boundary (ROCm, TP4 / TP8,
``SGLANG_ROCM_MUSE_ATTN_AR_BOUNDARY``).

``attn_allreduce_boundary.hip`` replaces the registered aiter all-reduce of the O projection's partial plus the Triton
post-norm / gated residual / pre-FFN norm (with the FP8 row copy) by one launch; see its header for the protocol and
the numerics. Built at first use with ``hipcc --genco`` and launched through ``hipModuleLaunchKernel`` (graph-capturable).
Construction is collective over the TP CPU group and must happen outside graph capture.
"""

from __future__ import annotations

import ctypes
import logging
import os
import shutil
import subprocess
import tempfile

import torch
import torch.distributed as dist

from sglang.srt.rocm_muse_spark.finalize_allreduce import (
    _IPC_LAZY_ENABLE_PEER_ACCESS,
    _check,
    _FillArgs,
    _hip_lib,
    _IpcHandle,
    _Kernel,
)

logger = logging.getLogger(__name__)

_SRC = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "attn_allreduce_boundary.hip"
)
_MAX_NR = 8
_HIDDEN = 8192
_ROW_BYTES = _HIDDEN * 2
_THREADS = 512
# Rows where the fused launch beats the registered aiter all-reduce + Triton boundary (MI355X TP4 graph replay,
# 4 ranks): x0.87-0.94 from 32 rows (33.1 vs 36.2 us at 160); the one-shot form at 8-16 rows is slower (x1.02-1.13).
_MIN_ROWS = 32
# Above 256 rows the two-stage owners are interleaved in runs of 8 rows (contiguous owners lose there: x1.01-1.23 at
# 280-512 rows; interleaved x0.92-0.95, bitwise the same sums).
_INTERLEAVE_ABOVE = 256
_OWNER_RUN = 8
_MAX_ROWS = 512


class _Args(ctypes.Structure):
    _fields_ = [
        ("inp", ctypes.c_void_p),
        ("stream", ctypes.c_void_p),
        ("out", ctypes.c_void_p),
        ("new_stream", ctypes.c_void_p),
        ("out_fp8", ctypes.c_void_p),
        ("out_scale", ctypes.c_void_p),
        ("pre_w", ctypes.c_void_p),
        ("alpha", ctypes.c_void_p),
        ("beta", ctypes.c_void_p),
        ("peers", ctypes.c_void_p * _MAX_NR),
        ("row_state", ctypes.c_void_p),
        ("post_eps", ctypes.c_float),
        ("pre_eps", ctypes.c_float),
        ("rank", ctypes.c_int32),
        ("rows", ctypes.c_int32),
        ("max_rows", ctypes.c_uint32),
        ("oneshot", ctypes.c_uint32),
        ("group", ctypes.c_int32),
        ("pad", ctypes.c_int32),
    ]


assert ctypes.sizeof(_Args) == 176


def _build(arch: str, nr: int) -> str:
    out_dir = tempfile.mkdtemp(prefix="sglang_muse_attn_ar_")
    co = os.path.join(out_dir, "attn_allreduce_boundary.co")
    hipcc = os.path.join(os.environ.get("ROCM_PATH", "/opt/rocm"), "bin", "hipcc")
    # No FMA contraction: the boundary keeps the Triton kernel's separately rounded multiplies and adds.
    cmd = [hipcc, "--genco", f"--offload-arch={arch}", "-O3", "-ffp-contract=off", f"-DNR={nr}", "-o", co, _SRC]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return co


def boundary_supported(boundary) -> bool:
    """The attention boundary this kernel implements: weightless plain post-norm, channel-wise gated residual,
    weighted pre-norm."""
    return (
        not boundary._post_norm_is_input_scale
        and not boundary._post_norm.has_weight
        and boundary._use_residual_gate
        and boundary._residual_add.gate.numel() == _HIDDEN
        and boundary._pre_norm.has_weight
        and boundary._hidden_size == _HIDDEN
    )


class MuseAttnAllreduceBoundary:
    """Per-process fused attention all-reduce + boundary; every rank must issue the same sequence of calls."""

    def __init__(self, cpu_group, device: torch.device, max_rows: int = _MAX_ROWS):
        self.rank = dist.get_rank(group=cpu_group)
        self.nr = dist.get_world_size(group=cpu_group)
        if self.nr not in (4, 8):
            raise ValueError("attn_allreduce_boundary supports TP4 and TP8 only")
        self.max_rows = int(max_rows)
        h = _hip_lib()
        with torch.cuda.device(device):
            arch = torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]
            co = _build(arch, self.nr)
            module = ctypes.c_void_p()
            try:
                _check(
                    h.hipModuleLoad(ctypes.byref(module), co.encode()), "hipModuleLoad"
                )
            finally:
                shutil.rmtree(os.path.dirname(co), ignore_errors=True)
            self._module = module
            self._k = _Kernel(module, "muse_attn_allreduce_boundary")
            fill = _Kernel(module, "muse_attn_allreduce_fill")
            nbytes = 3 * (self.nr + 1) * self.max_rows * _ROW_BYTES
            ptr = ctypes.c_void_p()
            _check(h.hipMalloc(ctypes.byref(ptr), nbytes), "hipMalloc")
            handle = _IpcHandle()
            _check(
                h.hipIpcGetMemHandle(ctypes.byref(handle), ptr), "hipIpcGetMemHandle"
            )
            handles = [None] * self.nr
            dist.all_gather_object(
                handles, ctypes.string_at(ctypes.addressof(handle), 64), group=cpu_group
            )
            self._peers = (ctypes.c_void_p * _MAX_NR)()
            for i, raw in enumerate(handles):
                if i == self.rank:
                    self._peers[i] = ptr.value
                    continue
                peer, ph = ctypes.c_void_p(), _IpcHandle()
                ctypes.memmove(ctypes.addressof(ph), raw, 64)
                _check(
                    h.hipIpcOpenMemHandle(
                        ctypes.byref(peer), ph, _IPC_LAZY_ENABLE_PEER_ACCESS
                    ),
                    "hipIpcOpenMemHandle",
                )
                self._peers[i] = peer.value
            self.row_state = torch.tensor(
                [0, -1], dtype=torch.int32, device=device
            ).repeat(self.max_rows)
            fill.launch(
                1024,
                _FillArgs(ptr.value, nbytes // 16),
                torch.cuda.current_stream(device).cuda_stream,
            )
            torch.cuda.synchronize(device)
        dist.barrier(group=cpu_group)

    def applies(self, rows: int) -> bool:
        return _MIN_ROWS <= rows <= self.max_rows and rows % self.nr == 0

    def __call__(self, partial: torch.Tensor, stream: torch.Tensor, boundary, fp8_out: bool):
        """(BF16 FFN input, FP32 new stream, FP8 copy or None, its row scales or None) of the boundary applied to
        the all-reduced ``partial`` [M, 8192] BF16 over the FP32 ``stream``."""
        m = partial.shape[0]
        assert self.applies(m) and partial.shape == stream.shape == (m, _HIDDEN)
        assert partial.dtype == torch.bfloat16 and stream.dtype == torch.float32
        assert partial.is_contiguous() and stream.is_contiguous()
        boundary._ensure_cached_weights(torch.bfloat16)
        out = torch.empty_like(partial)
        new_stream = torch.empty_like(stream)
        fp8 = scale = None
        if fp8_out:
            fp8 = torch.empty((m, _HIDDEN), dtype=torch.float8_e4m3fn, device=partial.device)
            scale = torch.empty(m, dtype=torch.float32, device=partial.device)
        args = _Args(
            partial.data_ptr(), stream.data_ptr(), out.data_ptr(), new_stream.data_ptr(),
            fp8.data_ptr() if fp8_out else 0, scale.data_ptr() if fp8_out else 0,
            boundary._cc_pre_weight.data_ptr(), boundary._cc_alpha.data_ptr(), boundary._cc_beta.data_ptr(),
            self._peers, self.row_state.data_ptr(), float(boundary._post_norm.eps), float(boundary._pre_norm.eps),
            self.rank, m, self.max_rows, 0, _OWNER_RUN if m > _INTERLEAVE_ABOVE else m // self.nr, 0,
        )  # fmt: skip
        self._k.launch(
            m, args, torch.cuda.current_stream(partial.device).cuda_stream, _THREADS
        )
        return out, new_stream, fp8, scale


_instance: MuseAttnAllreduceBoundary | None = None


def ensure_attn_allreduce_boundary(cpu_group, device: torch.device) -> MuseAttnAllreduceBoundary:
    """The process-wide instance, built on first use (collective; call outside graph capture)."""
    global _instance
    if _instance is None:
        _instance = MuseAttnAllreduceBoundary(cpu_group, device)
        logger.info(
            "Muse attention all-reduce fused with the attention boundary enabled (TP%d, rank %d)",
            _instance.nr,
            _instance.rank,
        )
    return _instance
