"""All-reduces on IPC-registered buffers (ROCm, aiter custom all-reduce): the target's attention output and the DFlash
draft's row-parallel linears.

With SGLANG_AITER_CAPTURE_COPY_IN the custom all-reduce stages every input in its pool with a device memcpy first
(2.3 us per 2 MB call inside a decode graph on MI355X). Here the GEMM writes straight into a buffer registered
once with the communicator and the all-reduce runs on the registered path into a registered output: the same kernel
math (FP32 sum over the ranks in rank order, one BF16 rounding), bitwise equal to the copy-in path, no copy.

The pair is plain hipMalloc memory seen through the CUDA array interface: the server's caching allocator runs with expandable
segments, whose pointers cannot be exported as IPC handles (the reason the copy-in path exists at all).
"""

from __future__ import annotations

import ctypes
import logging

import torch

from sglang.kernels.jit.utils.hipcc import check_hip, hip_lib
from sglang.srt.distributed import get_tp_group
from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

ENABLED = envs.SGLANG_ROCM_MUSE_AR_REGISTERED.get()
# rows the registered pair holds: above the largest verify batch (max-running-requests 80 x 8 draft tokens)
MAX_ROWS = 1024


_live: list = []  # the memory behind the views lives as long as the process


class _DeviceArray:
    """The CUDA array interface over a raw device pointer (what torch.as_tensor reads to build a zero-copy view)."""

    def __init__(self, ptr: int, rows: int, cols: int):
        self.__cuda_array_interface__ = {
            "shape": (rows, cols),
            "typestr": "<f2",  # 16-bit lanes; viewed as BF16 below (same bytes)
            "data": (ptr, False),
            "strides": None,
            "version": 3,
        }


def hipmalloc_bf16(rows: int, cols: int, device: torch.device) -> torch.Tensor:
    """A BF16 [rows, cols] tensor over plain hipMalloc memory (IPC-exportable), never freed."""
    hip = hip_lib()
    hip.hipMalloc.restype = ctypes.c_int
    hip.hipMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
    ptr = ctypes.c_void_p()
    with torch.cuda.device(device):
        check_hip(hip.hipMalloc(ctypes.byref(ptr), rows * cols * 2), "hipMalloc")
        t = torch.as_tensor(_DeviceArray(ptr.value, rows, cols), device=device).view(
            torch.bfloat16
        )
    _live.append(ptr)
    t.zero_()
    return t


class RegisteredAllReduce:
    """One registered (input, output) pair of ``MAX_ROWS x hidden`` BF16 rows for the TP group's custom all-reduce;
    ``ca`` is None when the communicator cannot take registered external buffers (every rank decides alike)."""

    def __init__(self, hidden: int, device: torch.device):
        self.ca = None
        self.inp = self.out = None
        group = get_tp_group()
        ca = group.ca_comm
        if (
            group.world_size <= 1
            or ca is None
            or ca.disabled
            or not hasattr(ca, "register_input_buffer")
        ):
            return
        from aiter.dist.device_communicators.custom_all_reduce import _ipc_exportable

        inp = hipmalloc_bf16(MAX_ROWS, hidden, device)
        out = hipmalloc_bf16(MAX_ROWS, hidden, device)
        if not (_ipc_exportable(inp.data_ptr()) and _ipc_exportable(out.data_ptr())):
            logger.warning(
                "registered all-reduce buffers are not IPC-exportable here; copy-in path stays"
            )
            return
        # collective over the TP ranks: every rank registers in the same order
        ca.register_input_buffer(inp)
        ca.register_output_buffer(out)
        self.ca, self.inp, self.out = ca, inp, out
        logger.info(
            "Muse attention all-reduce on registered buffers: %d x %d rows",
            MAX_ROWS,
            hidden,
        )

    def takes(self, rows: int) -> bool:
        return (
            self.ca is not None
            and 0 < rows <= MAX_ROWS
            and self.ca.should_custom_ar(self.inp[:rows])
        )

    def all_reduce(self, rows: int) -> torch.Tensor:
        """Sum ``inp[:rows]`` across the ranks into ``out[:rows]`` (the caller wrote ``inp[:rows]``)."""
        if self.ca._IS_CAPTURING and not torch.cuda.is_current_stream_capturing():
            # graph warm-up outside the capture: the communicator's own wrapper skips the collective there too
            return torch.zeros_like(self.out[:rows])
        return self.ca.all_reduce(
            self.inp[:rows], out=self.out[:rows], registered_input=True
        )
