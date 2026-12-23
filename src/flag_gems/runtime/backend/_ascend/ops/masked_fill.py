# Copyright 2026 FlagOS Contributors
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
import struct

import torch
import triton
import triton.language as tl

from flag_gems.ops.masked_fill import _scalar_payload
from flag_gems.ops.masked_fill import masked_fill as _generic_fill
from flag_gems.ops.masked_fill import masked_fill_ as _generic_fill_
from flag_gems.runtime.backend._ascend.utils import CORE_NUM, get_vector_core_count
from flag_gems.runtime.backend._ascend.utils.launch_cache import launch

logger = logging.getLogger(__name__)


@triton.jit
def _fill_words_kernel(
    x,
    mask,
    out,
    n,
    low,
    high,
    imag_low,
    imag_high,
    COMPLEX: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # A 64-bit select is scalarized on Ascend. Select both words with the
    # same predicate and write the interleaved result in a single pass.
    words = tl.arange(0, 2)
    for pid in range(tl.program_id(0), tl.cdiv(n, BLOCK), tl.num_programs(0)):
        i = pid * BLOCK + tl.arange(0, BLOCK)
        keep = i < n
        offsets = 2 * i[:, None] + words[None, :]
        if COMPLEX:
            fill = tl.load(mask + i // 2, keep, other=False)
            imaginary = (i & 1) != 0
            lo = tl.where(imaginary, imag_low, low)
            hi = tl.where(imaginary, imag_high, high)
        else:
            fill = tl.load(mask + i, keep, other=False)
            lo, hi = low, high
        a, b = tl.split(tl.load(x + offsets, keep[:, None], other=0))
        result = tl.join(tl.where(fill, lo, a), tl.where(fill, hi, b))
        tl.store(out + offsets, result, keep[:, None])


@triton.jit
def _fill_short_rows_kernel(
    x, mask, out, value, rows, WIDTH: tl.constexpr, BLOCK: tl.constexpr
):
    for pid in range(tl.program_id(0), tl.cdiv(rows, BLOCK), tl.num_programs(0)):
        row = pid * BLOCK + tl.arange(0, BLOCK)
        live = row < rows
        fill = tl.load(mask + row, live, other=False)
        if WIDTH == 1:
            a = tl.load(x + row, live, other=0)
            tl.store(out + row, tl.where(fill, value, a), live)
        else:
            i = row[:, None] * WIDTH + tl.arange(0, WIDTH)[None, :]
            a = tl.load(x + i, live[:, None], other=0)
            tl.store(out + i, tl.where(fill[:, None], value, a), live[:, None])


@triton.jit
def _fill_rows_kernel(
    x,
    mask,
    out,
    value,
    tiles,
    PARTS: tl.constexpr,
    BLOCK: tl.constexpr,
    INPLACE: tl.constexpr,
):
    for pid in range(tl.program_id(0), tiles, tl.num_programs(0)):
        offsets = pid * BLOCK + tl.arange(0, BLOCK)
        if tl.load(mask + pid // PARTS):
            tl.store(out + offsets, tl.full((BLOCK,), value, x.dtype.element_ty))
        elif not INPLACE:
            tl.store(out + offsets, tl.load(x + offsets))


def _fill_dense(inp, mask, value, inplace):
    if (
        inp.dtype in (torch.bfloat16, torch.int32, torch.float32)
        and mask.dtype == torch.bool
        and inp.device == mask.device
        and inp.device.type == "npu"
        and inp.is_contiguous()
        and mask.is_contiguous()
        and 0 < inp.numel() < 2**31
        and type(value) is int
        and -256 <= value <= 256
        and not inp.is_neg()
    ):
        if mask.shape == inp.shape and inp.dtype != torch.bfloat16:
            width = 1
        elif (
            inp.ndim >= 2
            and mask.ndim == inp.ndim
            and mask.size(0) == mask.numel() == inp.size(0)
        ):
            width = inp.numel() // inp.size(0)
        else:
            return None
        if inp.dtype != torch.bfloat16 and width <= 16:
            rows = mask.numel()
            block = 64 if width > 1 else (256 if rows <= 32768 else 2048)
            out = inp if inplace else torch.empty_like(inp)
            cores = get_vector_core_count(inp.device, CORE_NUM)
            launch(
                _fill_short_rows_kernel,
                min(cores, triton.cdiv(rows, block)),
                (inp, mask, out),
                (value, rows, width, block),
            )
            return out
        block = 8192
        if inp.dtype == torch.bfloat16 and width % block == 0:
            out = inp if inplace else torch.empty_like(inp)
            tiles = inp.numel() // block
            cores = get_vector_core_count(inp.device, CORE_NUM)
            launch(
                _fill_rows_kernel,
                min(cores, tiles),
                (inp, mask, out),
                (value, tiles, width // block, block, inplace),
            )
            return out
    if not (
        inp.dtype in (torch.int64, torch.float64, torch.complex128)
        and inp.device.type == "npu"
        and mask.dtype == torch.bool
        and mask.shape == inp.shape
        and mask.device == inp.device
        and inp.is_contiguous()
        and mask.is_contiguous()
        and 0 < inp.numel() < (2**29 if inp.is_complex() else 2**30)
        and not inp.is_conj()
        and not inp.is_neg()
        and isinstance(value, (int, float, complex))
    ):
        return None
    # Pass double payloads as integer words so the scalar ABI cannot round
    # them to FP32. The complex path selects both components with one mask.
    if inp.is_complex():
        payload = complex(value)
        low, high, imag_low, imag_high = struct.unpack(
            "<iiii", struct.pack("<dd", payload.real, payload.imag)
        )
    else:
        bits, _ = _scalar_payload(value, inp.dtype)
        low, high = struct.unpack("<ii", struct.pack("<q", bits))
        imag_low = imag_high = 0
    out = inp if inplace else torch.empty_like(inp)
    n = inp.numel() * (2 if inp.is_complex() else 1)
    block = 256 if n < 32768 else 1024
    cores = get_vector_core_count(inp.device, CORE_NUM)
    launch(
        _fill_words_kernel,
        min(cores, triton.cdiv(n, block)),
        (
            inp.unsqueeze(-1).view(torch.int32),
            mask,
            out.unsqueeze(-1).view(torch.int32),
        ),
        (n, low, high, imag_low, imag_high, inp.is_complex(), block),
    )
    return out


def masked_fill(inp, mask, value):
    logger.debug("GEMS_ASCEND MASKED_FILL")
    result = _fill_dense(inp, mask, value, False)
    if result is not None:
        return result
    # The shared implementation handles mutual broadcast, checked scalar
    # conversion and complex or strided tensors without materializing a mask.
    return _generic_fill(inp, mask, value)


def masked_fill_(inp, mask, value):
    logger.debug("GEMS_ASCEND MASKED_FILL_")
    result = _fill_dense(inp, mask, value, True)
    if result is not None:
        return result
    return _generic_fill_(inp, mask, value)
