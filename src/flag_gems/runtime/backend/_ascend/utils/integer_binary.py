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

"""Dense 64-bit integer add and subtract on Ascend vector cores."""

import torch
import triton
import triton.language as tl

from flag_gems.runtime.backend._ascend.utils import CORE_NUM, get_vector_core_count
from flag_gems.runtime.backend._ascend.utils.launch_cache import launch


@triton.jit
def _gather_words(words, indices):
    # FlagTree 3.5 requires a floating-point or int8 gather source.
    bits = words.to(tl.float32, bitcast=True)
    return tl.gather(bits, indices, axis=0).to(tl.int32, bitcast=True)


@triton.jit
def _low_word(a, b, SUB: tl.constexpr):
    if SUB:
        value = a - b
        # Borrow is the majority bit of ~a, b and their difference.
        flags = (b & ~a) | ((b | ~a) & value)
    else:
        value = a + b
        flags = (a & b) | ((a | b) & ~value)
    return value, flags


@triton.jit
def _integer_binary_kernel(
    x,
    y,
    out,
    n,
    SUB: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    FULL: tl.constexpr,
    MIXED: tl.constexpr,
    OUTER: tl.constexpr,
    REVERSE: tl.constexpr,
):
    # Low and high words occupy adjacent lanes. Keep this layout throughout
    # so there is no need to split and re-interleave the two input vectors.
    lane = tl.arange(0, 2 * BLOCK)
    odd = lane & 1
    neighbor = lane ^ 1
    if WIDTH == 1:
        b = tl.where(odd == 0, tl.load(y), tl.load(y + 1))
    elif WIDTH:
        row = tl.load(y + tl.arange(0, 2 * WIDTH))
        b = tl.reshape(
            tl.broadcast_to(row[None, :], (BLOCK // WIDTH, 2 * WIDTH)), (2 * BLOCK,)
        )
    if OUTER:
        # Repeat each pair of words across a full row of the output tile.
        source = (lane // (2 * WIDTH)) * 2 + odd
    for pid in range(tl.program_id(0), tl.cdiv(n, BLOCK), tl.num_programs(0)):
        i = pid * (2 * BLOCK) + lane
        live = True if FULL else i < 2 * n
        if OUTER:
            k = pid * (2 * BLOCK // WIDTH) + tl.arange(0, 2 * BLOCK // WIDTH)
            words = tl.load(x + k, k < 2 * (n // WIDTH), other=0)
            a = _gather_words(words, source)
        elif MIXED:
            k = pid * BLOCK + tl.arange(0, BLOCK)
            # Duplicate before sign extension. FlagTree 3.5 can miscompile
            # a flattened join of the low word and its sign.
            words = tl.load(x + k, k < n, other=0)
            lo = _gather_words(words, lane >> 1)
            a = tl.where(odd != 0, lo >> 31, lo)
        else:
            a = tl.load(x + i, live, other=0)
        if not WIDTH:
            b = tl.load(y + i, live, other=0)
        if REVERSE:
            value, flags = _low_word(b, a, SUB)
        else:
            value, flags = _low_word(a, b, SUB)
        # Only odd lanes receive the carry or borrow of their low word.
        correction = (_gather_words(flags, neighbor) >> 31) & odd
        result = value - correction if SUB else value + correction
        tl.store(out + i, result, live)


@triton.jit
def _wrapped_int_kernel(x, y, out, n, SUB: tl.constexpr, BLOCK: tl.constexpr):
    # A zero-dimensional int64 tensor does not promote an int32 vector.
    # Only the low word contributes to the modulo-2**32 result.
    value = tl.load(y)
    for pid in range(tl.program_id(0), tl.cdiv(n, BLOCK), tl.num_programs(0)):
        i = pid * BLOCK + tl.arange(0, BLOCK)
        a = tl.load(x + i, i < n, other=0)
        tl.store(out + i, a - value if SUB else a + value, i < n)


def integer_binary(a, b, alpha, subtract):
    if not (
        type(alpha) is int
        and alpha == 1
        and b.dtype == torch.int64
        and a.dtype in (torch.int32, torch.int64)
        and a.device.type == "npu"
        and b.device == a.device
        and a.is_contiguous()
        and b.is_contiguous()
        and 0 < a.numel() < 2**30
        and 0 < b.numel() < 2**30
    ):
        return None
    shape = a.shape
    if a.dtype == torch.int32 and a.shape != b.shape:
        if b.ndim:
            return None
        n = a.numel()
        block = 128 if n <= 8192 else 1024
        out = torch.empty_like(a)
        cores = get_vector_core_count(a.device, CORE_NUM)
        launch(
            _wrapped_int_kernel,
            min(cores, triton.cdiv(n, block)),
            (a, b.unsqueeze(-1).view(torch.int32), out),
            (n, subtract, block),
        )
        return out
    outer = reverse = False
    if a.shape == b.shape:
        width = 0
    elif not b.ndim:
        width = 1
    elif b.ndim < a.ndim and a.shape[-b.ndim :] == b.shape and b.numel() <= 1024:
        width = b.numel()
    elif a.ndim == 2 and b.ndim in (1, 2):
        reverse = subtract and a.size(0) == 1 and b.ndim == 2 and b.size(1) == 1
        if reverse:
            a, b = b, a
        width = b.numel()
        if (
            a.size(1) != 1
            or (b.ndim == 2 and b.size(0) != 1)
            or width not in (4, 64, 128)
            or a.numel() * width >= 2**30
        ):
            return None
        outer = True
        shape = (a.numel(), width)
    else:
        return None
    n = a.numel() * width if outer else a.numel()
    # Use an odd multiple of 32 pairs for large interleaved inputs.
    # Broadcast tiles must span complete rows of b.
    block = 1568 if n > 65536 else 512
    if outer:
        block = 1024
    elif width:
        block = (1536 // width) * width
    out = torch.empty(shape, device=a.device, dtype=torch.int64)
    cores = get_vector_core_count(a.device, CORE_NUM)
    launch(
        _integer_binary_kernel,
        min(cores, triton.cdiv(n, block)),
        tuple(t.unsqueeze(-1).view(torch.int32) for t in (a, b, out)),
        (
            n,
            subtract,
            width,
            block,
            n % block == 0,
            a.dtype == torch.int32,
            outer,
            reverse,
        ),
    )
    return out
