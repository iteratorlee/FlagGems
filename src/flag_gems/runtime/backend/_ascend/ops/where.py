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

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.runtime.backend._ascend.utils import CORE_NUM, get_vector_core_count
from flag_gems.runtime.backend._ascend.utils.launch_cache import launch
from flag_gems.utils import libentry, pointwise_dynamic
from flag_gems.utils import triton_lang_extension as tle
from flag_gems.utils.codegen_config_utils import CodeGenConfig
from flag_gems.utils.shape_utils import broadcast_shapes

logger = logging.getLogger(__name__)


config_ = CodeGenConfig(
    760,
    (48, 1, 1),
    32,
    False,
    prefer_1d_tile=int(triton.__version__[0]) < 3,
)


@pointwise_dynamic(
    is_tensor=[True, True, True],
    promotion_methods=[(1, 2, "NO_OPMATH")],
    config=config_,
)
@triton.jit
def where_inner(condition, self, other):
    return tl.where(condition, self, other)


@triton.jit
def _where_broadcast_offset(linear, SHAPE: tl.constexpr, STRIDES: tl.constexpr):
    offset = tl.full(linear.shape, 0, tl.int64)
    remaining = linear
    for axis in tl.static_range(len(SHAPE) - 1, -1, -1):
        if axis == 0:
            coordinate = remaining
        else:
            coordinate = remaining % SHAPE[axis]
            remaining = remaining // SHAPE[axis]
        offset += coordinate * STRIDES[axis]
    return offset


@libentry()
@triton.jit
def _where_uniform_condition_kernel(
    condition,
    self,
    other,
    out,
    numel,
    SHAPE: tl.constexpr,
    SELF_STRIDES: tl.constexpr,
    OTHER_STRIDES: tl.constexpr,
    OUT_STRIDES: tl.constexpr,
    SCALAR_SELF: tl.constexpr,
    SCALAR_OTHER: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # A masked vector load from a broadcast bool pointer fails Ascend lowering.
    # Read the live device condition once, so graph replays can change its value.
    predicate = tl.load(condition) != 0
    for start in range(tle.program_id(0) * BLOCK, numel, tl.num_programs(0) * BLOCK):
        linear = start + tl.arange(0, BLOCK)
        mask = linear < numel
        if SCALAR_SELF:
            left = tl.load(self)
        else:
            self_offset = _where_broadcast_offset(linear, SHAPE, SELF_STRIDES)
            left = tl.load(self + self_offset, mask=mask, other=0)
        if SCALAR_OTHER:
            right = tl.load(other)
        else:
            other_offset = _where_broadcast_offset(linear, SHAPE, OTHER_STRIDES)
            right = tl.load(other + other_offset, mask=mask, other=0)
        out_offset = _where_broadcast_offset(linear, SHAPE, OUT_STRIDES)
        tl.store(out + out_offset, tl.where(predicate, left, right), mask=mask)


def _has_uniform_storage(tensor):
    return tensor.numel() > 0 and all(
        size == 1 or stride == 0 for size, stride in zip(tensor.shape, tensor.stride())
    )


def _where_linear_stride(shape, strides):
    step = None
    span = 1
    for size, stride in zip(reversed(shape), reversed(strides)):
        if size <= 1:
            continue
        if step is None:
            step = stride
        elif stride != step * span:
            return None
        span *= size
    return 0 if step is None else step


def _where_uniform_condition(condition, self, other, out):
    if out.numel() == 0:
        return out
    if any(size > 1 and stride == 0 for size, stride in zip(out.shape, out.stride())):
        raise RuntimeError(
            "Pointwise Input arguments should not have internal overlapping."
        )
    shape = tuple(out.shape)

    def broadcast_strides(tensor):
        strides = tuple(
            0 if size == 1 else stride
            for size, stride in zip(tensor.shape, tensor.stride())
        )
        return (0,) * (len(shape) - tensor.ndim) + strides

    self_strides = broadcast_strides(self)
    other_strides = broadcast_strides(other)
    out_strides = tuple(out.stride())
    strides = (self_strides, other_strides, out_strides)
    steps = tuple(_where_linear_stride(shape, stride) for stride in strides)
    max_offset = max(
        sum((size - 1) * step for size, step in zip(shape, stride))
        for stride in strides
    )
    # Flatten only when every operand advances with one constant stride and
    # all resulting offsets fit the original kernel's bounded index range.
    if (
        all(step is not None for step in steps)
        and out.numel() <= 2**31 - 256
        and max_offset < 2**31
    ):
        shape = (out.numel(),)
        self_strides, other_strides, out_strides = ((step,) for step in steps)

    block = min(256, triton.next_power_of_2(out.numel()))
    grid = (min(config_.max_grid_size[0], triton.cdiv(out.numel(), block)),)
    with torch_device_fn.device(out.device):
        _where_uniform_condition_kernel[grid](
            condition,
            self,
            other,
            out,
            out.numel(),
            SHAPE=shape,
            SELF_STRIDES=self_strides,
            OTHER_STRIDES=other_strides,
            OUT_STRIDES=out_strides,
            SCALAR_SELF=_has_uniform_storage(self),
            SCALAR_OTHER=_has_uniform_storage(other),
            BLOCK=block,
        )
    return out


def where_self_out(condition, self, other, out=None):
    logger.debug("GEMS_ASCEND WHERE_SELF_OUT")
    result_type = torch.result_type(self, other)
    if out is not None:
        assert (
            out.dtype == result_type
        ), f"Expected out type to be {result_type}, but got {out.dtype}."

    c, a, b = list(
        map(
            lambda x: x if isinstance(x, torch.Tensor) else torch.tensor(x),
            (condition, self, other),
        )
    )

    if a.dtype != result_type:
        a = a.to(result_type)
    if b.dtype != result_type:
        b = b.to(result_type)

    devices = map(lambda x: x.device, (c, a, b))
    devices = list(filter(lambda k: k.type != "cpu", devices))

    assert len(devices), "CPU only. There seems a mistake to dispatch to here."

    device = devices[0]
    if c.device != device and c.ndim == 0:
        c = c.to(device)
    if a.device != device and a.ndim == 0:
        a = a.to(device)
    if b.device != device and b.ndim == 0:
        b = b.to(device)

    assert (
        len(set(devices)) == 1
    ), f"Expected all tensors to be on the same device, but found at least two devices, {devices}"
    assert (
        c.dtype == torch.bool
    ), f"where expected condition to be a boolean tensor, but got a tensor with dtype {condition.dtype}"

    try:
        out_shape = broadcast_shapes([c.shape, a.shape, b.shape])
    except ValueError as exc:
        raise RuntimeError(str(exc)) from exc

    if out is None:
        out = torch.empty(out_shape, dtype=result_type, device=device)

    if _has_uniform_storage(c) and not out.is_complex():
        if tuple(out.shape) == tuple(out_shape):
            return _where_uniform_condition(c, a, b, out)

    ndim = max(c.ndim, a.ndim, b.ndim)
    where_inner.instantiate(ndim)
    where_inner(c, a, b, out0=out)
    return out


@triton.jit
def _where_rows_kernel(
    condition,
    x,
    y,
    out,
    rows,
    WIDTH: tl.constexpr,
    TILE: tl.constexpr,
    PARTS: tl.constexpr,
    SCALAR: tl.constexpr,
    FULL: tl.constexpr,
):
    cols = tl.arange(0, WIDTH)
    if SCALAR:
        fill = tl.load(y)
    if PARTS > 1:
        # Each tile lies within one row, so only one input is needed.
        for pid in range(tl.program_id(0), rows * PARTS, tl.num_programs(0)):
            offset = pid * WIDTH + cols
            if tl.load(condition + pid // PARTS):
                tl.store(out + offset, tl.load(x + offset))
            else:
                if SCALAR:
                    tl.store(out + offset, tl.full((WIDTH,), fill, tl.int16))
                else:
                    tl.store(out + offset, tl.load(y + offset))
        return
    for pid in range(tl.program_id(0), tl.cdiv(rows, TILE), tl.num_programs(0)):
        row = pid * TILE + tl.arange(0, TILE)
        live = True if FULL else row < rows
        pred = tl.load(condition + row, live, other=False)
        offset = row[:, None] * WIDTH + cols[None, :]
        mask = True if FULL else live[:, None]
        a = tl.load(x + offset, mask, other=0)
        b = fill if SCALAR else tl.load(y + offset, mask, other=0)
        tl.store(out + offset, tl.where(pred[:, None], a, b), mask)


def _where_rows(condition, x, y):
    if not (
        x.ndim >= 2
        and x.dtype == y.dtype == torch.bfloat16
        and condition.dtype == torch.bool
        and condition.ndim == x.ndim
        and condition.size(0) == condition.numel() == x.size(0)
        and (y.ndim == 0 or x.shape == y.shape)
        and x.device == y.device == condition.device
        and x.device.type == "npu"
        and x.is_contiguous()
        and y.is_contiguous()
        and condition.is_contiguous()
        and 0 < x.numel() < 2**31
    ):
        return None
    rows = x.size(0)
    width = x.numel() // rows
    parts = 1
    while width > 8192 and width % 2 == 0:
        width //= 2
        parts *= 2
    if width % 16 or width > 8192:
        return None
    tile = 1 << ((8192 // width).bit_length() - 1)
    out = torch.empty_like(x)
    cores = get_vector_core_count(x.device, CORE_NUM)
    # Select raw words to preserve signed zeros and NaN payloads.
    launch(
        _where_rows_kernel,
        min(cores, triton.cdiv(rows * parts, tile)),
        (condition, x.view(torch.int16), y.view(torch.int16), out.view(torch.int16)),
        (rows, width, tile, parts, y.ndim == 0, rows % tile == 0),
    )
    return out


@triton.jit
def _where_i64_kernel(
    condition,
    x,
    y,
    out,
    n,
    X_SCALAR: tl.constexpr,
    Y_SCALAR: tl.constexpr,
    BLOCK: tl.constexpr,
):
    word = tl.arange(0, 2)
    if X_SCALAR:
        a0, a1 = tl.load(x), tl.load(x + 1)
    if Y_SCALAR:
        b0, b1 = tl.load(y), tl.load(y + 1)
    for pid in range(tl.program_id(0), tl.cdiv(n, BLOCK), tl.num_programs(0)):
        i = pid * BLOCK + tl.arange(0, BLOCK)
        live = i < n
        offsets = i[:, None] * 2 + word[None, :]
        pred = tl.load(condition + i, live, other=False)
        if X_SCALAR or Y_SCALAR:
            # Broadcasting a two-word row can scalarize on Ascend. Broadcast
            # its low and high words independently and interleave once.
            if not X_SCALAR:
                a0, a1 = tl.split(tl.load(x + offsets, live[:, None], other=0))
            if not Y_SCALAR:
                b0, b1 = tl.split(tl.load(y + offsets, live[:, None], other=0))
            value = tl.join(tl.where(pred, a0, b0), tl.where(pred, a1, b1))
        else:
            a = tl.load(x + offsets, live[:, None], other=0)
            b = tl.load(y + offsets, live[:, None], other=0)
            value = tl.where(pred[:, None], a, b)
        tl.store(out + offsets, value, live[:, None])


def _where_i64(condition, x, y):
    if not (
        x.dtype == y.dtype == torch.int64
        and condition.dtype == torch.bool
        and (not x.ndim or x.shape == condition.shape)
        and (not y.ndim or y.shape == condition.shape)
        and x.device.type == "npu"
        and x.device == y.device == condition.device
        and x.is_contiguous()
        and y.is_contiguous()
        and condition.is_contiguous()
        and 0 < condition.numel() < 2**30
    ):
        return None
    n = condition.numel()
    out = x.new_empty(condition.shape)
    block = 1024 if n >= 32768 else 256
    cores = get_vector_core_count(x.device, CORE_NUM)
    launch(
        _where_i64_kernel,
        min(cores, triton.cdiv(n, block)),
        (
            condition,
            x.unsqueeze(-1).view(torch.int32),
            y.unsqueeze(-1).view(torch.int32),
            out.unsqueeze(-1).view(torch.int32),
        ),
        (n, not x.ndim, not y.ndim, block),
    )
    return out


def where_self(condition, self, other):
    logger.debug("GEMS_ASCEND WHERE_SELF")
    if all(isinstance(t, torch.Tensor) for t in (condition, self, other)):
        result = (_where_i64 if self.dtype == torch.int64 else _where_rows)(
            condition, self, other
        )
        if result is not None:
            return result
    return where_self_out(condition, self, other)


def where_scalar_self(condition, self, other):
    logger.debug("GEMS_ASCEND WHERE_SCALAR_SELF")
    return where_self_out(condition, self, other)


def where_scalar_other(condition, self, other):
    logger.debug("GEMS_ASCEND WHERE_SCALAR_OTHER")
    return where_self_out(condition, self, other)
