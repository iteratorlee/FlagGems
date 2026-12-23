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

import pytest
import torch

import flag_gems

from . import base, utils


def _input_fn(shape, dtype, device):
    inp = utils.generate_tensor_input(shape, dtype, device)
    mask = utils.generate_tensor_input(shape, dtype, device) < 0.3
    value = 1024

    yield inp, mask, value


@pytest.mark.masked_fill
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_masked_fill():
    bench = base.GenericBenchmark(
        op_name="masked_fill", input_fn=_input_fn, torch_op=torch.masked_fill
    )
    bench.run()


@pytest.mark.masked_fill_
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_masked_fill_inplace():
    bench = base.GenericBenchmark(
        op_name="masked_fill_",
        input_fn=_input_fn,
        torch_op=lambda a, b, c: a.masked_fill_(b, c),
        is_inplace=True,
    )

    bench.run()


@pytest.mark.masked_fill_scalar
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_masked_fill_scalar():
    bench = base.GenericBenchmark(
        op_name="masked_fill_scalar", input_fn=_input_fn, torch_op=torch.masked_fill
    )
    bench.run()


@pytest.mark.masked_fill_scalar_
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_masked_fill_scalar_inplace():
    bench = base.GenericBenchmark(
        op_name="masked_fill_scalar_",
        input_fn=_input_fn,
        torch_op=lambda a, b, c: a.masked_fill_(b, c),
        is_inplace=True,
    )
    bench.run()


class AscendMaskedFillBenchmark(base.Benchmark):
    def get_input_iter(self, dtype):
        x = torch.arange(4096, device=self.device, dtype=dtype)
        yield x, x.remainder(2) == 0, 0


@pytest.mark.masked_fill
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend masked_fill workload"
)
def test_masked_fill_ascend_trace():
    bench = AscendMaskedFillBenchmark(
        op_name="masked_fill", torch_op=torch.masked_fill, dtypes=[torch.int64]
    )
    bench.set_gems(flag_gems.masked_fill)
    bench.run()


@pytest.mark.masked_fill_
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend masked_fill_ workload"
)
def test_masked_fill_ascend_trace_inplace():
    bench = AscendMaskedFillBenchmark(
        op_name="masked_fill_", torch_op=torch.Tensor.masked_fill_, dtypes=[torch.int64]
    )
    bench.set_gems(flag_gems.masked_fill_)
    bench.run()
