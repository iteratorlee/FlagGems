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

from flag_gems.ops.sub import sub as _generic_sub
from flag_gems.runtime.backend._ascend.utils.integer_binary import integer_binary

logger = logging.getLogger(__name__)


def sub(A, B, *, alpha=1):
    logger.debug("GEMS_ASCEND SUB")
    if isinstance(A, torch.Tensor) and isinstance(B, torch.Tensor):
        result = integer_binary(A, B, alpha, True)
        if result is not None:
            return result
    return _generic_sub(A, B, alpha=alpha)
