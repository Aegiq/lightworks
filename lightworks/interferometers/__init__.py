# Copyright 2024 - 2026 Aegiq Ltd.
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

"""
Lightworks Interferometers
==========================

For the simulation of noisy interferometric circuits, enabling various
quantities of the circuit to be assigned to variable error distributions.
"""

from . import dists
from .error_model import ErrorModel
from .reck import Reck

__all__ = ["ErrorModel", "Reck", "dists"]
