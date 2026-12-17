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
Distributions used by an ErrorModel to assign values to the quantities of an
interferometer, such as beam splitter reflectivities, losses and phase offsets.
Constant returns a fixed value, Gaussian and TopHat return random values from
a normal or uniform distribution, and Distribution is the base class for
custom distributions.
"""

from .constant import Constant
from .distribution import Distribution
from .gaussian import Gaussian
from .top_hat import TopHat

__all__ = ["Constant", "Distribution", "Gaussian", "TopHat"]
