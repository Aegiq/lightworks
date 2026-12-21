# Copyright 2026 - 2026 Aegiq Ltd.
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

"""Jobs of the test extension."""


class Job:
    """
    A submitted test job.

    Args:

        device (str) : The name of the device the job was submitted to.

    """

    def __init__(self, device: str) -> None:
        self._device = device

    @property
    def device(self) -> str:
        """The name of the device the job was submitted to."""
        return self._device
