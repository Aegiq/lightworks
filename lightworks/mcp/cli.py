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

"""Command line entry point for the Lightworks MCP server."""

import importlib
import sys

MISSING_MCP_MESSAGE = (
    "The Lightworks MCP server requires the optional 'mcp' dependency. "
    "Install it with: pip install lightworks[mcp]"
)
INCOMPATIBLE_MCP_MESSAGE = (
    "The installed 'mcp' package is not compatible with the Lightworks MCP "
    "server. Install a supported version with: pip install lightworks[mcp]"
)


def main() -> None:
    """Runs the Lightworks MCP server over stdio."""
    try:
        server = importlib.import_module("lightworks.mcp.server")
    except ModuleNotFoundError as e:
        if e.name == "mcp":
            message = MISSING_MCP_MESSAGE
        elif e.name is not None and e.name.startswith("mcp."):
            message = INCOMPATIBLE_MCP_MESSAGE
        else:
            raise
        sys.stderr.write(message + "\n")
        raise SystemExit(1) from e
    server.create_server().run("stdio")
