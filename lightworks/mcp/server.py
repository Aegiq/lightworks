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

"""MCP server exposing read-only tools for the Lightworks public API."""

import inspect
from collections.abc import Callable
from typing import Annotated

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations
from pydantic import Field

import lightworks
from lightworks.mcp import tools

INSTRUCTIONS = (
    "Provides read-only documentation for the installed version of "
    "Lightworks, so answers describe that version rather than any other. "
    "Use list_api for an overview of every public module, class and "
    "function, and search_api to find a name. Use get_api_docs to get the "
    "signature and docstring of a name. Use list_guides and read_guide for "
    "conventions and workflows, such as building circuits and running tasks. "
    "Installed extensions, such as lightworks.remote, are documented under "
    "their lightworks name and their guides are listed with a prefix, e.g. "
    "'remote/...'. Use an extension as an attribute, e.g. lw.remote.QPU, or "
    "import from its own package, which get_version gives, as 'from "
    "lightworks.remote import ...' does not work."
)

Query = Annotated[
    str,
    Field(
        description=(
            "Search words, case-insensitive. Every whitespace-separated word "
            "must match part of a name or a whole word of its summary, e.g. "
            "'beam splitter' or 'Sampler'."
        )
    ),
]
Limit = Annotated[
    int,
    Field(
        description=(
            "Maximum number of results, from 1 to 100 (default 20). Values "
            "outside this range are clamped."
        )
    ),
]
ApiName = Annotated[
    str,
    Field(
        description=(
            "Name of a class, function, method, property, attribute or "
            "module, either qualified (e.g. 'lightworks.PhotonicCircuit.bs', "
            "'lw.emulator.Source') or bare when unambiguous (e.g. "
            "'PhotonicCircuit.bs', 'Source'). The 'lw.' alias is accepted. "
            "Extension names such as 'lightworks.remote.QPU' or "
            "'lightworks_remote.QPU' are accepted when installed."
        )
    ),
]
ModuleName = Annotated[
    str,
    Field(
        description=(
            'Module to list, e.g. "lightworks" (default, the whole API), '
            '"qubit" or "lw.emulator".'
        )
    ),
]
GuideName = Annotated[
    str,
    Field(
        description=(
            "Name of a guide as given by list_guides, e.g. 'getting-started'."
        )
    ),
]


def create_server() -> MCPServer:
    """
    Creates the Lightworks MCP server with all tools registered.

    Returns:

        MCPServer : The configured server, ready to run.

    """
    server = MCPServer(
        "lightworks",
        version=lightworks.__version__,
        instructions=INSTRUCTIONS,
    )
    read_only = ToolAnnotations(read_only_hint=True)

    def tool(fn: Callable[..., str]) -> Callable[..., str]:
        """
        Registers a function as a read-only tool with text-only results.

        Args:

            fn (Callable) : The tool function, documented for the client.

        Returns:

            Callable : The registered function.

        """
        return server.tool(
            description=inspect.cleandoc(fn.__doc__ or ""),
            annotations=read_only,
            structured_output=False,
        )(fn)

    @tool
    def get_version() -> str:
        """
        Get the installed Lightworks version and the extensions documented
        with it. Use this to check which version the documentation returned by
        the other tools describes, and whether an extension failed to load.
        """
        return tools.get_version()

    @tool
    def search_api(query: Query, limit: Limit = 20) -> str:
        """
        Search the Lightworks public API by name and docstring summary. Returns
        a ranked list of matching classes, functions and methods with their
        canonical names. Use this first to find the name to pass to
        get_api_docs.
        """
        return tools.search_api(query, limit)

    @tool
    def get_api_docs(name: ApiName) -> str:
        """
        Get the signature, docstring and members of a Lightworks class,
        function, method, property, attribute or module, e.g.
        "lightworks.Sampler", "lightworks.settings.max_threads" or
        "PhotonicCircuit.bs". The "lw." alias is accepted, and bare names such
        as "Source" work when they are unambiguous. If the name is unknown or
        ambiguous, close matches are suggested.
        """
        return tools.get_api_docs(name)

    @tool
    def list_api(module: ModuleName = "lightworks") -> str:
        """
        List the names of every public module, class, function and object
        under a module, grouped by module, without summaries. Use this for a
        quick overview of the API, then call get_api_docs on a name.
        """
        return tools.list_api(module)

    @tool
    def list_guides() -> str:
        """
        List the available Lightworks guides with a short description of each.
        Use this to find conventions and workflows, then read one with
        read_guide.
        """
        return tools.list_guides()

    @tool
    def read_guide(name: GuideName) -> str:
        """
        Read a Lightworks guide in full, including tested code examples. Use
        the names given by list_guides, e.g. "getting-started".
        """
        return tools.read_guide(name)

    return server
