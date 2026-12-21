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

import asyncio
import importlib.util
import sys

import pytest

if importlib.util.find_spec("mcp") is not None:
    from mcp.client.client import Client
    from mcp.client.stdio import StdioServerParameters
    from mcp.types import TextContent

    from lightworks.mcp import tools
    from lightworks.mcp.server import create_server

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("mcp") is None, reason="mcp not installed"
)

TOOL_NAMES = {
    "get_version",
    "search_api",
    "get_api_docs",
    "list_api",
    "list_guides",
    "read_guide",
}
TIMEOUT = 60


class TestServer:
    """Tests for the Lightworks MCP server."""

    def test_tools_registered_read_only(self) -> None:
        """Checks the six tools are registered and flagged read-only."""
        tools = asyncio.run(create_server().list_tools())
        assert {t.name for t in tools} == TOOL_NAMES
        assert "list_api" in create_server().instructions
        assert "lightworks.remote" in create_server().instructions
        assert "from lightworks.remote import" in create_server().instructions
        assert all(
            t.annotations is not None and t.annotations.read_only_hint
            for t in tools
        )

    def test_tool_descriptions_clean(self) -> None:
        """Checks tool descriptions carry no raw docstring whitespace."""
        tools = asyncio.run(create_server().list_tools())
        for tool in tools:
            description = tool.description or ""
            assert description
            assert description == description.strip()
            assert not any(
                line.startswith("    ") for line in description.splitlines()
            )

    def test_tool_parameters_described(self) -> None:
        """Checks every tool parameter has a description in its schema."""
        params = {}
        for tool in asyncio.run(create_server().list_tools()):
            for name, schema in tool.input_schema.get("properties", {}).items():
                params[tool.name, name] = schema
                assert schema.get("description"), (tool.name, name)
        assert set(params) == {
            ("search_api", "query"),
            ("search_api", "limit"),
            ("get_api_docs", "name"),
            ("list_api", "module"),
            ("read_guide", "name"),
        }
        name = params["get_api_docs", "name"]["description"]
        assert "lightworks_remote.QPU" in name

    def test_call_tools_in_memory(self) -> None:
        """Calls every tool through an in-memory client."""

        async def call(
            client: Client, name: str, args: dict[str, object]
        ) -> str:
            result = await client.call_tool(name, args)
            assert result.structured_content is None
            assert len(result.content) == 1
            content = result.content[0]
            assert isinstance(content, TextContent)
            return content.text

        async def run() -> dict[str, str]:
            async with Client(create_server()) as c:
                return {
                    "v": await call(c, "get_version", {}),
                    "s": await call(
                        c, "search_api", {"query": "sampler", "limit": 3}
                    ),
                    "d": await call(
                        c, "get_api_docs", {"name": "PhotonicCircuit.bs"}
                    ),
                    "a": await call(c, "list_api", {"module": "qubit"}),
                    "l": await call(c, "list_guides", {}),
                    "r": await call(
                        c, "read_guide", {"name": "getting-started"}
                    ),
                }

        out = asyncio.run(asyncio.wait_for(run(), TIMEOUT))
        assert out["v"] == tools.get_version()
        assert out["s"] == tools.search_api("sampler", 3)
        assert out["d"] == tools.get_api_docs("PhotonicCircuit.bs")
        assert out["a"] == tools.list_api("qubit")
        assert "`lightworks.qubit.CNOT`" in out["a"]
        assert out["l"] == tools.list_guides()
        assert out["r"] == tools.read_guide("getting-started")
        assert out["v"].startswith("Lightworks version:")
        assert "`lightworks.Sampler`" in out["s"]
        assert out["d"].startswith("# `lightworks.PhotonicCircuit.bs`")
        assert "getting-started" in out["l"]
        assert out["r"].lstrip().startswith("# Getting started")

    def test_stdio_subprocess_roundtrip(self) -> None:
        """Calls a tool on a real server subprocess over stdio."""

        async def run() -> str:
            params = StdioServerParameters(
                command=sys.executable, args=["-m", "lightworks.mcp"]
            )
            async with Client(params) as c:
                result = await c.call_tool("get_version", {})
                content = result.content[0]
            assert isinstance(content, TextContent)
            return content.text

        text = asyncio.run(asyncio.wait_for(run(), TIMEOUT))
        assert text.startswith("Lightworks version:")
