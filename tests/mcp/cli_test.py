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
import importlib
import runpy
import sys
import warnings
from collections.abc import Sequence
from importlib.abc import MetaPathFinder
from importlib.machinery import ModuleSpec
from types import ModuleType

import pytest

import lightworks.mcp as package
from lightworks.mcp import cli
from lightworks.mcp.cli import INCOMPATIBLE_MCP_MESSAGE, MISSING_MCP_MESSAGE


class _BlockMcp(MetaPathFinder):
    """Import finder behaving as if the mcp package is not installed."""

    def find_spec(
        self,
        fullname: str,
        _path: Sequence[str] | None,
        _target: ModuleType | None = None,
    ) -> ModuleSpec | None:
        """Raises the error Python gives for a missing mcp package."""
        if fullname == "mcp" or fullname.startswith("mcp."):
            msg = f"No module named '{fullname}'"
            raise ModuleNotFoundError(msg, name=fullname)
        return None


class TestCli:
    """Tests for the lightworks-mcp command line entry point."""

    def test_missing_mcp_message(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """Checks a clear message is shown when the mcp extra is missing."""
        for name in list(sys.modules):
            if name == "mcp" or name.startswith("mcp."):
                monkeypatch.delitem(sys.modules, name)
        monkeypatch.setattr(sys, "meta_path", [_BlockMcp(), *sys.meta_path])
        monkeypatch.delitem(sys.modules, "lightworks.mcp.server", raising=False)
        with pytest.raises(SystemExit) as exc:
            cli.main()
        assert exc.value.code == 1
        assert capsys.readouterr().err.strip() == MISSING_MCP_MESSAGE

    def test_incompatible_mcp_message(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """Checks a missing mcp submodule reports an incompatible version."""
        monkeypatch.setitem(sys.modules, "mcp.server.mcpserver", None)
        monkeypatch.delitem(sys.modules, "lightworks.mcp.server", raising=False)
        with pytest.raises(SystemExit) as exc:
            cli.main()
        assert exc.value.code == 1
        assert capsys.readouterr().err.strip() == INCOMPATIBLE_MCP_MESSAGE

    def test_other_missing_module_raised(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Checks unrelated missing modules are not reported as mcp."""

        def fail(name: str) -> None:
            raise ModuleNotFoundError(name, name="mcpx")

        monkeypatch.setattr(importlib, "import_module", fail)
        with pytest.raises(ModuleNotFoundError):
            cli.main()

    def test_main_module_guarded(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Checks importing __main__ does not start the server."""
        calls: list[int] = []
        monkeypatch.setattr(cli, "main", lambda: calls.append(1))
        monkeypatch.delitem(
            sys.modules, "lightworks.mcp.__main__", raising=False
        )
        importlib.import_module("lightworks.mcp.__main__")
        assert calls == []
        sys.modules.pop("lightworks.mcp.__main__")
        monkeypatch.delattr(package, "__main__", raising=False)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            runpy.run_module("lightworks.mcp", run_name="__main__")
        assert calls == [1]
        assert "lightworks.mcp.__main__" not in sys.modules

    def test_import_lightworks_does_not_import_mcp_sdk(self) -> None:
        """Checks importing lightworks does not import the mcp package."""
        code = (
            "import sys, lightworks; assert 'mcp' not in sys.modules; "
            "assert 'lightworks.mcp' not in sys.modules"
        )

        async def run() -> int:
            proc = await asyncio.create_subprocess_exec(
                sys.executable, "-c", code
            )
            return await proc.wait()

        assert asyncio.run(asyncio.wait_for(run(), 60)) == 0
