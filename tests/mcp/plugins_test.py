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

import importlib
from importlib.metadata import EntryPoint

import pytest

from lightworks.mcp.plugins import ENTRY_POINT_GROUP, Plugin, discover


def _entry_point(name: str, value: str) -> EntryPoint:
    """Creates an entry point in the group read by the MCP server."""
    return EntryPoint(name=name, value=value, group=ENTRY_POINT_GROUP)


class TestPlugins:
    """Unit tests for the discovery of MCP extensions."""

    def test_discover_valid(self, test_plugin: Plugin) -> None:
        """Checks an extension bound on lightworks is discovered."""
        d = discover([_entry_point("testplugin", "lw_test_plugin")])
        assert d.plugins == (test_plugin,)
        assert d.failures == ()
        assert test_plugin.alias == "lightworks.testplugin"
        assert test_plugin.package == "lw_test_plugin"

    def test_plugin_guides_directory(self, test_plugin: Plugin) -> None:
        """Checks the guides directory is found only when it exists."""
        assert test_plugin.guides is not None
        assert (test_plugin.guides / "getting-started.md").is_file()
        bare = importlib.import_module("lw_bare_plugin")
        assert Plugin("bare", bare, "1").guides is None
        job = importlib.import_module("lw_test_plugin.job")
        assert Plugin("job", job, "1").guides is None

    @pytest.mark.parametrize(
        ("name", "value", "reason"),
        [
            ("_hidden", "lw_test_plugin", "invalid name"),
            ("not-a-name", "lw_test_plugin", "invalid name"),
            ("testplugin", "lw_missing_plugin", "ModuleNotFoundError"),
            ("testplugin", "lw_test_plugin:Device", "must name a module"),
            ("emulator", "lightworks.emulator", "part of lightworks"),
            ("unbound", "lw_test_plugin", "not imported as lightworks.unbound"),
        ],
    )
    @pytest.mark.usefixtures("test_plugin")
    def test_discover_failures(
        self, name: str, value: str, reason: str
    ) -> None:
        """Checks an invalid entry point is reported and not loaded."""
        d = discover([_entry_point(name, value)])
        assert d.plugins == ()
        assert d.failures[0].name == name
        assert reason in d.failures[0].reason

    @pytest.mark.usefixtures("test_plugin")
    def test_discover_duplicate(self) -> None:
        """Checks a repeated name is loaded once and reported."""
        ep = _entry_point("testplugin", "lw_test_plugin")
        d = discover([ep, ep])
        assert len(d.plugins) == 1
        assert "duplicate" in d.failures[0].reason

    @pytest.mark.usefixtures("test_plugin")
    def test_discover_failure_does_not_hide_others(self) -> None:
        """Checks a broken extension does not stop others from loading."""
        d = discover(
            [
                _entry_point("broken", "lw_missing_plugin"),
                _entry_point("testplugin", "lw_test_plugin"),
            ]
        )
        assert [p.name for p in d.plugins] == ["testplugin"]
        assert [f.name for f in d.failures] == ["broken"]

    @pytest.mark.usefixtures("test_plugin")
    def test_discover_version(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Checks the version falls back to unknown without a source."""
        ep = _entry_point("testplugin", "lw_test_plugin")
        assert discover([ep]).plugins[0].version == "0.1.0"
        module = importlib.import_module("lw_test_plugin")
        monkeypatch.delattr(module, "__version__")
        assert discover([ep]).plugins[0].version == "unknown"

    def test_installed_plugins_load_cleanly(self) -> None:
        """Checks any extension installed in this environment loads."""
        assert discover().failures == ()
