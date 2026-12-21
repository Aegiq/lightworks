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

"""Fixtures for the MCP server tests."""

import importlib
from collections.abc import Iterator
from pathlib import Path

import pytest

import lightworks
from lightworks.mcp import plugins
from lightworks.mcp.api_index import get_index
from lightworks.mcp.plugins import Discovery, Plugin

PLUGIN_DATA = Path(__file__).parent / "plugin_data"


@pytest.fixture(scope="session", autouse=True)
def _hide_installed_plugins() -> Iterator[None]:
    """
    Hides any extension installed in the environment, so that the results
    of the core tests do not depend on it.
    """
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(plugins, "get_discovery", lambda: Discovery((), ()))
        get_index.cache_clear()
        yield
    get_index.cache_clear()


@pytest.fixture
def test_plugin(monkeypatch: pytest.MonkeyPatch) -> Plugin:
    """
    Provides the test extension, bound as lightworks.testplugin in the way
    lightworks binds its optional plugins.
    """
    monkeypatch.syspath_prepend(str(PLUGIN_DATA))
    module = importlib.import_module("lw_test_plugin")
    monkeypatch.setattr(lightworks, "testplugin", module, raising=False)
    return Plugin("testplugin", module, "0.1.0")


@pytest.fixture
def with_test_plugin(
    test_plugin: Plugin, monkeypatch: pytest.MonkeyPatch
) -> Iterator[Plugin]:
    """
    Makes the test extension the only discovered extension, as seen by the
    shared index and the tool functions.
    """
    discovery = Discovery((test_plugin,), ())
    monkeypatch.setattr(plugins, "get_discovery", lambda: discovery)
    get_index.cache_clear()
    yield test_plugin
    get_index.cache_clear()
