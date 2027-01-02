"""Options flow regression tests against a real Home Assistant Core (offline).

Needs homeassistant, pytest and pytest-asyncio. Only dummy token values are used.
"""
from pathlib import Path
import json
import socket
import sys
import time
from types import MappingProxyType, SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
import pytest_asyncio

from homeassistant import bootstrap, loader
from homeassistant.config_entries import ConfigEntries, ConfigEntry, ConfigEntryState
from homeassistant.core import HomeAssistant
from homeassistant.data_entry_flow import FlowResultType
from homeassistant.exceptions import OAuth2TokenRequestConnectionError

DOMAIN = "hisense_ac_plugin"
COMPONENTS = Path(__file__).resolve().parents[1] / "custom_components"


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("network access attempted")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)


@pytest_asyncio.fixture
async def hass(tmp_path):
    (tmp_path / "custom_components").symlink_to(COMPONENTS)
    sys.path.insert(0, str(tmp_path))
    for name in [m for m in sys.modules if m.split(".")[0] == "custom_components"]:
        del sys.modules[name]
    instance = HomeAssistant(str(tmp_path))
    loader.async_setup(instance)
    instance.config_entries = ConfigEntries(instance, {})
    await bootstrap.async_load_base_functionality(instance)
    yield instance
    await instance.async_stop(force=True)
    sys.path.remove(str(tmp_path))


@pytest_asyncio.fixture
async def retry_entry(hass):
    """A config entry driven into setup_retry by a failing token refresh."""
    entry = ConfigEntry(
        data={
            "auth_implementation": DOMAIN,
            "implementation": DOMAIN,
            "token": {
                "access_token": "dummy",
                "refresh_token": "dummy",
                "expires_at": time.time() - 3600,
            },
        },
        discovery_keys=MappingProxyType({}),
        domain=DOMAIN,
        minor_version=1,
        options={},
        source="user",
        subentries_data=(),
        title="test",
        unique_id=DOMAIN,
        version=1,
    )
    hass.config_entries._entries[entry.entry_id] = entry
    with patch(
        "homeassistant.helpers.oauth2.async_token_request",
        side_effect=OAuth2TokenRequestConnectionError(domain=DOMAIN),
    ):
        await hass.config_entries.async_setup(entry.entry_id)
        await hass.async_block_till_done()
    assert entry.state is ConfigEntryState.SETUP_RETRY
    assert entry.entry_id not in hass.data[DOMAIN]
    return entry


async def _submit(hass, entry, user_input):
    flow = await hass.config_entries.options.async_init(entry.entry_id)
    return await hass.config_entries.options.async_configure(
        flow["flow_id"], user_input
    )


async def test_form_opens_in_setup_retry(hass, retry_entry):
    result = await hass.config_entries.options.async_init(retry_entry.entry_id)
    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "init"


@pytest.mark.parametrize("action", ["refresh_devices", "refresh_token"])
async def test_action_in_setup_retry_reports_not_loaded(hass, retry_entry, action):
    before = dict(retry_entry.data)
    with patch(
        "homeassistant.helpers.oauth2.async_token_request", new_callable=AsyncMock
    ) as request:
        result = await _submit(hass, retry_entry, {action: True})
    assert result["type"] is FlowResultType.FORM
    assert result["errors"] == {"base": "not_loaded"}
    request.assert_not_called()
    assert dict(retry_entry.data) == before


async def test_submit_without_action_in_setup_retry(hass, retry_entry):
    result = await _submit(hass, retry_entry, {})
    assert result["type"] is FlowResultType.CREATE_ENTRY


async def test_refresh_devices_with_coordinator(hass, retry_entry):
    async def devices():
        return {"id": "device"}

    coordinator = SimpleNamespace(
        api_client=SimpleNamespace(async_get_devices=devices()),
        async_refresh=AsyncMock(),
    )
    hass.data[DOMAIN][retry_entry.entry_id] = coordinator
    result = await _submit(hass, retry_entry, {"refresh_devices": True})
    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert coordinator._devices == {"id": "device"}
    coordinator.async_refresh.assert_awaited_once()
    hass.data[DOMAIN].clear()


@pytest.mark.parametrize(
    "name", ["strings.json", "translations/cs.json", "translations/zh-Hans.json"]
)
def test_not_loaded_is_translated(name):
    content = json.loads((COMPONENTS / DOMAIN / name).read_text())
    assert content["options"]["error"]["not_loaded"]
