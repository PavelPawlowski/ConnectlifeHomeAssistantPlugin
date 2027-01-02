"""ABA updates, unusable replacements, closed sessions, cleanup, timeout retry.

Real HA Core with synthetic HTTP behind barriers. Offline, synthetic tokens only.
"""
import asyncio
import copy
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from homeassistant.config_entries import ConfigEntryState
from homeassistant.core import CoreState
from homeassistant.data_entry_flow import FlowResultType

from test_log_sanitization import _start_login
from test_options_flow import DOMAIN, _submit, no_network  # noqa: F401
from test_token_lifecycle import (  # noqa: F401
    ROTATED,
    expire,
    held,
    no_token_in_logs,
    replacement,
    set_token,
    settle,
)
from test_token_persistence import (  # noqa: F401
    add,
    config_dir,
    flush,
    response,
    running,
    session_of,
    stored_token,
)

PACKAGE = f"custom_components.{DOMAIN}"
TRANSIENT = "oauth2_helper_refresh_transient"
REPLIES = {"success": ROTATED, "401": (401, {}), "timeout": TimeoutError()}


def start(hass, entry, path):
    if path == "runtime":
        return session_of(hass, entry).async_get_access_token()
    if path == "options":
        return _submit(hass, entry, {"refresh_token": True})
    return hass.config_entries.async_reload(entry.entry_id)


# --- ABA and update semantics ---


@pytest.mark.parametrize("reply", REPLIES.values(), ids=REPLIES)
@pytest.mark.parametrize("restore", ["equal_copy", "same_object"])
@pytest.mark.parametrize("path", ["runtime", "options", "setup"])
async def test_aba_discards_stale_result(config_dir, path, restore, reply):
    async with running(config_dir) as hass:
        entry = await add(hass)
        if path == "setup":
            expire(hass, entry)
        original = entry.data["token"]
        expected = copy.deepcopy(original)
        async with held(reply) as http:
            task = asyncio.create_task(start(hass, entry, path))
            await http.started.wait()
            set_token(hass, entry, replacement())
            set_token(
                hass,
                entry,
                original if restore == "same_object" else copy.deepcopy(expected),
            )
            http.gate.set()
            if path == "setup":
                await task
                # The restored credentials are expired: retry, never accept
                assert entry.state is ConfigEntryState.SETUP_RETRY
                assert entry.error_reason_translation_key == TRANSIENT
            elif path == "runtime":
                assert await task == expected["access_token"]
            else:
                await task
        assert http.posted == ["a-refresh-0"]
        assert entry.data["token"] == expected
    assert stored_token(config_dir, entry.entry_id) == expected


@pytest.mark.parametrize("change", ["metadata", "expiry", "identical"])
async def test_update_without_new_credentials_keeps_response(config_dir, change):
    async with running(config_dir) as hass:
        entry = await add(hass)
        async with held(ROTATED) as http:
            task = asyncio.create_task(session_of(hass, entry).async_get_access_token())
            await http.started.wait()
            token = dict(entry.data["token"])
            if change == "metadata":
                token["extra"] = "changed"
            if change == "expiry":
                token["expires_at"] += 1
            set_token(hass, entry, token)
            http.gate.set()
            assert await task == "a-access-1"
        assert entry.data["token"]["refresh_token"] == "a-refresh-1"
        if change == "metadata":
            assert entry.data["token"]["extra"] == "changed"


# --- expired or malformed replacement ---


def unusable(kind):
    token = replacement()
    if kind == "expired":
        token["expires_at"] = 1
    elif kind == "expires_within_skew":
        token["expires_at"] = time.time() + 5
    elif kind == "no_expiry":
        del token["expires_at"]
    elif kind == "string_expiry":
        token["expires_at"] = "soon"
    elif kind == "no_access":
        del token["access_token"]
    elif kind == "empty_access":
        token["access_token"] = ""
    elif kind == "int_access":
        token["access_token"] = 7
    return token


UNUSABLE = [
    "expired", "expires_within_skew", "no_expiry", "string_expiry",
    "no_access", "empty_access", "int_access",
]


@pytest.mark.parametrize("reply", REPLIES.values(), ids=REPLIES)
@pytest.mark.parametrize("kind", UNUSABLE)
@pytest.mark.parametrize("path", ["runtime", "options", "setup"])
async def test_unusable_replacement_is_not_success(config_dir, path, kind, reply):
    async with running(config_dir) as hass:
        entry = await add(hass)
        if path == "setup":
            expire(hass, entry)
        token = unusable(kind)
        async with held(reply) as http:
            task = asyncio.create_task(start(hass, entry, path))
            await http.started.wait()
            set_token(hass, entry, token)
            http.gate.set()
            if path == "runtime":
                with pytest.raises(Exception) as raised:
                    await task
                assert type(raised.value).__name__ == (
                    "OAuth2TokenRequestConnectionError"
                )
                assert raised.value.__context__ is None
            elif path == "options":
                result = await task
                assert result["type"] is FlowResultType.FORM
                assert result["errors"] == {"base": "token_refresh_failed"}
            else:
                await task
                assert entry.state is ConfigEntryState.SETUP_RETRY
                assert entry.error_reason_translation_key == TRANSIENT
        # No immediate retry with the replacement
        assert http.posted == ["a-refresh-0"]
        assert entry.data["token"] == token
    assert stored_token(config_dir, entry.entry_id) == token


async def test_next_call_refreshes_expired_replacement_once(config_dir):
    async with running(config_dir) as hass:
        entry = await add(hass)
        session = session_of(hass, entry)
        async with held(ROTATED, response(2)) as http:
            task = asyncio.create_task(session.async_get_access_token())
            await http.started.wait()
            set_token(hass, entry, replacement(expires_at=1))
            http.gate.set()
            with pytest.raises(Exception):
                await task
            assert await session.async_get_access_token() == "a-access-2"
        assert http.posted == ["a-refresh-0", "n-refresh-0"]


# --- closed session and cleanup ---


async def test_closed_session_exposes_no_token(config_dir):
    async with running(config_dir) as hass:
        entry = await add(hass)
        session = session_of(hass, entry)
        assert await hass.config_entries.async_unload(entry.entry_id)
        async with held(ROTATED) as http:
            http.gate.set()
            with pytest.raises(Exception, match="closed") as raised:
                await session.async_get_access_token()
        assert "-access-" not in str(raised.value)
        assert session.token == {}
        assert http.posted == []


async def test_unload_during_refresh_gives_old_caller_no_token(config_dir):
    async with running(config_dir) as hass:
        entry = await add(hass)
        async with held(ROTATED) as http:
            task = asyncio.create_task(session_of(hass, entry).async_get_access_token())
            await http.started.wait()
            assert await hass.config_entries.async_unload(entry.entry_id)
            http.gate.set()
            with pytest.raises(Exception, match="closed"):
                await task
        assert entry.data["token"]["refresh_token"] == "a-refresh-1"


async def test_unload_stops_websocket_waiting_for_token(config_dir):
    async with running(config_dir) as hass:
        entry = await add(hass)
        coordinator = hass.data[DOMAIN][entry.entry_id]
        from custom_components.hisense_ac_plugin.websocket import HisenseWebSocket

        with patch(f"{PACKAGE}.websocket.async_get_clientsession"):
            websocket = HisenseWebSocket(
                hass, coordinator.api_client, lambda message: None
            )
        websocket._register_phone_code = AsyncMock(return_value=True)
        websocket._get_notification_info = AsyncMock(
            return_value=SimpleNamespace(
                hb_interval=30,
                hb_fail_times=3,
                push_channels=[],
                push_server_ip="invalid",
                push_server_ssl_port=1,
            )
        )
        websocket.session = SimpleNamespace(ws_connect=AsyncMock())
        coordinator._websocket = websocket
        coordinator._websocket_connected = True
        async with held(ROTATED) as http:
            await websocket.async_connect()
            task = websocket._task
            await http.started.wait()
            assert await hass.config_entries.async_unload(entry.entry_id)
            assert task.done()
            http.gate.set()
            await settle()
        websocket.session.ws_connect.assert_not_called()
        assert entry.data["token"]["refresh_token"] == "a-refresh-1"


@pytest.mark.parametrize("failure", ["websocket_disconnect", "api_cleanup"])
async def test_cleanup_error_still_closes_session(config_dir, failure):
    async with running(config_dir) as hass:
        entry = await add(hass)
        coordinator = hass.data[DOMAIN][entry.entry_id]
        session = session_of(hass, entry)
        broken = AsyncMock(side_effect=RuntimeError("synthetic"))
        if failure == "api_cleanup":
            coordinator.api_client.async_cleanup = broken
        else:
            coordinator._websocket = SimpleNamespace(async_disconnect=broken)
            coordinator._websocket_connected = True
        assert await hass.config_entries.async_unload(entry.entry_id)
        broken.assert_awaited_once()
        assert session.session.closed
        assert session.token == {}


async def test_failed_coordinator_setup_cleans_up(config_dir):
    async with running(config_dir) as hass:
        entry = await add(hass)
        from custom_components.hisense_ac_plugin import coordinator as module

        seen = []

        async def failing_setup(self):
            seen.append(self.api_client.oauth_session)
            return False

        cls = module.HisenseACPluginDataUpdateCoordinator
        with patch.object(cls, "async_setup", failing_setup), patch.object(
            cls, "async_unload", autospec=True
        ) as unload:
            await hass.config_entries.async_reload(entry.entry_id)
        assert entry.state is ConfigEntryState.SETUP_ERROR
        assert unload.await_count == 2  # the loaded one, then the failed one
        assert seen[0].session.closed
        assert seen[0].token == {}


# --- timeout is retried ---


async def test_runtime_timeout_is_recoverable(config_dir):
    async with running(config_dir) as hass:
        entry = await add(hass)
        before = copy.deepcopy(dict(entry.data))
        session = session_of(hass, entry)
        async with held(TimeoutError(), ROTATED) as http:
            http.gate.set()
            with pytest.raises(Exception) as raised:
                await session.async_get_access_token()
            assert type(raised.value).__name__ == "OAuth2TokenRequestConnectionError"
            assert dict(entry.data) == before
            assert http.posted == ["a-refresh-0"]  # no loop inside one call
            assert await session.async_get_access_token() == "a-access-1"


async def test_setup_timeout_is_retried_by_home_assistant(config_dir):
    async with running(config_dir) as hass:
        entry = await add(hass)
        expire(hass, entry)
        # HA only arms its retry timer once it is running
        hass.set_state(CoreState.running)
        async with held(TimeoutError(), ROTATED) as http:
            http.gate.set()
            await hass.config_entries.async_reload(entry.entry_id)
            assert entry.state is ConfigEntryState.SETUP_RETRY
            assert entry.error_reason_translation_key == TRANSIENT
            # HA's first retry comes after about 5 seconds, without our help
            async with asyncio.timeout(15):
                while entry.state is not ConfigEntryState.LOADED:
                    await asyncio.sleep(0.2)
        assert http.posted == ["a-refresh-0", "a-refresh-0"]
        assert entry.data["token"]["refresh_token"] == "a-refresh-1"


async def test_login_timeout_is_unchanged(config_dir):
    async with running(config_dir) as hass:
        result = await _start_login(hass)
        with patch(
            "homeassistant.helpers.oauth2.async_token_request",
            side_effect=TimeoutError(),
        ):
            await hass.config_entries.flow.async_configure(
                result["flow_id"], {"code": "c", "state": {"redirect_uri": "r"}}
            )
            done = await hass.config_entries.flow.async_configure(result["flow_id"])
        assert done["reason"] == "oauth_timeout"
