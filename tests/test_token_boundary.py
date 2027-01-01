"""Token request boundary: validate before mutating, sanitize propagated errors.

Real HA Core setup, flow managers and OAuth helper; only the HTTP session and
coordinator are faked. Synthetic markers only, offline.
"""
import asyncio
import copy
import logging
import time
from types import MappingProxyType
from unittest.mock import AsyncMock, patch

import pytest
from aiohttp import ClientConnectionError, ContentTypeError

from homeassistant.config_entries import ConfigEntry, ConfigEntryState
from homeassistant.data_entry_flow import FlowResultType

from test_log_sanitization import _start_login, loaded, mark, token_endpoint
from test_options_flow import DOMAIN, _submit, hass, no_network, retry_entry  # noqa: F401

PACKAGE = f"custom_components.{DOMAIN}"
# Core logs raw error details here at DEBUG; that cannot be fixed by us.
CORE_DEBUG_LOGGER = "homeassistant.helpers.oauth2"

OK = {"access_token": mark("access"), "expires_in": 3600, "x": mark("extra")}


def without(key):
    return {k: v for k, v in OK.items() if k != key}


INVALID = {
    "empty_mapping": {},
    "list": [mark("list")],
    "string": mark("string"),
    "null": None,
    "no_access": without("access_token"),
    "empty_access": {**OK, "access_token": ""},
    "null_access": {**OK, "access_token": None},
    "int_access": {**OK, "access_token": 7},
    "dict_access": {**OK, "access_token": {"v": mark("v")}},
    "list_access": {**OK, "access_token": [mark("v")]},
    "no_expiry": without("expires_in"),
    "empty_expires_in": {**OK, "expires_in": ""},
    "string_expires_in": {**OK, "expires_in": mark("expires")},
    "null_expires_in": {**OK, "expires_in": None},
    "bool_expires_in": {**OK, "expires_in": True},
    "zero_expires_in": {**OK, "expires_in": 0},
    "negative_expires_in": {**OK, "expires_in": -5},
    "infinite_expires_in": {**OK, "expires_in": float("inf")},
    "empty_expires_at": {**OK, "expires_at": ""},
    "string_expires_at": {**OK, "expires_at": mark("at")},
    "null_expires_at": {**OK, "expires_at": None},
    "past_expires_at": {**OK, "expires_at": 1},
    "int_refresh": {**OK, "refresh_token": 7},
    "dict_refresh": {**OK, "refresh_token": {"v": mark("v")}},
}


@pytest.fixture(autouse=True)
def all_levels(caplog):
    caplog.set_level(logging.DEBUG)


def assert_no_marker(caplog):
    formatter = logging.Formatter()
    leaks = sorted(
        {
            f"{r.name}:{r.levelname}:{r.lineno}"
            for when in ("setup", "call")
            for r in caplog.get_records(when)
            if r.name != CORE_DEBUG_LOGGER
            and any(m in formatter.format(r) for m in ("SYNTH-SECRET", "ZQTAIL"))
        }
    )
    assert not leaks, f"secret marker logged at {leaks}"


async def reload(hass, entry):
    await hass.config_entries.async_reload(entry.entry_id)
    await hass.async_block_till_done()


def wrapper(hass, entry, refresh_token="old-r"):
    from custom_components.hisense_ac_plugin.oauth2 import (
        HisenseOAuth2Implementation,
        OAuth2Session,
    )

    token = {"access_token": "old-a", "refresh_token": refresh_token, "expires_at": 1}
    hass.config_entries.async_update_entry(entry, data={**entry.data, "token": token})
    return OAuth2Session(hass, HisenseOAuth2Implementation(hass), entry)


@pytest.mark.parametrize("body", INVALID.values(), ids=INVALID)
async def test_invalid_refresh_options(hass, retry_entry, caplog, body):
    loaded(hass, retry_entry)
    data = copy.deepcopy(dict(retry_entry.data))
    with token_endpoint(body=body):
        result = await _submit(hass, retry_entry, {"refresh_token": True})
    assert result["type"] is FlowResultType.FORM
    assert result["errors"] == {"base": "token_refresh_failed"}
    assert dict(retry_entry.data) == data
    hass.data[DOMAIN].clear()
    assert_no_marker(caplog)


@pytest.mark.parametrize("body", INVALID.values(), ids=INVALID)
async def test_invalid_refresh_setup(hass, retry_entry, caplog, body):
    data = copy.deepcopy(dict(retry_entry.data))
    with token_endpoint(body=body):
        await reload(hass, retry_entry)
    assert dict(retry_entry.data) == data
    assert retry_entry.state is ConfigEntryState.SETUP_RETRY
    assert retry_entry.error_reason_translation_key == "oauth2_helper_refresh_transient"
    assert_no_marker(caplog)


@pytest.mark.parametrize("body", INVALID.values(), ids=INVALID)
async def test_invalid_refresh_wrapper(hass, retry_entry, caplog, body):
    session = wrapper(hass, retry_entry)
    token = session.token
    try:
        with token_endpoint(body=body), pytest.raises(Exception):
            await session.async_ensure_token_valid()
        assert session.token == token
    finally:
        await session.close()
    assert_no_marker(caplog)


# response refresh_token -> expected stored refresh_token
ROTATION = {
    "rotated": ({"refresh_token": "new-r"}, "new-r"),
    "omitted": ({}, "dummy"),
    "null": ({"refresh_token": None}, "dummy"),
    "empty": ({"refresh_token": ""}, "dummy"),
}


@pytest.mark.parametrize(("extra", "expected"), ROTATION.values(), ids=ROTATION)
@pytest.mark.parametrize("path", ["options", "setup", "wrapper"])
async def test_valid_rotation(hass, retry_entry, caplog, path, extra, expected):
    body = {"access_token": "new-a", "expires_in": 3600, **extra}
    with token_endpoint(body=body):
        if path == "options":
            original = dict(retry_entry.data["token"])
            loaded(hass, retry_entry)
            hass.config_entries.async_update_entry(
                retry_entry, data={**retry_entry.data, "token": original}
            )
            await _submit(hass, retry_entry, {"refresh_token": True})
            token = retry_entry.data["token"]
            hass.data[DOMAIN].clear()
        elif path == "setup":
            with patch(
                f"{PACKAGE}.coordinator."
                "HisenseACPluginDataUpdateCoordinator.async_setup",
                return_value=False,
            ):
                await reload(hass, retry_entry)
            token = retry_entry.data["token"]
        else:
            session = wrapper(hass, retry_entry, refresh_token="dummy")
            await session.async_ensure_token_valid()
            token = session.token
            await session.close()
    assert token["access_token"] == "new-a"
    assert token["refresh_token"] == expected
    assert token["expires_at"] > time.time() + 3500


async def test_server_expiry_without_expires_in_is_accepted(hass, retry_entry):
    coordinator = loaded(hass, retry_entry)
    body = {"access_token": "new-a", "expires_at": time.time() + 3600}
    with token_endpoint(body=body):
        result = await _submit(hass, retry_entry, {"refresh_token": True})
    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert retry_entry.data["token"]["access_token"] == "new-a"
    hass.data[DOMAIN].clear()


RETRY = ConfigEntryState.SETUP_RETRY
ERROR = ConfigEntryState.SETUP_ERROR
TRANSIENT = "oauth2_helper_refresh_transient"
REAUTH = "oauth2_helper_reauth_required"


def content_type_error():
    from types import SimpleNamespace

    return ContentTypeError(
        SimpleNamespace(real_url=mark("url")), (), status=200, message=mark("ctype")
    )


FAILURES = {
    "400": ({"status": 400}, ERROR, REAUTH),
    "401": ({"status": 401}, ERROR, REAUTH),
    "429": ({"status": 429}, RETRY, TRANSIENT),
    "500": ({"status": 500}, RETRY, TRANSIENT),
    "503": ({"status": 503}, RETRY, TRANSIENT),
    "content_type": (
        {"body": content_type_error()}, RETRY, "oauth2_helper_refresh_failed"
    ),
    "connection": (
        {"error": ClientConnectionError(mark("connection"))}, RETRY, TRANSIENT
    ),
    "bad_json": ({"body": ValueError(mark("json"))}, RETRY, TRANSIENT),
    "timeout": ({"error": asyncio.TimeoutError(mark("timeout"))}, RETRY, TRANSIENT),
    "runtime": ({"error": RuntimeError(mark("runtime"))}, ERROR, None),
}


@pytest.mark.parametrize(("response", "state", "key"), FAILURES.values(), ids=FAILURES)
async def test_setup_failure_is_sanitized(
    hass, retry_entry, caplog, response, state, key
):
    data = copy.deepcopy(dict(retry_entry.data))
    with token_endpoint(**response):
        await reload(hass, retry_entry)
    assert retry_entry.state is state
    assert retry_entry.error_reason_translation_key == key
    assert "SYNTH" not in str(retry_entry.reason)
    assert dict(retry_entry.data) == data
    assert_no_marker(caplog)


@pytest.mark.parametrize("response", [f[0] for f in FAILURES.values()], ids=FAILURES)
async def test_propagated_error_has_no_chain(hass, retry_entry, response):
    from custom_components.hisense_ac_plugin.oauth2 import HisenseOAuth2Implementation

    with token_endpoint(**response):
        with pytest.raises(Exception) as raised:
            await HisenseOAuth2Implementation(hass).async_refresh_token(
                {"refresh_token": "dummy"}
            )
    error = raised.value
    assert error.__cause__ is None
    assert error.__context__ is None
    assert "SYNTH" not in f"{error!s}{error!r}{getattr(error, 'request_info', '')}"


@pytest.mark.parametrize(
    ("response", "reason"),
    [
        ({"body": without("expires_in")}, "oauth_failed"),
        ({"body": without("access_token")}, "oauth_failed"),
        ({"body": {**OK, "expires_in": mark("expires")}}, "oauth_failed"),
        (
            {"body": {**without("expires_in"), "expires_at": 4102444800}},
            "oauth_failed",
        ),
        ({"status": 401}, "oauth_unauthorized"),
        ({"status": 503}, "oauth_failed"),
    ],
    ids=["no_expiry", "no_access", "string_expiry", "only_expires_at", "401", "503"],
)
async def test_invalid_login(hass, caplog, response, reason):
    result = await _start_login(hass)
    with token_endpoint(**response), patch(
        f"{PACKAGE}.async_setup_entry", return_value=True
    ):
        await hass.config_entries.flow.async_configure(
            result["flow_id"], {"code": "c", "state": {"redirect_uri": "r"}}
        )
        done = await hass.config_entries.flow.async_configure(result["flow_id"])
    assert done["type"] is FlowResultType.ABORT
    assert done["reason"] == reason
    assert not hass.config_entries.async_entries(DOMAIN)
    assert_no_marker(caplog)


# --- loaded options cases derived from QA ---


def second_entry(hass):
    entry = ConfigEntry(
        data={"token": {}}, discovery_keys=MappingProxyType({}), domain=DOMAIN,
        minor_version=1, options={}, source="user", subentries_data=(),
        title="other", unique_id="other", version=1,
    )
    hass.config_entries._entries[entry.entry_id] = entry
    return entry


async def test_loaded_no_action(hass, retry_entry):
    coordinator = loaded(hass, retry_entry)
    data = copy.deepcopy(dict(retry_entry.data))
    with patch(
        "homeassistant.helpers.oauth2.async_token_request", new_callable=AsyncMock
    ) as request:
        result = await _submit(hass, retry_entry, {})
    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert dict(retry_entry.data) == data
    request.assert_not_called()
    coordinator.async_refresh.assert_not_awaited()
    hass.data[DOMAIN].clear()


@pytest.mark.parametrize("device_fails", [False, True])
@pytest.mark.parametrize("token_fails", [False, True])
async def test_both_actions_two_entries(
    hass, retry_entry, caplog, device_fails, token_fails
):
    async def devices():
        if device_fails:
            raise RuntimeError(mark("device"))
        return {"id": "device"}

    other_entry = second_entry(hass)
    other = loaded(hass, other_entry)
    other_data = copy.deepcopy(dict(other_entry.data))
    unused = devices()
    other.api_client.async_get_devices = unused
    coordinator = loaded(hass, retry_entry, async_get_devices=devices())
    body = {} if token_fails else OK
    with token_endpoint(body=body):
        result = await _submit(
            hass, retry_entry, {"refresh_devices": True, "refresh_token": True}
        )
    unused.close()
    if token_fails:
        assert result["errors"] == {"base": "token_refresh_failed"}
        assert retry_entry.data["token"]["access_token"] == mark("old-access")
    else:
        # The token action is independent of the device action's outcome
        assert retry_entry.data["token"]["access_token"] == mark("access")
        if device_fails:
            assert result["errors"] == {"base": "refresh_failed"}
        else:
            assert result["type"] is FlowResultType.CREATE_ENTRY
    assert coordinator.async_refresh.await_count == (0 if device_fails else 1)
    other.async_refresh.assert_not_awaited()
    assert dict(other_entry.data) == other_data
    hass.data[DOMAIN].clear()
    assert_no_marker(caplog)
