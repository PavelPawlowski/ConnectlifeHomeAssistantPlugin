"""Options flow and OAuth code must not log secrets. Synthetic markers only, offline."""
import json
import logging
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from aiohttp import ClientConnectionError, ClientResponseError

from homeassistant.data_entry_flow import FlowResultType
from homeassistant.helpers import oauth2

from test_options_flow import DOMAIN, _submit, hass, no_network, retry_entry  # noqa: F401

PACKAGE = f"custom_components.{DOMAIN}"
SANITIZED = (f"{PACKAGE}.config_flow", f"{PACKAGE}.oauth2")


def mark(name):
    # The common tail also catches logged token fragments.
    return f"SYNTH-SECRET-{name}-ZQTAILZQ"


def assert_clean(caplog, core=True):
    formatter = logging.Formatter()
    leaks = [
        f"{record.name}:{record.lineno}"
        for record in caplog.get_records("call")
        # Own modules at every level; everything else at INFO and above.
        if (record.name in SANITIZED or (core and record.levelno >= logging.INFO))
        and any(m in formatter.format(record) for m in ("SYNTH-SECRET", "ZQTAIL"))
    ]
    assert not leaks, f"secret marker logged at {leaks}"


def success_body():
    return {
        "access_token": mark("new-access"),
        "refresh_token": mark("new-refresh"),
        "expires_in": 3600,
        "id_token": mark("id"),
        mark("key"): {"nested": mark("nested")},
    }


def token_endpoint(status=200, body=None, error=None):
    """Patch only the HTTP session; Core's token request code stays real."""
    request_info = SimpleNamespace(real_url=mark("url"), method="POST")

    class Response:
        def __init__(self):
            self.status = status
            self.request_info, self.history, self.headers = request_info, (), None

        async def text(self):
            return mark("error-body")

        async def json(self):
            if isinstance(body, Exception):
                raise body
            return json.loads(json.dumps(body))

        def raise_for_status(self):
            if status >= 400:
                raise ClientResponseError(
                    request_info, (), status=status, message=mark("reason")
                )

    async def post(*args, **kwargs):
        if error:
            raise error
        return Response()

    return patch.object(
        oauth2, "async_get_clientsession", lambda hass: SimpleNamespace(post=post)
    )


def loaded(hass, entry, **api):
    token = {
        "access_token": mark("old-access"),
        "refresh_token": mark("old-refresh"),
        "expires_at": time.time() - 10,
    }
    hass.config_entries.async_update_entry(
        entry, data={**entry.data, "token": token}
    )
    coordinator = SimpleNamespace(
        api_client=SimpleNamespace(**api),
        async_refresh=AsyncMock(),
    )
    hass.data[DOMAIN][entry.entry_id] = coordinator
    return coordinator


@pytest.fixture(autouse=True)
def debug_logs(caplog):
    caplog.set_level(logging.DEBUG, logger=PACKAGE)


async def test_options_token_success(hass, retry_entry, caplog):
    loaded(hass, retry_entry)
    with token_endpoint(body=success_body()):
        result = await _submit(hass, retry_entry, {"refresh_token": True})
    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert retry_entry.data["token"]["access_token"] == mark("new-access")
    assert retry_entry.data["token"]["id_token"] == mark("id")
    hass.data[DOMAIN].clear()
    assert_clean(caplog)


@pytest.mark.parametrize(
    "response",
    [
        {"status": 400},
        {"status": 503},
        {"error": ClientConnectionError(mark("connection"))},
        {"error": RuntimeError(mark("runtime"))},
        {"body": ValueError(mark("bad-json"))},
        {"body": [mark("list")]},
        {"body": mark("string")},
        {"body": {"access_token": None, "detail": mark("null")}},
        {"body": {"access_token": {"v": mark("dict")}}},
        {"body": {"access_token": mark("a"), "expires_in": mark("expiry")}},
    ],
    ids=[
        "400", "503", "connection", "runtime", "bad_json", "list", "string",
        "null_access_token", "dict_access_token", "bad_expiry",
    ],
)
async def test_options_token_failure(hass, retry_entry, caplog, response):
    loaded(hass, retry_entry)
    data = dict(retry_entry.data)
    with token_endpoint(**response):
        result = await _submit(hass, retry_entry, {"refresh_token": True})
    assert result["errors"] == {"base": "token_refresh_failed"}
    assert dict(retry_entry.data) == data
    hass.data[DOMAIN].clear()
    assert_clean(caplog)


async def test_options_device_exception(hass, retry_entry, caplog):
    async def devices():
        raise RuntimeError(mark("device"))

    loaded(hass, retry_entry, async_get_devices=devices())
    result = await _submit(hass, retry_entry, {"refresh_devices": True})
    assert result["errors"] == {"base": "refresh_failed"}
    hass.data[DOMAIN].clear()
    assert_clean(caplog)


async def test_wrapper_session_refresh(hass, retry_entry, caplog):
    from custom_components.hisense_ac_plugin.oauth2 import (
        HisenseOAuth2Implementation,
        OAuth2Session,
    )

    hass.config_entries.async_update_entry(
        retry_entry,
        data={
            **retry_entry.data,
            "token": {
                "refresh_token": mark("old"),
                "expires_at": 1,
                "extra": mark("extra"),
            },
        },
    )
    session = OAuth2Session(hass, HisenseOAuth2Implementation(hass), retry_entry)
    with token_endpoint(body=success_body()):
        assert await session.async_get_access_token() == mark("new-access")
    await session.close()
    assert_clean(caplog)


async def _start_login(hass):
    flow = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": "user"}
    )
    return await hass.config_entries.flow.async_configure(
        flow["flow_id"], {"confirm_auth": True}
    )


async def test_login_flow(hass, caplog):
    result = await _start_login(hass)
    assert result["type"] is FlowResultType.EXTERNAL_STEP
    with token_endpoint(body=success_body()), patch(
        f"{PACKAGE}.async_setup_entry", return_value=True
    ):
        await hass.config_entries.flow.async_configure(
            result["flow_id"],
            {
                "code": mark("code"),
                "state": {"redirect_uri": mark("redirect")},
                "error_description": mark("description"),
            },
        )
        done = await hass.config_entries.flow.async_configure(result["flow_id"])
    assert done["type"] is FlowResultType.CREATE_ENTRY
    assert done["data"]["token"]["access_token"] == mark("new-access")
    assert_clean(caplog)


async def test_authorize_url_exception(hass, caplog):
    with patch(
        "homeassistant.helpers.config_entry_oauth2_flow."
        "LocalOAuth2Implementation.async_generate_authorize_url",
        side_effect=RuntimeError(mark("authorize")),
    ):
        result = await _start_login(hass)
    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "authorize_url_fail"
    assert_clean(caplog)


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ({"status": 503}, "type=OAuth2TokenRequestTransientError status=503"),
        ({"status": 401}, "type=OAuth2TokenRequestReauthError status=401"),
        (
            {"error": ClientConnectionError(mark("connection"))},
            "type=OAuth2TokenRequestConnectionError status=None",
        ),
        (
            {"body": {"msg": mark("msg")}},
            "has_access_token=False has_expiry=False",
        ),
    ],
)
async def test_categorical_diagnostic(hass, retry_entry, caplog, response, expected):
    with token_endpoint(**response):
        await hass.config_entries.async_reload(retry_entry.entry_id)
        await hass.async_block_till_done()
    assert any(
        r.name == f"{PACKAGE}.oauth2"
        and r.levelno == logging.WARNING
        and expected in r.getMessage()
        for r in caplog.records
    )
    # Core itself logs str(exception) (status, reason phrase, token URL) on setup
    # failure; changing that would change the raised exception, so only our
    # modules are checked here.
    assert_clean(caplog, core=False)
