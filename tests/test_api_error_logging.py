"""A server echoing the access token back must not get it into the logs.

The real API client and WebSocket loop run against a fake HTTP server which
returns whatever token it actually received. Offline, synthetic token only.
"""
import asyncio
import importlib
import json
import logging
import signal
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import aiohttp
import pytest
from multidict import CIMultiDict, CIMultiDictProxy
from yarl import URL

from test_options_flow import DOMAIN, no_network  # noqa: F401
from test_token_persistence import config_dir  # noqa: F401

PACKAGE = f"custom_components.{DOMAIN}"
# Digits only, so that it can also come back as a JSON number
TOKEN = "905517283640192837465019283"


@pytest.fixture(autouse=True)
def levels(caplog, config_dir):
    caplog.set_level(logging.DEBUG)


def assert_info_and_above_clean(caplog):
    formatter = logging.Formatter()
    records = [r for r in caplog.records if r.levelno >= logging.INFO]
    for record in records:
        where = f"{record.name}:{record.lineno}"
        try:
            text = formatter.format(record)  # includes any traceback
        except TypeError:
            text = f"{record.msg} {record.args} {record.exc_text}"
        assert TOKEN not in text, f"token in {where}"
        assert record.exc_info is None and record.stack_info is None, where
        args = record.args if isinstance(record.args, tuple) else ()
        assert not any(isinstance(a, BaseException) for a in args), where
    return [r.getMessage() for r in records]


def request_info(url, token):
    headers = CIMultiDictProxy(CIMultiDict({"accessToken": token}))
    return aiohttp.RequestInfo(URL(url), "POST", headers, URL(url))


def nested(token):
    try:
        try:
            raise OSError(f"socket {token}")
        except OSError as err:
            raise ValueError(f"wrapped {token}") from err
    except ValueError as err:
        error = aiohttp.ClientConnectionError(f"lost {token}")
        error.__context__ = err
        return error


def reply(kind, url, token):
    """Return (status, body text) or raise, using the token the server saw."""
    if kind == "result_code":
        return 200, json.dumps({"resultCode": 7, "msg": f"bad token {token}"})
    if kind == "result_code_numeric":
        return 200, json.dumps({"resultCode": int(token), "msg": "failure"})
    if kind == "result_code_string":
        return 200, json.dumps({"resultCode": token, "msg": token})
    if kind == "not_json":
        return 200, f"<html>{token}</html>"
    if kind == "not_object":
        return 200, json.dumps([token])
    if kind == "http_500":
        return 500, token
    if kind == "nested":
        raise nested(token)
    if kind == "timeout":
        raise TimeoutError(token)
    if kind == "payload":
        raise aiohttp.ClientPayloadError(f"{url}?token={token}")
    raise AssertionError(kind)


# kind -> what the API log must say instead of the response content
EXPECTED = {
    "result_code": "type=HisenseApiError status=None http_status=200",
    "result_code_numeric": "type=HisenseApiError status=None http_status=200",
    "result_code_string":
        "type=HisenseApiError status=None http_status=200",
    "not_json": "type=HisenseApiError cause=JSONDecodeError status=None "
        "http_status=200",
    "not_object": "type=HisenseApiError status=None http_status=200",
    "http_500": "type=ClientResponseError status=500 http_status=500",
    "nested": "type=ClientConnectionError cause=OSError status=None "
        "http_status=None",
    "timeout": "type=TimeoutError status=None http_status=None",
    "payload": "type=ClientPayloadError status=None http_status=None",
}


def server(kind, fail_on):
    """A fake aiohttp session; the request number `fail_on` echoes the token."""
    seen = []

    class Request:
        def __init__(self, method, url, data=None, headers=None):
            self.url = url
            sent = (headers or {}).get("accessToken") or json.loads(data)["accessToken"]
            seen.append(sent)
            self.number = len(seen)

        async def __aenter__(self):
            if self.number == fail_on:
                self.status, self.body = reply(kind, self.url, seen[-1])
            else:
                self.status, self.body = 200, json.dumps({"resultCode": 0})
            self.headers = {"X-Echo": seen[-1]}
            return self

        async def __aexit__(self, *args):
            return False

        async def text(self):
            return self.body

        def raise_for_status(self):
            if self.status >= 400:
                raise aiohttp.ClientResponseError(
                    request_info(self.url, seen[-1]), (), status=self.status,
                    message=seen[-1], headers=self.headers,
                )

    return SimpleNamespace(request=Request), seen


def api_client(session):
    module = importlib.import_module(f"{PACKAGE}.api")
    oauth = SimpleNamespace(
        session=session,
        async_ensure_token_valid=AsyncMock(),
        async_get_access_token=AsyncMock(return_value=TOKEN),
    )
    hass = SimpleNamespace(data={}, config=SimpleNamespace(time_zone="UTC"))
    return module, module.HisenseApiClient(hass, oauth)


async def run_websocket(client, session=None):
    """One pass of the real reconnect loop, stopped at its first sleep."""
    module = importlib.import_module(f"{PACKAGE}.websocket")
    with patch.object(module, "async_get_clientsession", lambda hass: session):
        websocket = module.HisenseWebSocket(None, client, lambda message: None)

    async def sleep(delay):
        websocket._closing = True

    fake = SimpleNamespace(sleep=sleep, timeout=asyncio.timeout)
    with patch.object(module, "asyncio", fake):
        await asyncio.wait_for(websocket._connect_ws_loop(), 5)


@pytest.mark.parametrize("fail_on", [1, 2], ids=["register", "notification_info"])
@pytest.mark.parametrize("kind", EXPECTED)
async def test_echo_through_websocket_path(caplog, kind, fail_on):
    session, seen = server(kind, fail_on)
    _, client = api_client(session)
    caplog.clear()
    await run_websocket(client)
    assert seen == [TOKEN] * fail_on  # the server really received it
    messages = assert_info_and_above_clean(caplog)
    assert any(m.endswith(f"request failed: {EXPECTED[kind]}") for m in messages)
    assert not any("result_code" in m for m in messages)


@pytest.mark.parametrize("kind", EXPECTED)
async def test_raised_error_is_unchanged(kind):
    """Only logging changed: callers still get the same exception and text."""
    session, _ = server(kind, 1)
    module, client = api_client(session)
    with pytest.raises(module.HisenseApiError) as raised:
        await client._api_request("POST", "/synthetic", data={})
    text = str(raised.value)
    prefix = (
        "HTTP request failed: "
        if kind in ("http_500", "nested", "payload")
        else "API request failed: "
    )
    assert text.startswith(prefix)
    if kind not in ("result_code_string", "result_code_numeric"):
        assert TOKEN in text or kind == "not_object"
    assert raised.value.__context__ is not None


class Hung(BaseException):
    pass


@contextmanager
def watchdog(seconds=3):
    def expired(*args):
        raise Hung("exception chain traversal did not finish")

    previous = signal.signal(signal.SIGALRM, expired)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


def cycle(kind=RuntimeError):
    first, second = kind(TOKEN), ValueError(TOKEN)
    first.__context__, second.__context__ = second, first
    return first


async def test_cyclic_context_in_websocket_log(caplog):
    session = SimpleNamespace(ws_connect=AsyncMock())
    _, client = api_client(server("timeout", 0)[0])
    client.oauth_session.async_get_access_token.side_effect = cycle()
    client._api_request = AsyncMock(side_effect=cycle())
    with watchdog():
        await run_websocket(client, session)
    messages = assert_info_and_above_clean(caplog)
    assert any("type=RuntimeError cause=ValueError" in m for m in messages)


@pytest.mark.parametrize(("error", "expected"), [(RuntimeError, False),
                                                 (TimeoutError, True)])
def test_cyclic_context_in_retry_decision(error, expected):
    module = importlib.import_module(f"{PACKAGE}.coordinator")
    with watchdog():
        assert module._is_temporary(cycle(error)) is expected


def chained(context=None, cause=None, suppress=False):
    error = RuntimeError("outer")
    error.__context__ = context
    if cause is not None:
        error.__cause__ = cause  # also sets __suppress_context__
    if suppress:
        error.__suppress_context__ = True
    return error


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (chained(context=TimeoutError(), suppress=True), True),
        (chained(context=TimeoutError(), cause=ValueError()), True),
        (chained(cause=TimeoutError()), False),
        (chained(context=ValueError(), cause=TimeoutError()), False),
    ],
    ids=["from_none", "other_cause", "cause_only", "cause_not_context"],
)
def test_retry_decision_follows_context_only(error, expected):
    """What the log shows does not decide the retry: that follows __context__."""
    module = importlib.import_module(f"{PACKAGE}.coordinator")
    assert module._is_temporary(error) is expected
