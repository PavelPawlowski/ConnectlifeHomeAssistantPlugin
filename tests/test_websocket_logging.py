"""The WebSocket client must not log anything that can carry the access token.

Offline: aiohttp's real ws_connect runs, only its HTTP request is faked.
"""
import asyncio
import importlib
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import aiohttp
import pytest
from multidict import CIMultiDict, CIMultiDictProxy
from yarl import URL

from test_options_flow import DOMAIN, no_network  # noqa: F401
from test_token_persistence import config_dir  # noqa: F401

PACKAGE = f"custom_components.{DOMAIN}"
LOGGER = f"{PACKAGE}.websocket"
TOKEN = "SYNTH-ACCESS-TOKEN-MARKER"


def request_info(url):
    headers = CIMultiDictProxy(CIMultiDict({"accessToken": TOKEN}))
    return aiohttp.RequestInfo(URL(url), "GET", headers, URL(url))


def make_client(session, api_client=None):
    module = importlib.import_module(LOGGER)
    if api_client is None:
        api_client = SimpleNamespace(
            oauth_session=SimpleNamespace(
                async_get_access_token=AsyncMock(return_value=TOKEN)
            )
        )
    with patch.object(module, "async_get_clientsession", lambda hass: session):
        client = module.HisenseWebSocket(None, api_client, lambda message: None)
    client._notification_info = SimpleNamespace(
        hb_interval=30,
        hb_fail_times=3,
        push_channels=[],
        push_server_ip="push.invalid",
        push_server_ssl_port=443,
    )
    return module, client


async def run_loop(module, client, attempts):
    """Run the reconnect loop for a number of failures; return retry delays."""
    delays = []

    async def sleep(delay):
        delays.append(delay)
        if len(delays) == attempts:
            client._closing = True

    fake = SimpleNamespace(sleep=sleep, timeout=asyncio.timeout)
    with patch.object(module, "asyncio", fake):
        await asyncio.wait_for(client._connect_ws_loop(), 5)
    return delays


def assert_clean(caplog, logger=None):
    formatter = logging.Formatter()
    for record in caplog.records:
        if logger and record.name != logger:
            continue
        text = formatter.format(record)
        assert TOKEN not in text, f"token in {record.name}:{record.lineno}"
        assert record.exc_info is None and record.stack_info is None
        # Handlers may serialize the arguments themselves
        if record.name == LOGGER:
            args = record.args if isinstance(record.args, tuple) else ()
            assert not any(isinstance(a, BaseException) for a in args)


def errors(caplog):
    return [
        r.getMessage()
        for r in caplog.records
        if r.name == LOGGER and r.levelno == logging.ERROR
    ]


@pytest.fixture(autouse=True)
def all_levels(caplog, config_dir):
    caplog.set_level(logging.DEBUG)


@pytest.mark.parametrize("status", [401, 403, 500, 200])
async def test_rejected_handshake(caplog, status):
    urls = []
    session = aiohttp.ClientSession()

    async def request(method, url, **kwargs):
        urls.append(str(url))
        return SimpleNamespace(
            status=status,
            headers=CIMultiDictProxy(CIMultiDict({"X-Echo": TOKEN})),
            request_info=request_info(url),
            history=(),
            close=lambda: None,
        )

    try:
        module, client = make_client(session)
        with patch.object(session, "request", request):
            delays = await run_loop(module, client, 3)
    finally:
        await session.close()

    assert all(TOKEN in url for url in urls) and len(urls) == 3
    assert delays == [5, 10, 20]
    assert client._fail_count == 3
    assert client._notification_info is None  # refreshed after repeated failures
    assert_clean(caplog)
    assert errors(caplog)[0] == (
        "WebSocket connection failed. Retrying in 5s: "
        f"type=WSServerHandshakeError status={status}"
    )


def chained():
    try:
        try:
            raise ValueError(f"inner {TOKEN}")
        except ValueError as err:
            raise RuntimeError(f"outer {TOKEN}") from err
    except RuntimeError as err:
        return err


URL_WITH_TOKEN = f"wss://push.invalid/ws/?token={TOKEN}"
EXCEPTIONS = {
    "response_url_headers": lambda: aiohttp.ClientResponseError(
        request_info(URL_WITH_TOKEN), (), status=502, message=TOKEN,
        headers=CIMultiDict({"accessToken": TOKEN}),
    ),
    "invalid_url": lambda: aiohttp.InvalidURL(URL_WITH_TOKEN),
    "connection": lambda: aiohttp.ClientConnectionError(URL_WITH_TOKEN),
    "timeout": lambda: TimeoutError(URL_WITH_TOKEN),
    "chained": chained,
}


@pytest.mark.parametrize("make", EXCEPTIONS.values(), ids=EXCEPTIONS)
async def test_connection_exception(caplog, make):
    error = make()
    session = SimpleNamespace(ws_connect=AsyncMock(side_effect=error))
    module, client = make_client(session)
    assert await run_loop(module, client, 2) == [5, 10]
    assert session.ws_connect.await_count == 2
    assert_clean(caplog)
    assert f"type={type(error).__name__} " in errors(caplog)[0]


async def test_token_error_before_connecting(caplog):
    session = SimpleNamespace(ws_connect=AsyncMock())
    module, client = make_client(session)
    client.api_client.oauth_session.async_get_access_token.side_effect = (
        RuntimeError(TOKEN)
    )
    assert await run_loop(module, client, 1) == [5]
    session.ws_connect.assert_not_called()
    assert_clean(caplog)
    assert errors(caplog) == [
        "WebSocket connection failed. Retrying in 5s: type=RuntimeError status=None"
    ]


async def test_closing_logs_nothing(caplog):
    module, client = make_client(SimpleNamespace())

    async def fail(*args, **kwargs):
        client._closing = True
        raise RuntimeError(TOKEN)

    client.session = SimpleNamespace(ws_connect=fail)
    assert await run_loop(module, client, 1) == []
    assert errors(caplog) == []


@pytest.mark.parametrize("step", ["_register_phone_code", "_get_notification_info"])
async def test_api_client_echo(caplog, step):
    """The real API client puts server text into its exception."""
    api = importlib.import_module(f"{PACKAGE}.api")
    client_api = api.HisenseApiClient.__new__(api.HisenseApiClient)

    async def _api_request(*args, **kwargs):
        try:
            raise aiohttp.ClientResponseError(
                request_info(URL_WITH_TOKEN), (), status=503, message=TOKEN
            )
        except aiohttp.ClientError as err:
            raise api.HisenseApiError(f"HTTP request failed: {err}")

    client_api._api_request = _api_request
    module, client = make_client(SimpleNamespace(), client_api)
    result = await getattr(client, step)("synthetic-phone")
    assert result in (False, None)
    assert_clean(caplog)
    assert errors(caplog)[0].endswith(
        ": type=HisenseApiError cause=ClientResponseError status=503"
    )


@pytest.mark.parametrize("step", ["_register_phone_code", "_get_notification_info"])
async def test_server_body_echo_through_real_api_request(caplog, step):
    """A server echoing the token back must not reach the WebSocket's log."""
    api = importlib.import_module(f"{PACKAGE}.api")

    class Response:
        status, headers = 200, {}

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def text(self):
            return f"not json {TOKEN}"

        def raise_for_status(self):
            pass

    oauth = SimpleNamespace(
        async_ensure_token_valid=AsyncMock(),
        async_get_access_token=AsyncMock(return_value=TOKEN),
    )
    client_api = api.HisenseApiClient.__new__(api.HisenseApiClient)
    client_api.hass = SimpleNamespace(config=SimpleNamespace(time_zone="UTC"))
    client_api.oauth_session = oauth
    client_api.session = SimpleNamespace(request=lambda *a, **k: Response())
    client_api._source_id = "synthetic"
    module, client = make_client(SimpleNamespace(), client_api)
    await getattr(client, step)("synthetic-phone")
    # api.py has its own log lines (not changed); only the WebSocket's here
    assert_clean(caplog, logger=LOGGER)
