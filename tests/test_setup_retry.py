"""Timeouts during the real initial device setup are retried by Home Assistant.

Real HA Core, coordinator, API client and OAuth code. Only the HTTP sessions are
faked (token endpoint, device API, WebSocket). Offline, synthetic tokens only.
"""
import asyncio
import importlib
import json
import logging
import time
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import patch

import aiohttp
import pytest

from homeassistant import bootstrap, loader
from homeassistant.config_entries import ConfigEntries, ConfigEntryState
from homeassistant.core import CoreState, HomeAssistant
from homeassistant.helpers import oauth2

from test_options_flow import DOMAIN, no_network  # noqa: F401
from test_token_persistence import config_dir, new_entry  # noqa: F401

PACKAGE = f"custom_components.{DOMAIN}"
TRANSIENT = "oauth2_helper_refresh_transient"
DEVICE = {
    "deviceId": "synthetic-device",
    "puid": "synthetic-puid",
    "deviceTypeCode": "009",
    "deviceFeatureCode": "100",
    "statusList": {},
}


@pytest.fixture(autouse=True)
def no_token_at_info_or_above(caplog):
    """api.py still logs tokens at DEBUG (known, unchanged), so INFO and up."""
    caplog.set_level(logging.DEBUG)
    yield
    formatter = logging.Formatter()

    def text(record):
        try:
            return formatter.format(record)
        except TypeError:  # api.py has a log call with a broken format string
            return f"{record.msg} {record.args} {record.exc_text}"

    leaks = sorted(
        {
            f"{r.name}:{r.lineno}"
            for when in ("setup", "call")
            for r in caplog.get_records(when)
            if r.levelno >= logging.INFO
            and any(m in text(r) for m in ("-access-", "-refresh-"))
        }
    )
    assert not leaks, f"token logged at {leaks}"


class Backend:
    """Scripted replies; a list is consumed in order, then the default applies."""

    def __init__(self):
        self.token_posts = 0
        self.calls = []
        self.script = {}

    def next(self, name, default):
        queue = self.script.get(name)
        reply = queue.pop(0) if queue else default
        if isinstance(reply, BaseException):
            raise reply
        return reply if isinstance(reply, tuple) else (200, reply)

    def response(self, status, body):
        info = SimpleNamespace(real_url="x", method="GET")

        class Response:
            def __init__(self):
                self.status, self.headers = status, {}
                self.request_info, self.history = info, ()

            async def text(self):
                return json.dumps(body)

            async def json(self):
                return dict(body)

            def raise_for_status(self):
                if status >= 400:
                    raise aiohttp.ClientResponseError(info, (), status=status)

        return Response()

    async def post_token(self, url, **kwargs):
        self.token_posts += 1
        return self.response(
            *self.next(
                "token",
                {
                    "access_token": f"s-access-{self.token_posts}",
                    "refresh_token": f"s-refresh-{self.token_posts}",
                    "expires_in": 3600,
                },
            )
        )

    @asynccontextmanager
    async def request(self, method, url, **kwargs):
        if "get_device_status_list" in url:
            name, default = "devices", {"resultCode": 0, "deviceList": [DEVICE]}
        elif "property" in url:
            name, default = "property", {"resultCode": 0, "properties": []}
        else:
            name, default = "other", {"resultCode": 1}
        self.calls.append(name)
        yield self.response(*self.next(name, default))


@asynccontextmanager
async def running(config_dir):
    backend = Backend()

    async def ws_connect(*args, **kwargs):
        await asyncio.Event().wait()

    hass = HomeAssistant(str(config_dir))
    loader.async_setup(hass)
    hass.config_entries = ConfigEntries(hass, {})
    await bootstrap.async_load_base_functionality(hass)
    hass.set_state(CoreState.running)  # HA only arms retry timers when running
    module = importlib.import_module(f"{PACKAGE}.oauth2")
    original = module.OAuth2Session.__init__
    backend.sessions = []

    def track(session, *args, **kwargs):
        original(session, *args, **kwargs)
        backend.sessions.append(session)

    with patch.object(
        oauth2,
        "async_get_clientsession",
        lambda hass: SimpleNamespace(post=backend.post_token),
    ), patch.object(
        aiohttp.ClientSession,
        "request",
        lambda session, method, url, **kw: backend.request(method, url, **kw),
    ), patch(
        f"{PACKAGE}.websocket.async_get_clientsession",
        lambda hass: SimpleNamespace(ws_connect=ws_connect),
    ), patch(f"{PACKAGE}.PLATFORMS", []), patch.object(
        module.OAuth2Session, "__init__", track
    ):
        try:
            yield hass, backend
        finally:
            for entry in hass.config_entries.async_entries(DOMAIN):
                if entry.state is ConfigEntryState.LOADED:
                    await hass.config_entries.async_unload(entry.entry_id)
            await hass.async_stop(force=True)


async def add(hass, lifetime):
    """Add an entry whose token expires in `lifetime` seconds.

    100 s passes the 20 s setup check and is refreshed by the first device call.
    """
    entry = new_entry("a")
    entry.data["token"]["expires_at"] = time.time() + lifetime
    await hass.config_entries.async_add(entry)
    return entry


def websocket_tasks(hass):
    return [
        t for t in hass._background_tasks
        if t.get_name() == f"{DOMAIN} websocket" and not t.done()
    ]


def assert_cleaned_up(hass, entry, backend):
    assert entry.entry_id not in hass.data[DOMAIN]
    assert websocket_tasks(hass) == []
    assert all(s.session.closed for s in backend.sessions)


async def wait_for_ha_retry(entry):
    async with asyncio.timeout(20):
        while entry.state is not ConfigEntryState.LOADED:
            await asyncio.sleep(0.2)


def assert_one_live_setup(hass, backend):
    assert len(websocket_tasks(hass)) == 1
    assert [s for s in backend.sessions if not s.session.closed] == [
        backend.sessions[-1]
    ]


# where the timeout happens -> (token lifetime, scripted replies)
TIMEOUTS = {
    "preflight_token": (-10, {"token": [TimeoutError()]}),
    "coordinator_token": (100, {"token": [TimeoutError()]}),
    "device_list": (3600, {"devices": [TimeoutError()]}),
    "device_list_after_websocket": (
        3600,
        {"devices": [{"resultCode": 0, "deviceList": [DEVICE]}, TimeoutError()]},
    ),
}


@pytest.mark.parametrize(("lifetime", "script"), TIMEOUTS.values(), ids=TIMEOUTS)
async def test_timeout_is_retried_by_ha(config_dir, caplog, lifetime, script):
    async with running(config_dir) as (hass, backend):
        backend.script = {k: list(v) for k, v in script.items()}
        entry = await add(hass, lifetime)
        assert entry.state is ConfigEntryState.SETUP_RETRY
        assert_cleaned_up(hass, entry, backend)
        posts = backend.token_posts
        assert posts == (1 if "token" in script else 0)
        await wait_for_ha_retry(entry)
        assert_one_live_setup(hass, backend)
        assert backend.token_posts == posts * 2


@pytest.mark.parametrize(
    "reply",
    [(429, {}), (503, {}), aiohttp.ClientConnectionError(), {"msg": "no token"}],
    ids=["429", "503", "connection", "incomplete"],
)
async def test_recoverable_token_error_in_coordinator_setup(config_dir, reply):
    async with running(config_dir) as (hass, backend):
        backend.script = {"token": [reply]}
        entry = await add(hass, 100)
        assert entry.state is ConfigEntryState.SETUP_RETRY
        assert backend.token_posts == 1
        assert_cleaned_up(hass, entry, backend)


async def test_repeated_timeouts_do_not_accumulate(config_dir):
    async with running(config_dir) as (hass, backend):
        backend.script = {"token": [TimeoutError() for _ in range(4)]}
        entry = await add(hass, 100)
        for attempt in range(2, 5):
            await hass.config_entries.async_reload(entry.entry_id)
            assert entry.state is ConfigEntryState.SETUP_RETRY
            assert backend.token_posts == attempt  # one request per attempt
            assert_cleaned_up(hass, entry, backend)
        await hass.config_entries.async_reload(entry.entry_id)
        assert entry.state is ConfigEntryState.LOADED
        assert_one_live_setup(hass, backend)


@pytest.mark.parametrize("status", [400, 401])
async def test_token_auth_failure_is_unchanged(config_dir, status):
    async with running(config_dir) as (hass, backend):
        backend.script = {"token": [(status, {})]}
        entry = await add(hass, 100)
        assert entry.state is ConfigEntryState.SETUP_ERROR
        assert backend.token_posts == 1
        assert_cleaned_up(hass, entry, backend)


@pytest.mark.parametrize(
    "reply",
    [
        (401, {}),
        (500, {}),
        {"resultCode": 7, "msg": "synthetic"},
        aiohttp.ClientConnectionError(),
        {"resultCode": 0, "deviceList": []},
    ],
    ids=["401", "500", "result_code", "connection", "no_devices"],
)
async def test_other_device_failures_are_unchanged(config_dir, reply):
    async with running(config_dir) as (hass, backend):
        backend.script = {"devices": [reply]}
        entry = await add(hass, 3600)
        assert entry.state is ConfigEntryState.SETUP_ERROR
        assert_cleaned_up(hass, entry, backend)


async def test_per_device_timeout_is_still_tolerated(config_dir):
    """Known limit: a per-device query failure never failed the setup."""
    async with running(config_dir) as (hass, backend):
        backend.script = {"property": [TimeoutError()]}
        entry = await add(hass, 3600)
        assert entry.state is ConfigEntryState.LOADED
        assert "property" in backend.calls
