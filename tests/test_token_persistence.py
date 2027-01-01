"""Runtime token rotation must reach HA storage and survive a restart.

Real HA Core setup, config entries and Store; only the token HTTP session and the
coordinator's device setup are faked. Synthetic tokens only, offline.
"""
import asyncio
import copy
import json
import logging
import sys
import time
from contextlib import asynccontextmanager
from types import MappingProxyType, SimpleNamespace
from unittest.mock import patch

import pytest
from aiohttp import ClientConnectionError, ClientResponseError

from homeassistant import bootstrap, loader
from homeassistant.config_entries import ConfigEntries, ConfigEntry, ConfigEntryState
from homeassistant.core import HomeAssistant
from homeassistant.helpers import oauth2
from homeassistant.helpers.storage import Store
from homeassistant.util.file import WriteError

from test_options_flow import COMPONENTS, DOMAIN, _submit, no_network  # noqa: F401

PACKAGE = f"custom_components.{DOMAIN}"


@pytest.fixture
def config_dir(tmp_path):
    (tmp_path / "custom_components").symlink_to(COMPONENTS)
    sys.path.insert(0, str(tmp_path))
    for name in [m for m in sys.modules if m.split(".")[0] == "custom_components"]:
        del sys.modules[name]
    yield tmp_path
    sys.path.remove(str(tmp_path))


@asynccontextmanager
async def running(config_dir):
    """One Home Assistant "process"; leaving it stops HA and writes storage."""
    hass = HomeAssistant(str(config_dir))
    loader.async_setup(hass)
    hass.config_entries = ConfigEntries(hass, {})
    await bootstrap.async_load_base_functionality(hass)
    with patch(
        f"{PACKAGE}.coordinator.HisenseACPluginDataUpdateCoordinator.async_setup",
        return_value=True,
    ), patch(f"{PACKAGE}.PLATFORMS", []):
        try:
            yield hass
        finally:
            for entry in hass.config_entries.async_entries(DOMAIN):
                if entry.state is ConfigEntryState.LOADED:
                    await hass.config_entries.async_unload(entry.entry_id)
            await hass.async_stop(force=True)


def new_entry(name):
    return ConfigEntry(
        data={
            "auth_implementation": DOMAIN,
            "implementation": DOMAIN,
            "token": {
                "access_token": f"{name}-access-0",
                "refresh_token": f"{name}-refresh-0",
                # Valid for Core (20 s margin), due for the wrapper (300 s margin)
                "expires_at": time.time() + 100,
                "extra": "kept",
            },
        },
        discovery_keys=MappingProxyType({}), domain=DOMAIN, minor_version=1,
        options={}, source="user", subentries_data=(), title=name,
        unique_id=name, version=1,
    )


async def flush(hass):
    await hass.config_entries._store.async_save(hass.config_entries._data_to_save())


async def add(hass, name="a"):
    entry = new_entry(name)
    await hass.config_entries.async_add(entry)
    await hass.async_block_till_done()
    assert entry.state is ConfigEntryState.LOADED
    await flush(hass)  # no pending save may hide a missing one
    return entry


def session_of(hass, entry):
    return hass.data[DOMAIN][entry.entry_id].api_client.oauth_session


def storage(config_dir):
    return (config_dir / ".storage" / "core.config_entries").read_bytes()


def stored_token(config_dir, entry_id):
    entries = json.loads(storage(config_dir))["data"]["entries"]
    return next(e for e in entries if e["entry_id"] == entry_id)["data"]["token"]


@asynccontextmanager
async def endpoint(*responses, gate=None):
    """Fake token endpoint; yields the refresh tokens that were posted."""
    posted, queue = [], list(responses)

    async def post(url, *, data, **kwargs):
        posted.append(data["refresh_token"])
        if gate:
            await gate.wait()
        response = queue.pop(0)
        if isinstance(response, Exception):
            raise response
        status, body = response if isinstance(response, tuple) else (200, response)

        class Response:
            def __init__(self):
                self.status = status
                self.request_info = SimpleNamespace(real_url="x", method="POST")
                self.history, self.headers = (), None

            async def text(self):
                return "{}"

            async def json(self):
                return copy.deepcopy(body)

            def raise_for_status(self):
                if status >= 400:
                    raise ClientResponseError(self.request_info, (), status=status)

        return Response()

    with patch.object(
        oauth2, "async_get_clientsession", lambda hass: SimpleNamespace(post=post)
    ):
        yield posted


def response(n, **extra):
    return {"access_token": f"a-access-{n}", "expires_in": 3600, **extra}


ROTATION = {
    "rotated": ({"refresh_token": "a-refresh-1"}, "a-refresh-1"),
    "omitted": ({}, "a-refresh-0"),
    "null": ({"refresh_token": None}, "a-refresh-0"),
    "empty": ({"refresh_token": ""}, "a-refresh-0"),
}


@pytest.mark.parametrize(("extra", "expected"), ROTATION.values(), ids=ROTATION)
async def test_runtime_refresh_survives_restart(config_dir, extra, expected):
    async with running(config_dir) as hass:
        entry = await add(hass)
        old_data = entry.data
        snapshot = copy.deepcopy(dict(old_data))
        async with endpoint(response(1, **extra)) as posted:
            assert await session_of(hass, entry).async_get_access_token() == (
                "a-access-1"
            )
        assert posted == ["a-refresh-0"]
        assert entry.data["token"]["refresh_token"] == expected
        assert entry.data["token"]["extra"] == "kept"
        assert dict(old_data) == snapshot  # replaced, never edited in place
        assert session_of(hass, entry).token is not entry.data["token"]

    token = stored_token(config_dir, entry.entry_id)
    assert (token["access_token"], token["refresh_token"]) == ("a-access-1", expected)

    async with running(config_dir) as hass:
        loaded = hass.config_entries.async_get_entry(entry.entry_id)
        assert await hass.config_entries.async_setup(loaded.entry_id)
        session = session_of(hass, loaded)
        assert session.token["access_token"] == "a-access-1"
        hass.config_entries.async_update_entry(
            loaded,
            data={**loaded.data, "token": {**loaded.data["token"], "expires_at": 1}},
        )
        async with endpoint(response(2, refresh_token="a-refresh-2")) as posted:
            await session.async_get_access_token()
        assert posted == [expected]
    assert stored_token(config_dir, entry.entry_id)["refresh_token"] == "a-refresh-2"


REJECTED = {
    "no_access": {"expires_in": 3600, "refresh_token": "bad"},
    "bad_expiry": {"access_token": "bad", "expires_in": "bad"},
    "bad_refresh": {"access_token": "bad", "expires_in": 60, "refresh_token": 7},
    "400": (400, {}),
    "503": (503, {}),
    "connection": ClientConnectionError(),
}


@pytest.mark.parametrize("reply", REJECTED.values(), ids=REJECTED)
async def test_rejected_refresh_changes_nothing(config_dir, reply):
    async with running(config_dir) as hass:
        entry = await add(hass)
        data = copy.deepcopy(dict(entry.data))
        disk = storage(config_dir)
        session = session_of(hass, entry)
        token = dict(session.token)
        with patch.object(
            hass.config_entries,
            "async_update_entry",
            wraps=hass.config_entries.async_update_entry,
        ) as update:
            async with endpoint(reply):
                with pytest.raises(Exception):
                    await session.async_get_access_token()
        update.assert_not_called()
        assert dict(entry.data) == data
        assert session.token == token
    assert storage(config_dir) == disk


async def test_other_entry_is_untouched(config_dir):
    async with running(config_dir) as hass:
        first = await add(hass, "a")
        second = await add(hass, "b")
        other = copy.deepcopy(dict(second.data))
        async with endpoint(response(1, refresh_token="a-refresh-1")) as posted:
            await session_of(hass, first).async_get_access_token()
        assert posted == ["a-refresh-0"]
        assert dict(second.data) == other
        assert session_of(hass, second).token == other["token"]
    assert stored_token(config_dir, first.entry_id)["refresh_token"] == "a-refresh-1"
    assert stored_token(config_dir, second.entry_id) == other["token"]


async def test_concurrent_callers_refresh_once(config_dir):
    async with running(config_dir) as hass:
        entry = await add(hass)
        session = session_of(hass, entry)
        gate = asyncio.Event()
        async with endpoint(
            response(1, refresh_token="a-refresh-1"), response(2), gate=gate
        ) as posted:
            calls = [
                asyncio.create_task(session.async_get_access_token()) for _ in range(3)
            ]
            await asyncio.sleep(0.05)
            gate.set()
            assert await asyncio.gather(*calls) == ["a-access-1"] * 3
        assert posted == ["a-refresh-0"]


async def test_options_refresh_waits_for_runtime_refresh(config_dir):
    async with running(config_dir) as hass:
        entry = await add(hass)
        gate = asyncio.Event()
        async with endpoint(
            response(1, refresh_token="a-refresh-1"),
            response(2, refresh_token="a-refresh-2"),
            gate=gate,
        ) as posted:
            runtime = asyncio.create_task(
                session_of(hass, entry).async_get_access_token()
            )
            await asyncio.sleep(0.05)
            options = asyncio.create_task(
                _submit(hass, entry, {"refresh_token": True})
            )
            await asyncio.sleep(0.05)
            gate.set()
            await asyncio.gather(runtime, options)
        # The second request must use the token rotated by the first
        assert posted == ["a-refresh-0", "a-refresh-1"]
        assert session_of(hass, entry).token is not entry.data["token"]
    assert stored_token(config_dir, entry.entry_id)["refresh_token"] == "a-refresh-2"


async def test_storage_write_failure_is_not_reported_to_caller(config_dir, caplog):
    """Known limit: HA's Store logs write errors and does not raise them."""
    async with running(config_dir) as hass:
        entry = await add(hass)
        disk = storage(config_dir)
        with patch.object(
            Store, "_async_write_data", side_effect=WriteError("synthetic disk error")
        ):
            async with endpoint(response(1, refresh_token="a-refresh-1")):
                assert await session_of(hass, entry).async_get_access_token()
            await flush(hass)
        assert entry.data["token"]["refresh_token"] == "a-refresh-1"
        assert storage(config_dir) == disk
        assert any(
            r.name == "homeassistant.helpers.storage" and r.levelno == logging.ERROR
            for r in caplog.records
        )
        assert "a-refresh" not in caplog.text
        assert "a-access" not in caplog.text
