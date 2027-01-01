"""The config entry is the only token authority, across overlap and lifecycle.

Real HA Core (setup, unload, reload, removal, stop, Store), synthetic HTTP held
behind explicit barriers. Offline, synthetic tokens only.
"""
import asyncio
import copy
import inspect
import logging
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from aiohttp import ClientResponseError

from homeassistant.config_entries import ConfigEntryState
from homeassistant.helpers import oauth2

from test_options_flow import DOMAIN, _submit, no_network  # noqa: F401
from test_token_persistence import (  # noqa: F401
    add,
    config_dir,
    flush,
    response,
    running,
    session_of,
    storage,
    stored_token,
)


@pytest.fixture(autouse=True)
def no_token_in_logs(caplog):
    """Every logger and level, except Core's OAuth helper (unsafe at DEBUG)."""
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
            if r.name != "homeassistant.helpers.oauth2"
            and any(m in text(r) for m in ("-access-", "-refresh-"))
        }
    )
    assert not leaks, f"token logged at {leaks}"


@asynccontextmanager
async def held(*replies):
    """Token endpoint that holds every request until `gate` is set."""
    http = SimpleNamespace(posted=[], started=asyncio.Event(), gate=asyncio.Event())
    queue = list(replies)

    async def post(url, *, data, **kwargs):
        http.posted.append(data["refresh_token"])
        reply = queue.pop(0)
        http.started.set()
        await http.gate.wait()
        if isinstance(reply, BaseException):
            raise reply
        status, body = reply if isinstance(reply, tuple) else (200, reply)
        request_info = SimpleNamespace(real_url="x", method="POST")

        class Response:
            def __init__(self):
                self.status = status
                self.request_info, self.history, self.headers = request_info, (), None

            async def text(self):
                return "{}"

            async def json(self):
                return copy.deepcopy(body)

            def raise_for_status(self):
                if status >= 400:
                    raise ClientResponseError(request_info, (), status=status)

        return Response()

    with patch.object(
        oauth2, "async_get_clientsession", lambda hass: SimpleNamespace(post=post)
    ):
        try:
            yield http
        finally:
            http.gate.set()


async def settle():
    for _ in range(20):
        await asyncio.sleep(0.005)


ROTATED = response(1, refresh_token="a-refresh-1")


def replacement(**extra):
    return {
        "access_token": "n-access-0",
        "refresh_token": "n-refresh-0",
        "expires_at": 4_000_000_000,
        **extra,
    }


def set_token(hass, entry, token):
    hass.config_entries.async_update_entry(entry, data={**entry.data, "token": token})


def expire(hass, entry):
    set_token(hass, entry, {**entry.data["token"], "expires_at": 1})


def assert_consistent(hass, entry, refresh):
    assert entry.data["token"]["refresh_token"] == refresh
    assert session_of(hass, entry).token == entry.data["token"]


@pytest.mark.parametrize("reply", [ROTATED, (400, {}), (503, {})],
                         ids=["stale_success", "stale_400", "stale_503"])
@pytest.mark.parametrize("path", ["runtime", "options", "setup"])
async def test_replaced_credentials_win(config_dir, path, reply):
    async with running(config_dir) as hass:
        entry = await add(hass)
        if path == "setup":
            expire(hass, entry)
        async with held(reply) as http:
            if path == "runtime":
                call = session_of(hass, entry).async_get_access_token()
            elif path == "options":
                call = _submit(hass, entry, {"refresh_token": True})
            else:
                call = hass.config_entries.async_reload(entry.entry_id)
            task = asyncio.create_task(call)
            await http.started.wait()
            set_token(hass, entry, replacement())
            http.gate.set()
            result = await task
        if path == "runtime":
            assert result == "n-access-0"
        if path == "setup":
            assert entry.state is ConfigEntryState.LOADED
        assert entry.data["token"] == replacement()
        assert_consistent(hass, entry, "n-refresh-0")
    assert stored_token(config_dir, entry.entry_id) == replacement()


def second_session(hass, entry):
    first = session_of(hass, entry)
    kwargs = {
        "hass": hass,
        "oauth2_implementation": first.oauth2_implementation,
        "config_entry": entry,
    }
    if "token" in inspect.signature(type(first)).parameters:
        kwargs["token"] = dict(entry.data["token"])
    return type(first)(**kwargs)


async def test_two_sessions_post_once(config_dir):
    async with running(config_dir) as hass:
        entry = await add(hass)
        other = second_session(hass, entry)
        async with held(ROTATED, response(2)) as http:
            calls = [
                asyncio.create_task(s.async_get_access_token())
                for s in (session_of(hass, entry), other)
            ]
            await http.started.wait()
            await settle()
            http.gate.set()
            assert await asyncio.gather(*calls) == ["a-access-1"] * 2
        assert http.posted == ["a-refresh-0"]
        assert other.token == entry.data["token"]
        assert_consistent(hass, entry, "a-refresh-1")
        await other.close()


@pytest.mark.parametrize("path", ["runtime", "options", "setup"])
async def test_update_failure_leaves_no_divergence(config_dir, path):
    async with running(config_dir) as hass:
        entry = await add(hass)
        if path == "setup":
            expire(hass, entry)
            await flush(hass)
        before = copy.deepcopy(dict(entry.data))
        disk = storage(config_dir)
        session = session_of(hass, entry)
        async with held(ROTATED, ROTATED) as http:
            http.gate.set()
            with patch.object(
                hass.config_entries,
                "async_update_entry",
                side_effect=RuntimeError("synthetic update failure"),
            ):
                if path == "runtime":
                    with pytest.raises(Exception):
                        await session.async_get_access_token()
                    assert session.token == entry.data["token"]
                elif path == "options":
                    result = await _submit(hass, entry, {"refresh_token": True})
                    assert result["errors"] == {"base": "token_refresh_failed"}
                    assert session.token == entry.data["token"]
                else:
                    await hass.config_entries.async_reload(entry.entry_id)
                    assert entry.state is not ConfigEntryState.LOADED
        assert dict(entry.data) == before
    assert storage(config_dir) == disk


async def test_unload_and_new_setup_while_in_flight(config_dir):
    async with running(config_dir) as hass:
        entry = await add(hass)
        old = session_of(hass, entry)
        async with held(ROTATED, response(2)) as http:
            task = asyncio.create_task(old.async_get_access_token())
            await http.started.wait()
            assert await hass.config_entries.async_unload(entry.entry_id)
            assert await hass.config_entries.async_setup(entry.entry_id)
            new = asyncio.create_task(
                session_of(hass, entry).async_get_access_token()
            )
            await settle()
            http.gate.set()
            # The unloaded session no longer hands out tokens
            with pytest.raises(Exception, match="closed"):
                await task
            assert await new == "a-access-1"
        assert http.posted == ["a-refresh-0"]
        assert_consistent(hass, entry, "a-refresh-1")
    assert stored_token(config_dir, entry.entry_id)["refresh_token"] == "a-refresh-1"


async def test_reload_with_expired_token_while_in_flight(config_dir):
    async with running(config_dir) as hass:
        entry = await add(hass)
        expire(hass, entry)
        old = second_session(hass, entry)
        async with held(ROTATED, response(2)) as http:
            task = asyncio.create_task(old.async_get_access_token())
            await http.started.wait()
            reload = asyncio.create_task(
                hass.config_entries.async_reload(entry.entry_id)
            )
            await settle()
            http.gate.set()
            await task
            assert await reload
        assert http.posted == ["a-refresh-0"]
        assert_consistent(hass, entry, "a-refresh-1")
        await old.close()


async def test_closed_session_does_not_refresh(config_dir):
    async with running(config_dir) as hass:
        entry = await add(hass)
        session = session_of(hass, entry)
        assert await hass.config_entries.async_unload(entry.entry_id)
        async with held(ROTATED) as http:
            http.gate.set()
            await session.async_ensure_token_valid()
        assert http.posted == []
        assert entry.data["token"]["refresh_token"] == "a-refresh-0"


async def test_removal_while_in_flight(config_dir):
    async with running(config_dir) as hass:
        entry = await add(hass)
        async with held(ROTATED) as http:
            task = asyncio.create_task(
                session_of(hass, entry).async_get_access_token()
            )
            await http.started.wait()
            await hass.config_entries.async_remove(entry.entry_id)
            with patch.object(
                hass.config_entries,
                "async_update_entry",
                wraps=hass.config_entries.async_update_entry,
            ) as update:
                http.gate.set()
                with pytest.raises(Exception):
                    await task
            update.assert_not_called()
        assert hass.config_entries.async_get_entry(entry.entry_id) is None
        await flush(hass)
    assert entry.entry_id.encode() not in storage(config_dir)


@pytest.mark.parametrize("path", ["runtime", "options"])
async def test_cancelled_caller_does_not_lose_rotation(config_dir, path):
    async with running(config_dir) as hass:
        entry = await add(hass)
        async with held(ROTATED) as http:
            task = asyncio.create_task(
                session_of(hass, entry).async_get_access_token()
                if path == "runtime"
                else _submit(hass, entry, {"refresh_token": True})
            )
            await http.started.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            http.gate.set()
            await settle()
        assert_consistent(hass, entry, "a-refresh-1")
    assert stored_token(config_dir, entry.entry_id)["refresh_token"] == "a-refresh-1"


async def test_cancelled_request_changes_nothing_and_releases(config_dir):
    async with running(config_dir) as hass:
        entry = await add(hass)
        before = copy.deepcopy(dict(entry.data))
        session = session_of(hass, entry)
        async with held(asyncio.CancelledError(), ROTATED) as http:
            http.gate.set()
            with pytest.raises(asyncio.CancelledError):
                await session.async_get_access_token()
            assert dict(entry.data) == before
            assert await session.async_get_access_token() == "a-access-1"


@pytest.mark.parametrize("caller", ["plain", "ha_background_task"])
async def test_stop_while_in_flight_stores_rotation(config_dir, caller):
    async with held(ROTATED) as http:
        async with running(config_dir) as hass:
            entry = await add(hass)
            call = session_of(hass, entry).async_get_access_token()
            if caller == "plain":
                task = asyncio.create_task(call)
            else:
                # Like the WebSocket loop: HA cancels it when stopping
                task = hass.async_create_background_task(call, "caller")
            await http.started.wait()
            asyncio.get_running_loop().call_later(0.3, http.gate.set)
            # Leaving the context unloads the entry and stops HA
        await asyncio.gather(task, return_exceptions=True)
    assert stored_token(config_dir, entry.entry_id)["refresh_token"] == "a-refresh-1"


async def test_entries_do_not_block_each_other(config_dir):
    async with running(config_dir) as hass:
        first = await add(hass, "a")
        second = await add(hass, "b")
        async with held(ROTATED, response(2, refresh_token="b-refresh-1")) as http:
            one = asyncio.create_task(
                session_of(hass, first).async_get_access_token()
            )
            await http.started.wait()
            two = asyncio.create_task(
                session_of(hass, second).async_get_access_token()
            )
            await settle()
            assert http.posted == ["a-refresh-0", "b-refresh-0"]
            http.gate.set()
            await asyncio.gather(one, two)
        assert first.data["token"]["refresh_token"] == "a-refresh-1"
        assert second.data["token"]["refresh_token"] == "b-refresh-1"
