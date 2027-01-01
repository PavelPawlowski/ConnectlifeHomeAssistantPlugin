"""OAuth2 implementation for Hisense AC Plugin."""
from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, cast

import aiohttp
from multidict import CIMultiDict, CIMultiDictProxy
from yarl import URL
from homeassistant import exceptions as ha_exceptions
from homeassistant.config_entries import SIGNAL_CONFIG_ENTRY_CHANGED, ConfigEntry
from homeassistant.core import HassJob, HomeAssistant, callback
from homeassistant.helpers.dispatcher import async_dispatcher_connect
from homeassistant.helpers import config_entry_oauth2_flow
from homeassistant.const import CONF_CLIENT_ID, CONF_CLIENT_SECRET

from .const import DOMAIN, OAUTH2_AUTHORIZE, OAUTH2_TOKEN, CLIENT_ID, CLIENT_SECRET

_LOGGER = logging.getLogger(__name__)

OAUTH2_CALLBACK_URL = "http://homeassistant.local:8123/auth/external/callback"

def _connection_error() -> Exception:
    """Return a recoverable "no usable token" error without any details."""
    # Older Home Assistant releases have no OAuth2 token exceptions
    error = getattr(ha_exceptions, "OAuth2TokenRequestConnectionError", None)
    return error(domain=DOMAIN) if error else aiohttp.ClientConnectionError()


def _sanitized_error(err: Exception, is_login: bool) -> Exception:
    """Copy a token request error, keeping only its category and HTTP status.

    Home Assistant logs the text of these exceptions, which can contain the
    server's reason phrase, URL and other response data.
    """
    if isinstance(err, aiohttp.ClientResponseError):
        url = URL("")
        extra = {"domain": DOMAIN} if hasattr(err, "domain") else {}
        return type(err)(
            request_info=aiohttp.RequestInfo(
                url, "POST", CIMultiDictProxy(CIMultiDict()), url
            ),
            history=(),
            status=err.status,
            message="OAuth token request failed",
            **extra,
        )
    # ValueError means the response body could not be decoded
    if isinstance(err, (aiohttp.ClientError, ValueError)):
        return _connection_error()
    if isinstance(err, TimeoutError):
        # A refresh is retried later; the login flow handles its own timeout
        return TimeoutError() if is_login else _connection_error()
    return RuntimeError("OAuth token request failed")


def _is_positive_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and 0 < value < 1e15
    )


# The config entry's data["token"] is the only authoritative copy of the token.
# Every refresh goes through async_refresh_entry_token().
_TOKEN_LOCKS = f"{DOMAIN}.token_locks"


def _token_lock(hass: HomeAssistant, entry_id: str) -> asyncio.Lock:
    """Return the entry's refresh lock; it outlives unload and reload."""
    locks = hass.data.get(_TOKEN_LOCKS)
    if locks is None:
        locks = hass.data[_TOKEN_LOCKS] = {}

        async def _drain() -> None:
            for lock in list(locks.values()):
                async with lock:
                    pass

        # HA does not wait for already running tasks when it stops
        if hasattr(hass, "async_add_shutdown_job"):
            hass.async_add_shutdown_job(HassJob(_drain))
    return locks.setdefault(entry_id, asyncio.Lock())


# Seconds before expiry: at runtime, and at setup (Home Assistant's own margin)
_RUNTIME_MARGIN = 300
SETUP_MARGIN = config_entry_oauth2_flow.CLOCK_OUT_OF_SYNC_MAX_SEC


def _is_expired(token: dict[str, Any], margin: float) -> bool:
    expires_at = token.get("expires_at")
    return not _is_positive_number(expires_at) or time.time() >= expires_at - margin


def _credentials(token: dict[str, Any]) -> tuple[Any, Any]:
    return token.get("access_token"), token.get("refresh_token")


def _entry_token(entry: ConfigEntry) -> dict[str, Any]:
    return dict(entry.data.get("token") or {})


def _require_entry(hass: HomeAssistant, entry: ConfigEntry) -> None:
    if hass.config_entries.async_get_entry(entry.entry_id) is not entry:
        raise ha_exceptions.HomeAssistantError("Config entry was removed")


def _replacement_token(entry: ConfigEntry) -> dict[str, Any]:
    """Return credentials stored during a refresh, if they can be used now."""
    current = _entry_token(entry)
    _LOGGER.warning("Discarding token result: credentials changed during refresh")
    access_token = current.get("access_token")
    if (
        not isinstance(access_token, str)
        or not access_token
        or _is_expired(current, SETUP_MARGIN)
    ):
        # Recoverable: a later call refreshes what is stored then
        _LOGGER.warning("Stored replacement token is not usable")
        raise _connection_error()
    return current


async def _async_refresh_locked(
    hass: HomeAssistant,
    entry: ConfigEntry,
    implementation: HisenseOAuth2Implementation,
    force: bool,
    margin: float,
) -> dict[str, Any]:
    async with _token_lock(hass, entry.entry_id):
        _require_entry(hass, entry)
        used = _entry_token(entry)
        if not used:
            _LOGGER.error("No token available")
            raise ValueError("No token available")
        # Another caller may have refreshed while this one waited
        if not force and not _is_expired(used, margin):
            return used

        # Compare on every update, not just at the end: credentials that changed
        # and changed back (ABA) are still newer than this request
        replaced = False

        @callback
        def _watch(_change: Any, changed: ConfigEntry) -> None:
            nonlocal replaced
            if changed is entry and _credentials(_entry_token(entry)) != _credentials(
                used
            ):
                replaced = True

        unsubscribe = async_dispatcher_connect(
            hass, SIGNAL_CONFIG_ENTRY_CHANGED, _watch
        )
        try:
            response = await implementation.async_refresh_token(used)
        except Exception:
            # A failure of replaced credentials says nothing about the new ones
            if not replaced:
                raise
        finally:
            unsubscribe()

        _require_entry(hass, entry)
        if replaced:
            return _replacement_token(entry)
        current = _entry_token(entry)

        token = {**current, **response}
        stored = True
        try:
            # HA saves the entry later and only logs storage write errors
            hass.config_entries.async_update_entry(
                entry, data={**entry.data, "token": dict(token)}
            )
        except Exception as err:
            _LOGGER.error(
                "Failed to store refreshed token: type=%s", type(err).__name__
            )
            stored = False
        if not stored:
            raise ha_exceptions.HomeAssistantError(
                "Could not store the refreshed token"
            )
        return token


async def async_refresh_entry_token(
    hass: HomeAssistant,
    entry: ConfigEntry,
    implementation: HisenseOAuth2Implementation,
    *,
    force: bool = False,
    margin: float = _RUNTIME_MARGIN,
) -> dict[str, Any]:
    """Refresh the entry's token if needed and return the stored token.

    The server may rotate the refresh token as soon as it gets the request, so
    cancelling the caller must not cancel the request or the storing of it.
    """
    task = hass.async_create_task(
        _async_refresh_locked(hass, entry, implementation, force, margin)
    )
    # Mark the exception as retrieved in case the caller was cancelled
    task.add_done_callback(lambda done: done.cancelled() or done.exception())
    return await asyncio.shield(task)


class OAuth2Session:
    """OAuth2 session of one loaded config entry; it caches no token."""

    def __init__(
        self,
        hass: HomeAssistant,
        oauth2_implementation: HisenseOAuth2Implementation,
        config_entry: ConfigEntry,
    ) -> None:
        """Initialize OAuth2 session."""
        self.hass = hass
        self.oauth2_implementation = oauth2_implementation
        self.config_entry = config_entry
        self._closed = False
        self.session = aiohttp.ClientSession()

    @property
    def token(self) -> dict[str, Any]:
        """Return a copy of the stored token; nothing once closed."""
        return {} if self._closed else _entry_token(self.config_entry)

    async def async_ensure_token_valid(self, margin: float = _RUNTIME_MARGIN) -> None:
        """Ensure that the token is valid."""
        # A closed session (entry unloaded) never starts a refresh
        if self._closed:
            return
        token = self.token
        if token and not _is_expired(token, margin):
            return
        await async_refresh_entry_token(
            self.hass,
            self.config_entry,
            self.oauth2_implementation,
            margin=margin,
        )

    async def async_get_access_token(self) -> str:
        """Get the access token."""
        await self.async_ensure_token_valid()
        # Checked after the await: the entry may have been unloaded meanwhile
        if self._closed:
            raise ha_exceptions.HomeAssistantError("OAuth session is closed")
        return self.token["access_token"]

    async def close(self) -> None:
        """Close the session."""
        self._closed = True
        await self.session.close()


class HisenseOAuth2Implementation(config_entry_oauth2_flow.LocalOAuth2Implementation):
    """Hisense OAuth2 implementation."""

    def __init__(
        self,
        hass: HomeAssistant,
    ) -> None:
        """Initialize Hisense OAuth2 implementation."""
        super().__init__(
            hass=hass,
            domain=DOMAIN,
            client_id=CLIENT_ID,
            client_secret=CLIENT_SECRET,
            authorize_url=OAUTH2_AUTHORIZE,
            token_url=OAUTH2_TOKEN,
        )

    @property
    def redirect_uri(self) -> str:
        """Return the redirect uri."""
        return OAUTH2_CALLBACK_URL

    @property
    def name(self) -> str:
        """Name of the implementation."""
        return "Hisense AC"

    async def _token_request(self, data: dict) -> dict:
        """Make a token request."""
        _LOGGER.debug("Making token request")

        data["redirect_uri"] = self.redirect_uri
        is_login = data.get("grant_type") == "authorization_code"
        failure = None
        try:
            response = await super()._token_request(data)
        except Exception as err:
            # Type and HTTP status only: messages and URLs may carry secrets
            status = getattr(err, "status", None)
            _LOGGER.warning(
                "Token request failed: type=%s status=%s",
                type(err).__name__,
                status if isinstance(status, int) else None,
            )
            failure = _sanitized_error(err, is_login)
        if failure:
            # Raised outside the handler so the original is not chained
            raise failure

        # Validate before any caller can store the response
        if not isinstance(response, dict):
            _LOGGER.warning("Token response is not a JSON object")
            raise _connection_error()

        if "expires_at" not in response and _is_positive_number(
            response.get("expires_in")
        ):
            response["expires_at"] = time.time() + response["expires_in"]

        access_token = response.get("access_token")
        has_access_token = isinstance(access_token, str) and bool(access_token)
        expires_at = response.get("expires_at")
        has_expiry = _is_positive_number(expires_at) and expires_at > time.time()
        if is_login:
            # Home Assistant requires expires_in and logs the response without it
            has_expiry = has_expiry and _is_positive_number(response.get("expires_in"))
        refresh_token = response.get("refresh_token")
        has_valid_refresh = refresh_token is None or isinstance(refresh_token, str)

        if not (has_access_token and has_expiry and has_valid_refresh):
            _LOGGER.warning(
                "Incomplete token response: has_access_token=%s has_expiry=%s "
                "has_valid_refresh_token=%s",
                has_access_token,
                has_expiry,
                has_valid_refresh,
            )
            raise _connection_error()

        return response

    async def async_refresh_token(self, token: dict) -> dict:
        """Refresh tokens."""
        _LOGGER.debug("Refreshing token...")
        
        refresh_token = token.get("refresh_token")
        if not refresh_token:
            raise ValueError("No refresh token available")

        new_token = await self._token_request(
            {
                "grant_type": "refresh_token",
                "client_id": self.client_id,
                "client_secret": self.client_secret,
                "refresh_token": refresh_token,
            }
        )

        # A response without a rotated refresh token keeps the current one
        if not new_token.get("refresh_token"):
            new_token["refresh_token"] = refresh_token

        _LOGGER.debug("Token refreshed successfully")
        return new_token

    async def async_generate_authorize_url(self, flow_id: str) -> str:
        """Generate authorization url."""
        url = await super().async_generate_authorize_url(flow_id)
        return url

    async def async_resolve_external_data(self, external_data: Any) -> dict:
        """Resolve the authorization code to tokens."""
        _LOGGER.debug("Resolving external data")
        return await super().async_resolve_external_data(external_data)
