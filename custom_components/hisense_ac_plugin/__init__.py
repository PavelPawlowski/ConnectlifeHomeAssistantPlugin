"""The Hisense AC Plugin integration."""
from __future__ import annotations

import logging
from typing import Any

import voluptuous as vol

from homeassistant.config_entries import ConfigEntry
from homeassistant.const import Platform
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import ConfigEntryNotReady
from homeassistant.helpers import config_entry_oauth2_flow, config_validation as cv
from homeassistant.helpers.typing import ConfigType
from homeassistant.helpers.aiohttp_client import async_get_clientsession

from .api import HisenseApiClient
from .const import DOMAIN, OAUTH2_AUTHORIZE, OAUTH2_TOKEN, CLIENT_ID, CLIENT_SECRET
from .oauth2 import SETUP_MARGIN, HisenseOAuth2Implementation, OAuth2Session
from .coordinator import HisenseACPluginDataUpdateCoordinator
from .config_flow import OAuth2FlowHandler

_LOGGER = logging.getLogger(__name__)

# This integration can only be configured via config entry
CONFIG_SCHEMA = cv.config_entry_only_config_schema(DOMAIN)

PLATFORMS: list[Platform] = [Platform.CLIMATE, Platform.SWITCH, Platform.WATER_HEATER, Platform.NUMBER, Platform.SENSOR, Platform.HUMIDIFIER]

async def async_setup(hass: HomeAssistant, config: ConfigType) -> bool:
    """Set up the Hisense AC Plugin component."""
    _LOGGER.debug("Setting up Hisense AC Plugin")

    hass.data.setdefault(DOMAIN, {})

    implementation = HisenseOAuth2Implementation(
        hass,
    )
    
    OAuth2FlowHandler.async_register_implementation(
        hass,
        implementation,
    )
    
    return True

async def _async_cleanup(coordinator: HisenseACPluginDataUpdateCoordinator) -> None:
    """Stop the WebSocket and close the session."""
    try:
        await coordinator.async_unload()
    except Exception as err:
        _LOGGER.warning("Coordinator cleanup failed: type=%s", type(err).__name__)
    finally:
        await coordinator.api_client.oauth_session.close()

async def async_setup_entry(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    """Set up Hisense AC Plugin from a config entry."""
    _LOGGER.debug("Setting up config entry: %s", entry.title)

    implementation = await config_entry_oauth2_flow.async_get_config_entry_implementation(
        hass, entry
    )
    
    oauth_session = OAuth2Session(
        hass=hass,
        oauth2_implementation=implementation,
        config_entry=entry,
    )
    # Refresh before anything else, so token errors reach Home Assistant
    try:
        await oauth_session.async_ensure_token_valid(SETUP_MARGIN)
    except BaseException:
        await oauth_session.close()
        raise

    # Create API client
    api_client = HisenseApiClient(hass, oauth_session)

    # Create update coordinator
    coordinator = HisenseACPluginDataUpdateCoordinator(hass, api_client, entry)
    
    # Initialize coordinator and get initial device list
    if not await coordinator.async_setup():
        _LOGGER.error("Failed to setup coordinator")
        # The WebSocket may already be running
        await _async_cleanup(coordinator)
        if coordinator.setup_should_retry:
            # Home Assistant retries with its own backoff
            raise ConfigEntryNotReady("Temporary error during device setup")
        return False

    # Store coordinator in hass.data
    hass.data[DOMAIN][entry.entry_id] = coordinator

    await hass.config_entries.async_forward_entry_setups(entry, PLATFORMS)

    return True

async def async_unload_entry(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    """Unload a config entry."""
    if unload_ok := await hass.config_entries.async_unload_platforms(entry, PLATFORMS):
        coordinator = hass.data[DOMAIN][entry.entry_id]
        await _async_cleanup(coordinator)
        hass.data[DOMAIN].pop(entry.entry_id)

    return unload_ok