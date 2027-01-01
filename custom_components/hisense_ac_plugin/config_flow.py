"""Config flow for Hisense AC Plugin integration."""
from __future__ import annotations

import logging
import time
from typing import Any

import voluptuous as vol

from homeassistant.helpers import config_entry_oauth2_flow
from homeassistant.core import HomeAssistant, callback
from homeassistant.data_entry_flow import FlowResult
from homeassistant.const import CONF_NAME
from homeassistant.config_entries import ConfigEntry, OptionsFlow

from .const import DOMAIN, OAUTH2_AUTHORIZE, OAUTH2_TOKEN, CLIENT_ID, CLIENT_SECRET
from .oauth2 import (
    OAUTH2_CALLBACK_URL,
    HisenseOAuth2Implementation,
    async_refresh_entry_token,
)

_LOGGER = logging.getLogger(__name__)

class HisenseOptionsFlowHandler(OptionsFlow):
    """Handle Hisense AC options."""

    def __init__(self, config_entry: ConfigEntry) -> None:
        """Initialize options flow."""
        self._entry = config_entry

    async def async_step_init(self, user_input: dict[str, Any] | None = None) -> FlowResult:
        """Manage options."""
        errors = {}
        description_placeholders = {"message": ""}  # Initialize with empty message

        if user_input is not None:
            # No coordinator exists unless setup succeeded (e.g. in setup_retry)
            coordinator = self.hass.data.get(DOMAIN, {}).get(self._entry.entry_id)
            if coordinator is None and (
                user_input.get("refresh_devices") or user_input.get("refresh_token")
            ):
                errors["base"] = "not_loaded"
                user_input = {}

            if user_input.get("refresh_devices", False):
                try:
                    # 重新获取设备列表
                    devices = await coordinator.api_client.async_get_devices
                    coordinator._devices = devices
                    # 强制更新一次状态
                    await coordinator.async_refresh()
                    description_placeholders["message"] = "Device list has been refreshed"
                except Exception as err:
                    _LOGGER.error("Failed to refresh device list: type=%s", type(err).__name__)
                    errors["base"] = "refresh_failed"

            if user_input.get("refresh_token", False):
                try:
                    # Reject a non-string access token before refreshing
                    old_token = self._entry.data["token"].get("access_token", "")
                    if not isinstance(old_token, str):
                        raise TypeError("Invalid access token type")

                    _LOGGER.debug("Forcing token refresh...")
                    await async_refresh_entry_token(
                        self.hass,
                        self._entry,
                        HisenseOAuth2Implementation(self.hass),
                        force=True,
                    )
                    _LOGGER.info("Token refreshed successfully")
                    description_placeholders["message"] = "Token has been refreshed"
                except Exception as err:
                    _LOGGER.error("Failed to refresh token: type=%s", type(err).__name__)
                    errors["base"] = "token_refresh_failed"

            if not errors:
                return self.async_create_entry(title="", data=user_input)

        return self.async_show_form(
            step_id="init",
            data_schema=self._get_options_schema(),
            errors=errors,
            description_placeholders=description_placeholders,
        )

    def _get_options_schema(self) -> vol.Schema:
        """Get options schema."""
        return vol.Schema(
            {
                vol.Optional("refresh_devices", default=False): bool,
                vol.Optional("refresh_token", default=False): bool,
            }
        )


class OAuth2FlowHandler(
    config_entry_oauth2_flow.AbstractOAuth2FlowHandler,
    domain=DOMAIN,
):
    """Config flow to handle Hisense AC Plugin OAuth2 authentication."""

    DOMAIN = DOMAIN
    VERSION = 1

    def __init__(self) -> None:
        """Initialize the flow."""
        super().__init__()
        self._flow_impl: HisenseOAuth2Implementation | None = None

    @property
    def logger(self) -> logging.Logger:
        """Return logger."""
        return _LOGGER

    @property
    def extra_authorize_data(self) -> dict:
        """Extra data that needs to be appended to the authorize url."""
        return {}

    async def async_step_user(self, user_input: dict[str, Any] | None = None) -> FlowResult:
        """Handle a flow start."""
        _LOGGER.debug("Starting user step")
        
        await self.async_set_unique_id(DOMAIN)

        if self._async_current_entries():
            _LOGGER.debug("Aborting due to single instance allowed")
            return self.async_abort(reason="single_instance_allowed")

        if user_input is None:
            # Show initial form
            return self.async_show_form(
                step_id="user",
                data_schema=vol.Schema({
                    vol.Required("confirm_auth", default=True): bool,
                }),
                description_placeholders={
                    "oauth_callback_url": OAUTH2_CALLBACK_URL,
                    "app_name": "Hisense AC",
                    "app_id": CLIENT_ID,
                },
                last_step=True
            )

        # User has submitted the form, start OAuth
        self._flow_impl = HisenseOAuth2Implementation(self.hass)
        self.flow_impl = self._flow_impl

        try:
            url = await self._flow_impl.async_generate_authorize_url(self.flow_id)
            return self.async_external_step(step_id="auth", url=url)
        except Exception as err:
            _LOGGER.error("Failed to generate authorize URL: type=%s", type(err).__name__)
            return self.async_abort(reason="authorize_url_fail")

    async def async_step_creation(self, user_input: dict[str, Any] | None = None) -> FlowResult:
        """Handle creation step."""
        _LOGGER.debug("Starting creation step")
        return await super().async_step_creation(user_input)

    async def async_oauth_create_entry(self, data: dict) -> FlowResult:
        """Create an entry for the flow."""
        _LOGGER.debug("Creating config entry")
        
        return self.async_create_entry(
            title=self.flow_impl.name,
            data={
                **data,
                "auth_implementation": DOMAIN,
                "implementation": DOMAIN,
            },
        )

    @staticmethod
    @callback
    def async_get_options_flow(config_entry: ConfigEntry) -> HisenseOptionsFlowHandler:
        """Get the options flow for this handler."""
        return HisenseOptionsFlowHandler(config_entry)