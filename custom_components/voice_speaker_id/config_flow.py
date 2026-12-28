"""Setup, started by the app itself."""

from typing import Any

import voluptuous as vol

from homeassistant.components.stt import DOMAIN as STT_DOMAIN
from homeassistant.config_entries import ConfigFlow, ConfigFlowResult
from homeassistant.const import CONF_HOST, CONF_PORT
from homeassistant.helpers.aiohttp_client import async_get_clientsession
from homeassistant.helpers.selector import EntitySelector, EntitySelectorConfig
from homeassistant.helpers.service_info.hassio import HassioServiceInfo

from .client import SpeakerClient, SpeakerServiceError
from .const import CONF_API_KEY, CONF_SOURCE, DEFAULT_SOURCE, DOMAIN


class SpeakerConfigFlow(ConfigFlow, domain=DOMAIN):
    """The app brings address and key, only the source is asked."""

    def __init__(self) -> None:
        """Initialize."""
        self._data: dict[str, Any] = {}

    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Point to the app."""
        return self.async_abort(reason="use_app")

    async def async_step_hassio(
        self, discovery_info: HassioServiceInfo
    ) -> ConfigFlowResult:
        """Take address and key from the app."""
        config = discovery_info.config
        self._data = {
            CONF_HOST: config[CONF_HOST],
            CONF_PORT: config[CONF_PORT],
            CONF_API_KEY: config[CONF_API_KEY],
        }
        await self.async_set_unique_id(discovery_info.slug)
        self._abort_if_unique_id_configured(updates=self._data)
        return await self.async_step_confirm()

    async def async_step_confirm(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Ask which speech-to-text does the work."""
        errors: dict[str, str] = {}
        if user_input is not None:
            client = SpeakerClient(
                async_get_clientsession(self.hass),
                self._data[CONF_HOST],
                self._data[CONF_PORT],
                self._data[CONF_API_KEY],
            )
            try:
                await client.persons()
            except SpeakerServiceError:
                errors["base"] = "cannot_connect"
            else:
                return self.async_create_entry(
                    title="Speaker ID", data=self._data | user_input
                )
        return self.async_show_form(
            step_id="confirm",
            data_schema=vol.Schema(
                {
                    vol.Required(CONF_SOURCE, default=DEFAULT_SOURCE): EntitySelector(
                        EntitySelectorConfig(domain=STT_DOMAIN)
                    )
                }
            ),
            errors=errors,
        )
