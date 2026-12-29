"""Recognize who speaks to Assist, compared locally."""

from datetime import timedelta

import voluptuous as vol

from homeassistant.config_entries import ConfigEntry
from homeassistant.const import CONF_HOST, CONF_PORT, Platform
from homeassistant.core import (
    HomeAssistant,
    ServiceCall,
    ServiceResponse,
    SupportsResponse,
)
from homeassistant.exceptions import HomeAssistantError, ServiceValidationError
from homeassistant.helpers import config_validation as cv
from homeassistant.helpers.aiohttp_client import async_get_clientsession
from homeassistant.helpers.event import async_track_time_interval
from homeassistant.helpers.typing import ConfigType

from .client import SpeakerClient, SpeakerServiceError
from .const import (
    CONF_API_KEY,
    CONF_SOURCE,
    DOMAIN,
    ENROLL_SAMPLES,
    PERSONS_REFRESH_SECONDS,
    RESERVED_NAMES,
)
from .manager import SpeakerManager

PLATFORMS = [Platform.SENSOR, Platform.STT, Platform.SWITCH, Platform.TEXT]
CONFIG_SCHEMA = cv.config_entry_only_config_schema(DOMAIN)

type SpeakerConfigEntry = ConfigEntry[SpeakerManager]


def valid_name(value: str) -> str:
    """Return a usable name of a person."""
    name = value.strip()
    if not name or len(name) > 50 or name.lower() in RESERVED_NAMES:
        raise vol.Invalid("not a usable name")
    return name


PERSON = vol.All(cv.string, valid_name)


def _manager(hass: HomeAssistant) -> SpeakerManager:
    entries = hass.config_entries.async_loaded_entries(DOMAIN)
    if not entries:
        raise ServiceValidationError("Speaker ID is not set up")
    return entries[0].runtime_data


async def async_setup(hass: HomeAssistant, config: ConfigType) -> bool:
    """Register the actions."""

    async def start(call: ServiceCall) -> None:
        _manager(hass).async_start_enrollment(
            call.data["person"], call.data["samples"]
        )

    async def stop(call: ServiceCall) -> None:
        _manager(hass).async_stop_enrollment()

    async def delete(call: ServiceCall) -> None:
        try:
            found = await _manager(hass).client.remove(call.data["person"])
        except SpeakerServiceError as err:
            raise HomeAssistantError(f"Service not available: {err}") from err
        if not found:
            raise ServiceValidationError("This person is not known")
        await _manager(hass).async_refresh_persons()

    async def rename(call: ServiceCall) -> None:
        manager = _manager(hass)
        old, new = call.data["person"], call.data["new_name"]
        if manager.enrolling is not None:
            raise ServiceValidationError("Stop taking voice samples first")
        try:
            result = await manager.client.rename(old, new)
        except SpeakerServiceError as err:
            raise HomeAssistantError(f"Service not available: {err}") from err
        if result == "exists":
            raise ServiceValidationError("The new name is already in use")
        if result != "renamed":
            raise ServiceValidationError("This person is not known")
        manager.async_renamed(old, new)
        await manager.async_refresh_persons()

    async def current_speaker(call: ServiceCall) -> ServiceResponse:
        return await _manager(hass).async_current_speaker()

    async def report(call: ServiceCall) -> ServiceResponse:
        client = _manager(hass).client
        try:
            return {
                "persons": await client.persons(),
                "quality": await client.quality(),
            }
        except SpeakerServiceError as err:
            raise HomeAssistantError(f"Service not available: {err}") from err

    hass.services.async_register(
        DOMAIN,
        "start_enrollment",
        start,
        vol.Schema(
            {
                vol.Required("person"): PERSON,
                vol.Optional("samples", default=ENROLL_SAMPLES): vol.All(
                    vol.Coerce(int), vol.Range(1, 50)
                ),
            }
        ),
    )
    hass.services.async_register(DOMAIN, "stop_enrollment", stop, vol.Schema({}))
    hass.services.async_register(
        DOMAIN, "delete_person", delete, vol.Schema({vol.Required("person"): PERSON})
    )
    hass.services.async_register(
        DOMAIN,
        "rename_person",
        rename,
        vol.Schema({vol.Required("person"): PERSON, vol.Required("new_name"): PERSON}),
    )
    hass.services.async_register(
        DOMAIN,
        "current_speaker",
        current_speaker,
        vol.Schema({}),
        supports_response=SupportsResponse.ONLY,
    )
    hass.services.async_register(
        DOMAIN,
        "report",
        report,
        vol.Schema({}),
        supports_response=SupportsResponse.ONLY,
    )
    return True


async def async_setup_entry(hass: HomeAssistant, entry: SpeakerConfigEntry) -> bool:
    """Set up, also while the service is away: speech must keep working."""
    client = SpeakerClient(
        async_get_clientsession(hass),
        entry.data[CONF_HOST],
        entry.data[CONF_PORT],
        entry.data[CONF_API_KEY],
    )
    manager = SpeakerManager(hass, client, entry.data[CONF_SOURCE])
    entry.runtime_data = manager
    await manager.async_refresh_persons()
    await hass.config_entries.async_forward_entry_setups(entry, PLATFORMS)
    entry.async_on_unload(
        async_track_time_interval(
            hass,
            manager.async_refresh_persons,
            timedelta(seconds=PERSONS_REFRESH_SECONDS),
        )
    )
    return True


async def async_unload_entry(hass: HomeAssistant, entry: SpeakerConfigEntry) -> bool:
    """Unload."""
    entry.runtime_data.async_stop_enrollment()
    return await hass.config_entries.async_unload_platforms(entry, PLATFORMS)
