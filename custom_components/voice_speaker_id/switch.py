"""Switch of the enrollment."""

from typing import Any

import voluptuous as vol

from homeassistant.components.switch import SwitchEntity
from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import ServiceValidationError
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

from . import valid_name
from .const import ENROLL_SAMPLES
from .entity import SpeakerEntity
from .manager import SpeakerManager


async def async_setup_entry(
    hass: HomeAssistant,
    entry: ConfigEntry[SpeakerManager],
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Add the switch."""
    async_add_entities([EnrollmentSwitch(entry, "enroll")])


class EnrollmentSwitch(SpeakerEntity, SwitchEntity):
    """While on, sentences become samples and are not carried out."""

    @property
    def is_on(self) -> bool:
        """Return whether samples are taken."""
        return self.manager.enrolling is not None

    async def async_turn_on(self, **kwargs: Any) -> None:
        """Start for the person in the text field."""
        try:
            person = valid_name(self.manager.person)
        except vol.Invalid as err:
            raise ServiceValidationError("Enter the name of the person first") from err
        self.manager.async_start_enrollment(person, ENROLL_SAMPLES)

    async def async_turn_off(self, **kwargs: Any) -> None:
        """Stop."""
        self.manager.async_stop_enrollment()
