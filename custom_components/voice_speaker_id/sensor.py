"""Who spoke last, and how the enrollment goes."""

from typing import Any

from homeassistant.components.sensor import SensorEntity
from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

from .entity import SpeakerEntity
from .manager import SpeakerManager


async def async_setup_entry(
    hass: HomeAssistant,
    entry: ConfigEntry[SpeakerManager],
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Add the sensors."""
    async_add_entities(
        [
            SpeakerSensor(entry, "speaker"),
            EnrollmentSensor(entry, "enrollment"),
            PersonsSensor(entry, "persons"),
        ]
    )


class SpeakerSensor(SpeakerEntity, SensorEntity):
    """The recognized person."""

    @property
    def native_value(self) -> str:
        """Return the name, or that it is not certain."""
        return self.manager.speaker

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        """Return the score and the reason."""
        return self.manager.details


class EnrollmentSensor(SpeakerEntity, SensorEntity):
    """Progress of the enrollment."""

    @property
    def native_value(self) -> str:
        """Return the number of samples taken."""
        return f"{self.manager.taken}/{self.manager.wanted}"

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        """Return whose voice is taken and what became of the last sample."""
        return {
            "person": self.manager.enrolling,
            "active": self.manager.enrolling is not None,
            "last_sample": self.manager.last_sample,
        }


class PersonsSensor(SpeakerEntity, SensorEntity):
    """Who is enrolled, with the number of samples."""

    @property
    def native_value(self) -> str | None:
        """Return for example: Person A (15), Person B (12)."""
        if self.manager.persons is None:
            return None
        text = ", ".join(
            f"{name} ({count})" for name, count in sorted(self.manager.persons.items())
        )
        return text[:255] or "-"

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        """Return the numbers by name."""
        return {"persons": self.manager.persons}
