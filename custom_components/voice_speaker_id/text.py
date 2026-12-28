"""Name of the person to enroll."""

from homeassistant.components.text import TextEntity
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
    """Add the text field."""
    async_add_entities([PersonText(entry, "person")])


class PersonText(SpeakerEntity, TextEntity):
    """Whose voice is enrolled next."""

    _attr_native_max = 50

    @property
    def native_value(self) -> str:
        """Return the name."""
        return self.manager.person

    async def async_set_value(self, value: str) -> None:
        """Take the name."""
        self.manager.person = value.strip()
        self.async_write_ha_state()
