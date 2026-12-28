"""Common base of the entities."""

from homeassistant.config_entries import ConfigEntry
from homeassistant.helpers.device_registry import DeviceEntryType, DeviceInfo
from homeassistant.helpers.entity import Entity

from .const import DOMAIN
from .manager import SpeakerManager


class SpeakerEntity(Entity):
    """Belongs to the one device and follows the manager."""

    _attr_has_entity_name = True
    _attr_should_poll = False

    def __init__(self, entry: ConfigEntry[SpeakerManager], key: str) -> None:
        """Initialize."""
        self.manager = entry.runtime_data
        self._attr_translation_key = key
        self._attr_unique_id = f"{entry.entry_id}_{key}"
        self._attr_device_info = DeviceInfo(
            identifiers={(DOMAIN, entry.entry_id)},
            name="Speaker ID",
            entry_type=DeviceEntryType.SERVICE,
        )

    async def async_added_to_hass(self) -> None:
        """Follow changes."""
        await super().async_added_to_hass()
        self.async_on_remove(self.manager.async_listen(self.async_write_ha_state))
