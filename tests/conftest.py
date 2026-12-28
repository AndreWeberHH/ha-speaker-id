"""A bare Home Assistant core for the tests."""

from pathlib import Path
import sys

import homeassistant  # noqa: F401  (has to come before httpx)
from homeassistant.core import HomeAssistant
import pytest_asyncio

sys.path.insert(0, str(Path(__file__).parents[1]))


@pytest_asyncio.fixture
async def hass(tmp_path):
    """Return a core that is not started."""
    core = HomeAssistant(str(tmp_path))
    yield core
    await core.async_stop(force=True)
