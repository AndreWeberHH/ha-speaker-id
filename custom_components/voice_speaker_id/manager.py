"""Shared state: last speaker and enrollment."""

from collections.abc import Callable
import logging
from typing import Any

from homeassistant.core import CALLBACK_TYPE, HomeAssistant, callback
from homeassistant.helpers.event import async_call_later
from homeassistant.util import dt as dt_util

from .client import SpeakerClient, SpeakerServiceError
from .const import (
    ENROLL_IDLE_SECONDS,
    ENROLL_SAMPLES,
    STATE_UNCERTAIN,
    STATE_UNRECOGNIZED,
)

_LOGGER = logging.getLogger(__name__)


class SpeakerManager:
    """Keeps the result of the last run and the enrollment."""

    def __init__(self, hass: HomeAssistant, client: SpeakerClient, source: str) -> None:
        """Initialize."""
        self.hass = hass
        self.client = client
        self.source = source
        self.speaker = STATE_UNCERTAIN
        self.details: dict[str, Any] = {"reason": "no_run_yet"}
        self.person = ""
        self.persons: dict[str, int] | None = None
        self.enrolling: str | None = None
        self.taken = 0
        self.wanted = ENROLL_SAMPLES
        self.last_sample = "none"
        self._run = 0
        self._cancel_idle: CALLBACK_TYPE | None = None
        self._listeners: set[Callable[[], None]] = set()

    @callback
    def async_listen(self, listener: Callable[[], None]) -> CALLBACK_TYPE:
        """Tell an entity about changes."""
        self._listeners.add(listener)
        return lambda: self._listeners.discard(listener)

    @callback
    def _changed(self) -> None:
        for listener in list(self._listeners):
            listener()

    async def async_refresh_persons(self, _now: Any = None) -> None:
        """Read who is enrolled, None while the service is away."""
        try:
            persons = await self.client.persons()
        except SpeakerServiceError:
            persons = None
        if persons != self.persons:
            self.persons = persons
            self._changed()

    @callback
    def async_begin_run(self) -> int:
        """Forget the last speaker, so nobody acts on an old name."""
        self._run += 1
        self._set(self._run, STATE_UNCERTAIN, {"reason": "listening"})
        return self._run

    @callback
    def _set(self, run: int, speaker: str, details: dict[str, Any]) -> None:
        if run != self._run:
            return
        self.speaker = speaker
        self.details = details | {"recognized_at": dt_util.utcnow().isoformat()}
        self._changed()

    @callback
    def async_no_result(self, run: int, reason: str) -> None:
        """Note why there is no comparison."""
        self._set(run, STATE_UNCERTAIN, {"reason": reason})

    async def async_identify(self, run: int, audio: bytes) -> None:
        """Compare and publish, never raise."""
        try:
            answer = await self.client.identify(audio)
        except SpeakerServiceError as err:
            _LOGGER.warning("Speaker comparison not available: %s", err)
            self.async_no_result(run, "service_unavailable")
            return
        speaker = STATE_UNCERTAIN
        if answer.get("result") == "recognized" and answer.get("name"):
            speaker = answer["name"]
        elif answer.get("result") == "unrecognized":
            speaker = STATE_UNRECOGNIZED
        keys = ("reason", "score", "margin", "speech_seconds")
        self._set(run, speaker, {key: answer.get(key) for key in keys})

    @callback
    def async_start_enrollment(self, person: str, samples: int) -> None:
        """Take the next sentences as samples of this person."""
        self.enrolling = person
        self.taken = 0
        self.wanted = samples
        self.last_sample = "none"
        self._restart_idle()
        self._changed()

    @callback
    def async_stop_enrollment(self) -> None:
        """Return to normal operation."""
        if self._cancel_idle:
            self._cancel_idle()
            self._cancel_idle = None
        self.enrolling = None
        self._changed()

    @callback
    def _restart_idle(self) -> None:
        if self._cancel_idle:
            self._cancel_idle()

        @callback
        def idle(_now: Any) -> None:
            self._cancel_idle = None
            self.async_stop_enrollment()

        self._cancel_idle = async_call_later(self.hass, ENROLL_IDLE_SECONDS, idle)

    async def async_add_sample(self, person: str, audio: bytes) -> None:
        """Store a sample, never raise."""
        try:
            answer = await self.client.add_sample(person, audio)
        except SpeakerServiceError as err:
            _LOGGER.warning("Sample not stored: %s", err)
            self.last_sample = "service_unavailable"
            self._changed()
            return
        await self.async_refresh_persons()
        if self.enrolling != person:
            return
        if answer.get("accepted"):
            self.taken += 1
            self.last_sample = "accepted"
        else:
            self.last_sample = "too_short"
        if self.taken >= self.wanted:
            self.async_stop_enrollment()
            return
        self._restart_idle()
        self._changed()
