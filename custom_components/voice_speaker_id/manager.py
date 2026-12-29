"""Shared state: who spoke in which conversation, and the enrollment."""

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, field
import logging
from typing import Any

from homeassistant.core import CALLBACK_TYPE, HomeAssistant, callback
from homeassistant.helpers.chat_session import current_session
from homeassistant.helpers.event import async_call_later
from homeassistant.util import dt as dt_util

from .client import SpeakerClient, SpeakerServiceError
from .const import (
    ENROLL_IDLE_SECONDS,
    ENROLL_SAMPLES,
    RESULT_SECONDS,
    RESULT_WAIT_SECONDS,
    STATE_UNCERTAIN,
    STATE_UNRECOGNIZED,
)

_LOGGER = logging.getLogger(__name__)


@callback
def _conversation() -> str | None:
    """Return the conversation this code runs for.

    Every device has its own. The pipeline sets it before it transcribes, and
    everything it starts inherits it: conversation agent, tools, sentence
    triggers and scripts.
    """
    return session.conversation_id if (session := current_session.get()) else None


@dataclass(eq=False)
class Run:
    """The voice of one request."""

    conversation: str | None
    speaker: str = STATE_UNCERTAIN
    details: dict[str, Any] = field(default_factory=lambda: {"reason": "listening"})
    begun: float = 0
    done: asyncio.Event = field(default_factory=asyncio.Event)


class SpeakerManager:
    """Keeps the result of each conversation and the enrollment."""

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
        self._runs: dict[str, Run] = {}
        self._latest: Run | None = None
        self._enroll_conversation: str | None = None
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
    def async_begin_run(self) -> Run:
        """Forget who spoke before, so nobody acts on an old name."""
        now = self.hass.loop.time()
        self._runs = {
            key: run
            for key, run in self._runs.items()
            if now - run.begun < RESULT_SECONDS
        }
        run = self._latest = Run(_conversation(), begun=now)
        if run.conversation is not None:
            self._runs[run.conversation] = run
        self._publish(run)
        return run

    @callback
    def _publish(self, run: Run) -> None:
        """Show the latest request in the sensor."""
        if run is not self._latest:
            return
        self.speaker = run.speaker
        self.details = run.details | {"recognized_at": dt_util.utcnow().isoformat()}
        self._changed()

    @callback
    def _set(self, run: Run, speaker: str, details: dict[str, Any]) -> None:
        run.speaker = speaker
        run.details = details
        run.done.set()
        self._publish(run)

    @callback
    def async_no_result(self, run: Run, reason: str) -> None:
        """Note why there is no comparison."""
        self._set(run, STATE_UNCERTAIN, {"reason": reason})

    async def async_current_speaker(self) -> dict[str, Any]:
        """Return who spoke the request that asks, never somebody from elsewhere."""
        conversation = _conversation()
        run = self._runs.get(conversation) if conversation else None
        if run is None or self.hass.loop.time() - run.begun > RESULT_SECONDS:
            return {"result": "not_available", "name": None}
        try:
            await asyncio.wait_for(run.done.wait(), RESULT_WAIT_SECONDS)
        except TimeoutError:
            return {"result": "uncertain", "name": None, "reason": "listening"}
        if run.speaker == STATE_UNCERTAIN:
            return {"result": "uncertain", "name": None, **run.details}
        if run.speaker == STATE_UNRECOGNIZED:
            return {"result": "unrecognized", "name": None, **run.details}
        return {"result": "recognized", "name": run.speaker, **run.details}

    @callback
    def async_renamed(self, old: str, new: str) -> None:
        """Use the new name everywhere."""
        if self.person == old:
            self.person = new
        for run in self._runs.values():
            if run.speaker == old:
                run.speaker = new
        if self.speaker == old:
            self.speaker = new

    async def async_identify(self, run: Run, audio: bytes) -> None:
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
        self._enroll_conversation = None
        self.taken = 0
        self.wanted = samples
        self.last_sample = "none"
        self._restart_idle()
        self._changed()

    @callback
    def async_enrolls_here(self) -> bool:
        """Only one device takes samples, all others keep working."""
        return self.enrolling is not None and self._enroll_conversation in (
            None,
            _conversation(),
        )

    @callback
    def async_claim_enrollment(self) -> str | None:
        """Return whose sample this is, the first device to speak takes them."""
        if not self.async_enrolls_here():
            return None
        self._enroll_conversation = _conversation()
        return self.enrolling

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
