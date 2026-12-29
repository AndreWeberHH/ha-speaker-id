"""Tests of the integration in a real Home Assistant core, without network."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
import pytest_asyncio

from homeassistant.components import stt
from homeassistant.components.stt import (
    SpeechAudioProcessing,
    SpeechMetadata,
    SpeechResult,
    SpeechResultState,
)

from homeassistant.helpers import chat_session

from custom_components.voice_speaker_id import const, valid_name
from custom_components.voice_speaker_id import stt as wrapper
from custom_components.voice_speaker_id.client import SpeakerServiceError
from custom_components.voice_speaker_id.manager import SpeakerManager

META = SpeechMetadata(
    language="de-DE",
    format=stt.AudioFormats.WAV,
    codec=stt.AudioCodecs.PCM,
    bit_rate=stt.AudioBitRates.BITRATE_16,
    sample_rate=stt.AudioSampleRates.SAMPLERATE_16000,
    channel=stt.AudioChannels.CHANNEL_MONO,
)
CHUNKS = [bytes([n]) * 640 for n in range(1, 6)]
SPECIAL = SpeechAudioProcessing(False, False, False)


class Source(stt.SpeechToTextEntity):
    """Stands in for the cloud."""

    supported_languages = ["de-DE", "en-US"]
    supported_formats = [stt.AudioFormats.WAV]
    supported_codecs = [stt.AudioCodecs.PCM]
    supported_bit_rates = [stt.AudioBitRates.BITRATE_16]
    supported_sample_rates = [stt.AudioSampleRates.SAMPLERATE_16000]
    supported_channels = [stt.AudioChannels.CHANNEL_MONO]
    audio_processing = SPECIAL

    def __init__(self):
        self.heard = []
        self.result = SpeechResult("Licht an.", SpeechResultState.SUCCESS)
        self.error = None
        self.early = False

    def async_write_ha_state(self):
        """Not registered here."""

    async def async_process_audio_stream(self, metadata, stream):
        async for chunk in stream:
            self.heard.append(chunk)
            if self.early:
                break
        if self.error:
            raise self.error
        return self.result


@pytest_asyncio.fixture
async def setup(hass):
    client = SimpleNamespace(
        identify=AsyncMock(
            return_value={
                "result": "recognized",
                "name": "Person A",
                "score": 0.8,
                "margin": 0.4,
                "speech_seconds": 2.0,
                "reason": None,
            }
        ),
        add_sample=AsyncMock(return_value={"accepted": True}),
        persons=AsyncMock(return_value={"Person A": 15}),
    )
    manager = SpeakerManager(hass, client, "stt.source")
    entry = SimpleNamespace(
        runtime_data=manager,
        entry_id="x",
        async_create_background_task=lambda h, coro, name: h.async_create_background_task(
            coro, name
        ),
    )
    entity = wrapper.SpeakerSttEntity(entry, "stt")
    entity.hass = hass
    entity.entity_id = "stt.speaker_id"
    entity.async_write_ha_state = lambda: None
    source = Source()
    with patch.object(wrapper, "async_get_speech_to_text_entity", return_value=source):
        yield SimpleNamespace(
            entity=entity, source=source, client=client, manager=manager
        )
    manager.async_stop_enrollment()


async def feed():
    for chunk in CHUNKS:
        yield chunk


async def run(s):
    return await s.entity.internal_async_process_audio_stream(META, feed())


async def test_passes_through(setup):
    assert setup.entity.async_get_audio_processing(META) == SPECIAL
    assert setup.entity.supported_languages == ["de-DE", "en-US"]
    assert setup.entity.check_metadata(META)
    assert await run(setup) is setup.source.result
    assert setup.source.heard == CHUNKS
    setup.client.identify.assert_awaited_once_with(b"".join(CHUNKS))
    assert setup.manager.speaker == "Person A"
    assert setup.manager.details["score"] == 0.8


async def test_service_down(setup):
    setup.client.identify.side_effect = SpeakerServiceError("ClientError")
    assert (await run(setup)).text == "Licht an."
    assert setup.manager.speaker == const.STATE_UNCERTAIN
    assert setup.manager.details["reason"] == "service_unavailable"


async def test_service_slow(setup):
    setup.manager.speaker = "Person B"

    async def slow(audio):
        await asyncio.sleep(1)
        return {"result": "recognized", "name": "Person A"}

    setup.client.identify.side_effect = slow
    start = asyncio.get_running_loop().time()
    assert (await run(setup)).text == "Licht an."
    assert asyncio.get_running_loop().time() - start < const.HOLD_SECONDS + 0.2
    assert setup.manager.speaker == const.STATE_UNCERTAIN
    await asyncio.sleep(0.8)
    assert setup.manager.speaker == "Person A"


async def test_late_answer_of_old_run_ignored(setup):
    old = setup.manager.async_begin_run()
    setup.manager.async_begin_run()
    await setup.manager.async_identify(old, b"xx")
    assert setup.manager.speaker == const.STATE_UNCERTAIN


async def test_source_fails(setup):
    setup.source.error = RuntimeError("cloud")
    with pytest.raises(RuntimeError):
        await run(setup)
    setup.source.error = None
    setup.source.result = SpeechResult(None, SpeechResultState.ERROR)
    assert (await run(setup)).result == SpeechResultState.ERROR


async def test_source_missing(setup):
    with patch.object(wrapper, "async_get_speech_to_text_entity", return_value=None):
        assert (await run(setup)).result == SpeechResultState.ERROR
        assert not setup.entity.check_metadata(META)


async def test_source_answers_early(setup):
    setup.source.early = True
    assert (await run(setup)).text == "Licht an."
    setup.client.identify.assert_awaited_once_with(CHUNKS[0])


async def test_enrollment_never_transcribes(setup):
    setup.manager.async_start_enrollment("Person B", 2)
    assert setup.entity.async_get_audio_processing(META).requires_external_vad
    result = await run(setup)
    assert result == SpeechResult("", SpeechResultState.SUCCESS)
    assert setup.source.heard == []
    setup.client.identify.assert_not_awaited()
    setup.client.add_sample.assert_awaited_once_with("Person B", b"".join(CHUNKS))
    # Not even when the service is away
    setup.client.add_sample.side_effect = SpeakerServiceError("x")
    assert (await run(setup)).text == ""
    assert setup.manager.enrolling == "Person B"
    # A rejected sample does not count, the wanted number ends it
    setup.client.add_sample.side_effect = None
    setup.client.add_sample.return_value = {"accepted": False}
    await run(setup)
    assert (setup.manager.taken, setup.manager.last_sample) == (1, "too_short")
    setup.client.add_sample.return_value = {"accepted": True}
    await run(setup)
    assert setup.manager.enrolling is None
    assert (await run(setup)).text == "Licht an."


async def test_enrollment_ends_when_idle(setup, hass):
    with patch("custom_components.voice_speaker_id.manager.ENROLL_IDLE_SECONDS", 0.05):
        setup.manager.async_start_enrollment("Person B", 2)
    await asyncio.sleep(0.2)
    assert setup.manager.enrolling is None


def test_names():
    assert valid_name(" Person A ") == "Person A"
    for bad in ("", "unsicher", "Unbekannt", "unknown", "x" * 51):
        with pytest.raises(Exception):
            valid_name(bad)


async def in_conversation(hass, conversation, coro_function):
    """Run like the pipeline of one device, in its own task."""

    async def task():
        with chat_session.async_get_chat_session(hass, conversation, context=None):
            return await coro_function()

    return await hass.async_create_task(task())


async def test_every_device_gets_its_own_speaker(setup, hass):
    async def slow(audio):
        await asyncio.sleep(0.05 if audio.startswith(b"a") else 0.01)
        return {"result": "recognized", "name": audio.decode()}

    setup.client.identify.side_effect = slow

    async def ask(name):
        run = setup.manager.async_begin_run()
        hass.async_create_task(setup.manager.async_identify(run, name.encode()))
        # The question waits for its own comparison, also in a new task
        return await hass.async_create_task(setup.manager.async_current_speaker())

    names = ["a1", "b1", "a2", "b2"]
    found = await asyncio.gather(
        *(in_conversation(hass, f"device {n}", lambda n=n: ask(n)) for n in names)
    )
    assert [answer["name"] for answer in found] == names


async def test_no_speaker_from_elsewhere(setup, hass):
    async def speak():
        await run(setup)
        return await setup.manager.async_current_speaker()

    assert (await in_conversation(hass, "one", speak))["name"] == "Person A"
    current = setup.manager.async_current_speaker
    assert (await in_conversation(hass, "two", current))["result"] == "not_available"
    assert (await current())["result"] == "not_available"
    # The next request of the same device forgets the name at once
    setup.client.identify.side_effect = SpeakerServiceError("x")
    answer = await in_conversation(hass, "one", speak)
    assert (answer["result"], answer["name"]) == ("uncertain", None)
    with patch("custom_components.voice_speaker_id.manager.RESULT_SECONDS", -1):
        assert (await in_conversation(hass, "one", current))["result"] == (
            "not_available"
        )


async def test_only_one_device_enrolls(setup, hass):
    setup.manager.async_start_enrollment("Person B", 3)
    assert (await in_conversation(hass, "one", lambda: run(setup))).text == ""
    assert (await in_conversation(hass, "two", lambda: run(setup))).text == "Licht an."
    assert (await in_conversation(hass, "one", lambda: run(setup))).text == ""
    assert setup.manager.taken == 2
