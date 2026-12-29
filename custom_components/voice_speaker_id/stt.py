"""Speech-to-text that passes everything on and listens for the voice."""

import asyncio
from collections.abc import AsyncGenerator, AsyncIterable
from contextlib import aclosing

from homeassistant.components.stt import (
    DEFAULT_AUDIO_PROCESSING,
    AudioBitRates,
    AudioChannels,
    AudioCodecs,
    AudioFormats,
    AudioSampleRates,
    PartialSpeechResult,
    SpeechAudioProcessing,
    SpeechMetadata,
    SpeechResult,
    SpeechResultState,
    SpeechToTextEntity,
    async_get_speech_to_text_entity,
)
from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant, callback
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

from .const import HOLD_SECONDS, MAX_AUDIO_SECONDS
from .entity import SpeakerEntity
from .manager import SpeakerManager

MAX_AUDIO_BYTES = MAX_AUDIO_SECONDS * 16000 * 2


async def async_setup_entry(
    hass: HomeAssistant,
    entry: ConfigEntry[SpeakerManager],
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Add the entity."""
    async_add_entities([SpeakerSttEntity(entry, "stt")])


class SpeakerSttEntity(SpeakerEntity, SpeechToTextEntity):
    """Wraps another speech-to-text entity."""

    def __init__(self, entry: ConfigEntry[SpeakerManager], key: str) -> None:
        """Initialize."""
        super().__init__(entry, key)
        self._entry = entry

    @property
    def _source(self) -> SpeechToTextEntity | None:
        source = async_get_speech_to_text_entity(self.hass, self.manager.source)
        return None if source is self else source

    @property
    def supported_languages(self) -> list[str]:
        """Return the languages of the wrapped entity."""
        return source.supported_languages if (source := self._source) else []

    @property
    def supported_formats(self) -> list[AudioFormats]:
        """Return the formats of the wrapped entity."""
        return source.supported_formats if (source := self._source) else []

    @property
    def supported_codecs(self) -> list[AudioCodecs]:
        """Return the codecs of the wrapped entity."""
        return source.supported_codecs if (source := self._source) else []

    @property
    def supported_bit_rates(self) -> list[AudioBitRates]:
        """Return the bit rates of the wrapped entity."""
        return source.supported_bit_rates if (source := self._source) else []

    @property
    def supported_sample_rates(self) -> list[AudioSampleRates]:
        """Return the sample rates of the wrapped entity."""
        return source.supported_sample_rates if (source := self._source) else []

    @property
    def supported_channels(self) -> list[AudioChannels]:
        """Return the channels of the wrapped entity."""
        return source.supported_channels if (source := self._source) else []

    @callback
    def async_get_audio_processing(
        self, metadata: SpeechMetadata
    ) -> SpeechAudioProcessing:
        """Return what the wrapped entity asks for."""
        # Nobody transcribes a sample, so the pipeline has to find its end
        if not self.manager.async_enrolls_here() and (source := self._source):
            return source.async_get_audio_processing(metadata)
        return DEFAULT_AUDIO_PROCESSING

    async def async_process_audio_stream_with_progress(
        self, metadata: SpeechMetadata, stream: AsyncIterable[bytes]
    ) -> AsyncGenerator[PartialSpeechResult | SpeechResult]:
        """Transcribe with the wrapped entity, compare the voice beside it."""
        comparable = (
            metadata.codec == AudioCodecs.PCM
            and metadata.sample_rate == AudioSampleRates.SAMPLERATE_16000
            and metadata.bit_rate == AudioBitRates.BITRATE_16
            and metadata.channel == AudioChannels.CHANNEL_MONO
        )
        if (person := self.manager.async_claim_enrollment()) is not None:
            await self._async_take_sample(person, stream, comparable)
            # Without a text the pipeline ends here: no sentence trigger,
            # no conversation agent, nothing is switched.
            yield SpeechResult("", SpeechResultState.SUCCESS)
            return

        run = self.manager.async_begin_run()
        if (source := self._source) is None:
            self.manager.async_no_result(run, "source_unavailable")
            yield SpeechResult(None, SpeechResultState.ERROR)
            return

        heard = bytearray()
        task: asyncio.Task[None] | None = None

        @callback
        def compare() -> None:
            nonlocal task
            if task is None and comparable and heard:
                task = self._entry.async_create_background_task(
                    self.hass,
                    self.manager.async_identify(run, bytes(heard)),
                    "compare voice",
                )

        async def listen_in() -> AsyncGenerator[bytes]:
            async for chunk in stream:
                if comparable and len(heard) < MAX_AUDIO_BYTES:
                    heard.extend(chunk)
                yield chunk
            compare()

        try:
            async with aclosing(
                source.internal_async_process_audio_stream_with_progress(
                    metadata, listen_in()
                )
            ) as results:
                async for result in results:
                    if isinstance(result, SpeechResult):
                        # Some sources answer before the audio ends
                        compare()
                        if task is not None:
                            await asyncio.wait({task}, timeout=HOLD_SECONDS)
                        else:
                            self.manager.async_no_result(run, "no_audio")
                    yield result
        except Exception:
            if task is None:
                self.manager.async_no_result(run, "transcription_failed")
            raise

    async def _async_take_sample(
        self, person: str, stream: AsyncIterable[bytes], comparable: bool
    ) -> None:
        heard = bytearray()
        async for chunk in stream:
            heard.extend(chunk)
            if len(heard) >= MAX_AUDIO_BYTES:
                break
        if comparable and heard:
            await self.manager.async_add_sample(person, bytes(heard))
