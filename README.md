# Speaker ID for Assist

Tells Home Assistant who is speaking to Assist. Everything about the voice is compared on your own machine.

The repository has two parts:

- **App `Speaker ID`**: a small service that turns speech into a voice print and compares it. It is only reachable inside the internal app network and needs a key that it creates itself.
- **Integration `voice_speaker_id`**: a speech-to-text entity that wraps the one you already use. Audio goes on unchanged, the text comes back unchanged. Beside that, the voice is compared.

If the service is slow or away, speech recognition carries on as before.

## Install

1. Add this repository in the app store of Home Assistant and install the app. The first build downloads about 100 MB. Do not start it yet.
2. Add the same repository to the Marketplace (category integration) and download the integration.
3. Start the app. Home Assistant then discovers the integration. Confirm it and choose your current speech-to-text entity.
4. Copy your Assist pipeline, choose the new speech-to-text entity in the copy, and assign the copy to the satellites you want.

## Teach voices

Enter a name in *Person to enroll* and switch on *Take voice samples*. Each sentence spoken to the first device that hears you is now a sample, all other devices keep working. It is **not** transcribed and **not** carried out. The satellite may signal that it understood nothing, that is expected. It ends after 15 samples, or after three minutes without one. A person is used for comparison from three samples on.

## Result

The sensor *Speaker* shows the name, `unsicher` (uncertain) or `unbekannt` (unrecognized). Attributes: `score`, `margin` to the next person, `speech_seconds`, `reason`, `recognized_at`. At the start of each request it goes back to `unsicher`, so an old name never stays.

The sensor shows the latest request of all devices. **To act on a name, use the action `voice_speaker_id.current_speaker` instead**, in a sentence trigger or in a script that your assistant may call. It answers for the conversation that runs it, so several rooms at once never mix up. `result` is `recognized`, `uncertain`, `unrecognized` or `not_available` (typed, or a device without this speech-to-text entity), `name` is only set for `recognized`. Let such an automation run in `parallel` mode.

```yaml
- action: voice_speaker_id.current_speaker
  response_variable: voice
- set_conversation_response: >-
    {{ 'You are ' ~ voice.name if voice.result == 'recognized' else 'I am not sure.' }}
```

Thresholds are options of the app. The action `voice_speaker_id.report` shows how well the stored samples separate, for both included models.

## Limits

- Very short commands carry too little voice and stay `unsicher`.
- This is a convenience, not a security feature. A recording can fool it. Do not unlock doors with it.

## Data

Recordings are not stored (see below for the one exception), only the numeric voice prints and the names, in the data folder of the app. They are left out of Home Assistant backups, so teach the voices again after a restore. The sensor *Enrolled persons* lists them. Rename a person with the action `voice_speaker_id.rename_person`, delete one with `voice_speaker_id.delete_person`. Ask people before you enroll them.

## Recording mode for measurements

To compare models or thresholds you need real sentences. The app option `recording_prefix` is empty by default, and nothing is recorded. If you set it, for example to `Test`, then enrolling a name that starts with it keeps the audio instead of a voice print. It is not transcribed, not carried out and not used for the comparison. *Enrolled persons* shows the count. The page of the app offers the download, which also contains the voice prints for the comparison, a comparison with the current settings, and *Delete all*. Recordings are left out of backups and are deleted after seven days. Ask everybody first, and remove the option afterwards.

## Sources

[sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx), with models from [3D-Speaker](https://github.com/modelscope/3D-Speaker) (CAM++) and [WeSpeaker](https://github.com/wenet-e2e/wespeaker) (ResNet34). Both are downloaded unchanged when the app is built and checked against fixed checksums. The ResNet34 model (`wespeaker_en_voxceleb_resnet34_LM`) by the WeSpeaker authors was trained on [VoxCeleb](https://mm.kaist.ac.kr/datasets/voxceleb/) and is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The two models score differently, so each needs its own thresholds. In a small test with two voices, `resnet34` worked with `threshold` 0.31, `margin` 0.15 and `unrecognized_below` 0.15. Measure with your own voices.

## Tests

`tests/test_integration.py` needs `homeassistant`, `pytest` and `pytest-asyncio`. `tests/test_server.py` also needs `sherpa-onnx`, the models (`MODEL_DIR`) and synthetic voices (`VOICE_DIR`).
