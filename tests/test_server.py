"""Tests of the comparison service, with synthetic voices only.

Needs MODEL_DIR (the two models) and VOICE_DIR (<voice>-<n>.wav, 16 kHz mono).
"""

import io
import json
import os
from pathlib import Path
import sys
import threading
import time
import urllib.error
import urllib.request
import wave
import zipfile
from http.server import ThreadingHTTPServer

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "speaker_id"))
server = pytest.importorskip("server")

VOICES = Path(os.environ.get("VOICE_DIR", "missing"))
MODELS = Path(os.environ.get("MODEL_DIR", "missing"))
pytestmark = pytest.mark.skipif(not VOICES.exists(), reason="no test voices")


def pcm(name: str) -> bytes:
    with wave.open(str(VOICES / f"{name}.wav")) as file:
        return file.readframes(file.getnframes())


@pytest.fixture(scope="module")
def service(tmp_path_factory):
    data = tmp_path_factory.mktemp("data")
    voices = server.Voices(MODELS, data, {})
    http = ThreadingHTTPServer(("127.0.0.1", 0), server.make_handler(voices, "secret"))
    threading.Thread(target=http.serve_forever, daemon=True).start()

    def call(method, path, body=None, key="secret"):
        request = urllib.request.Request(
            f"http://127.0.0.1:{http.server_port}{path}",
            data=body,
            method=method,
            headers={"Authorization": f"Bearer {key}"},
        )
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                return response.status, json.load(response)
        except urllib.error.HTTPError as err:
            return err.code, json.load(err)

    call.data = data
    yield call
    http.shutdown()


def test_key_needed(service):
    assert service("GET", "/persons", key="wrong")[0] == 401


def test_bad_audio(service):
    assert service("POST", "/identify", b"x")[0] == 400


def test_no_profiles_then_recognize(service):
    assert service("POST", "/identify", pcm("Anna-1"))[1]["reason"] == "no_profiles"
    for voice in ("Anna", "Reed"):
        for number in range(1, 6):
            path = f"/persons/{voice}%20M%C3%BCller/samples"
            answer = service("POST", path, pcm(f"{voice}-{number}"))[1]
            assert answer["accepted"] and answer["count"] == number
    for voice in ("Anna", "Reed"):
        for number in (6, 7, 8):
            start = time.perf_counter()
            answer = service("POST", "/identify", pcm(f"{voice}-{number}"))[1]
            print(voice, number, round(time.perf_counter() - start, 3), answer)
            assert answer["name"] == f"{voice} Müller"
    for number in (9, 10):
        print("short", service("POST", "/identify", pcm(f"Anna-{number}"))[1])
    for number in (6, 7, 8):
        print("stranger", service("POST", "/identify", pcm(f"Rocko-{number}"))[1])


def test_silence_and_noise(service):
    silence = bytes(32000 * 2)
    assert service("POST", "/identify", silence)[1]["reason"] == "too_short"
    speech = np.frombuffer(pcm("Anna-10"), dtype="<i2")
    padded = np.concatenate([np.zeros(48000, "<i2"), speech]).tobytes()
    assert service("POST", "/identify", padded)[1]["speech_seconds"] < 1.2
    noise = (np.random.default_rng(1).normal(0, 900, 48000)).astype("<i2").tobytes()
    print("noise", service("POST", "/identify", noise)[1])
    assert service("POST", "/identify", noise)[1]["result"] != "recognized"


def test_only_numbers_stored(service):
    files = [path.name for path in service.data.iterdir()]
    assert files == ["profiles.json"]
    assert (service.data / "profiles.json").stat().st_mode & 0o77 == 0
    print({k: v[:2] for k, v in service("GET", "/quality")[1].items()})


def test_reload_and_delete(service):
    assert server.Voices(MODELS, service.data, {}).counts()["Anna Müller"] == 5
    old, new = "/persons/Anna%20M%C3%BCller", "Ren%C3%A9"
    assert service("POST", f"{old}/rename/Reed%20M%C3%BCller")[1]["result"] == "exists"
    assert service("POST", f"/persons/Nobody/rename/{new}")[1]["result"] == "not_found"
    before = json.loads((service.data / "profiles.json").read_text())["Anna Müller"]
    assert service("POST", f"{old}/rename/{new}")[1]["result"] == "renamed"
    after = json.loads((service.data / "profiles.json").read_text())
    assert after["René"] == before and "Anna Müller" not in after
    assert service("POST", "/identify", pcm("Anna-6"))[1]["name"] == "René"
    assert service("DELETE", f"/persons/{new}")[1]["removed"]
    assert "René" not in json.loads((service.data / "profiles.json").read_text())


def test_recording_mode(tmp_path):
    recordings = server.Recordings(tmp_path, "Rec ")
    voices = server.Voices(MODELS, tmp_path, {})
    http = ThreadingHTTPServer(
        ("127.0.0.1", 0), server.make_handler(voices, "k", recordings)
    )
    page = ThreadingHTTPServer(
        ("127.0.0.1", 0), server.make_page_handler(recordings, "127.0.0.1")
    )
    closed = ThreadingHTTPServer(("127.0.0.1", 0), server.make_page_handler(recordings))
    for one in (http, page, closed):
        threading.Thread(target=one.serve_forever, daemon=True).start()

    def call(on, method, path, body=None):
        request = urllib.request.Request(
            f"http://127.0.0.1:{on.server_port}{path}",
            data=body,
            method=method,
            headers={"Authorization": "Bearer k"},
        )
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.read()

    audio = pcm("Anna-1")
    path = "/persons/Rec%20Ren%C3%A9%201/samples"
    for _ in range(3):
        assert json.loads(call(http, "POST", path, audio))["accepted"]
    assert json.loads(call(http, "GET", "/persons"))["persons"] == {"Rec René 1": 3}
    assert not voices.people
    assert json.loads(call(http, "POST", "/identify", audio))["reason"] == "no_profiles"
    with zipfile.ZipFile(io.BytesIO(call(page, "GET", "/recordings.zip"))) as archive:
        names = archive.namelist()
        assert len(names) == 3 and names[0].startswith("Rec René 1/")
        with wave.open(io.BytesIO(archive.read(names[0]))) as file:
            assert file.readframes(file.getnframes()) == audio
    assert "Rec René 1: 3" in call(page, "GET", "/").decode()
    with pytest.raises(urllib.error.HTTPError) as refused:
        call(closed, "GET", "/recordings.zip")
    assert refused.value.code == 403
    voices.add("B", server.np.frombuffer(audio, "<i2").astype(np.float32) / 32768)
    with zipfile.ZipFile(io.BytesIO(recordings.archive(voices))) as archive:
        assert len(archive.namelist()) == 4
        prints = json.loads(archive.read("voices.json"))
    assert "campplus" in prints["B"][0]["prints"]
    checked = json.loads(recordings.check(voices))
    assert len(checked) == 3 and all(row["ms"] >= 0 for row in checked)
    old = recordings._files()[0]
    os.utime(old, (0, 0))
    recordings.expire()
    assert recordings.counts() == {"Rec René 1": 2}
    call(http, "POST", "/persons/Rec%20B/samples", audio)
    assert json.loads(call(http, "DELETE", "/persons/Rec%20B"))["removed"]
    call(page, "POST", "/delete", b"")
    assert recordings.counts() == {} and not list(tmp_path.glob("recordings"))
    off = server.Recordings(tmp_path, "")
    assert not off.wanted("Rec René 1")
