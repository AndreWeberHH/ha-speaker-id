"""Local voice comparison service.

Takes raw audio (16 kHz, 16 bit, mono), returns who it sounds like. Only the
numeric voice prints are stored, never the audio. The one exception is the
recording mode for measurements, which is off unless an option names a prefix.
"""

from datetime import UTC, datetime
import hmac
import html
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import secrets
import shutil
import socket
import threading
import time
from urllib.parse import quote, unquote
import urllib.request
import wave
import zipfile

import numpy as np
import sherpa_onnx

SAMPLE_RATE = 16000
MAX_BODY = SAMPLE_RATE * 2 * 40
FRAME = SAMPLE_RATE // 50
MIN_SAMPLES = 3
MAX_SPEECH = 6 * SAMPLE_RATE  # more does not help and takes time
PORT = 8099
INGRESS_PORT = 8098
# Only the Supervisor may ask for the page, it has checked the login
INGRESS_FROM = "172.30.32.2"
RECORDINGS_PER_NAME = 40
RECORDING_DAYS = 7
DISCOVERY = "voice_speaker_id"

DEFAULTS = {
    "model": "campplus",
    "threshold": 0.6,
    "unrecognized_below": 0.25,
    "margin": 0.1,
    "min_speech_seconds": 1.0,
    "recording_prefix": "",
}


def write_private(path: Path, text: str) -> None:
    """Replace a file in one step, readable for this service only."""
    temp = path.with_suffix(".tmp")
    fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as file:
        file.write(text)
    temp.replace(path)


def keep_speech(samples: np.ndarray) -> np.ndarray:
    """Cut silence: keep frames well above the background and near the peak."""
    count = len(samples) // FRAME
    if count == 0:
        return samples[:0]
    frames = samples[: count * FRAME].reshape(count, FRAME)
    level = 20 * np.log10(np.sqrt((frames**2).mean(axis=1)) + 1e-6)
    loud = float(np.percentile(level, 95))
    if loud < -55:
        return samples[:0]
    limit = max(loud - 30, min(float(np.percentile(level, 10)) + 6, loud - 12))
    voiced = level > limit
    # Keep 60 ms around speech, so that soft consonants stay in
    padded = np.convolve(voiced, np.ones(7), "same") > 0
    return frames[padded].reshape(-1)


class Voices:
    """Voice prints and the comparison."""

    def __init__(self, models: Path, data: Path, options: dict) -> None:
        self.options = {**DEFAULTS, **options}
        self.path = data / "profiles.json"
        self.lock = threading.Lock()
        self.extractors = {
            path.stem: sherpa_onnx.SpeakerEmbeddingExtractor(
                sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                    model=str(path), num_threads=1, provider="cpu"
                )
            )
            for path in sorted(models.glob("*.onnx"))
        }
        if self.options["model"] not in self.extractors:
            raise SystemExit(f"Model {self.options['model']} is missing")
        self.people: dict[str, list[dict]] = (
            json.loads(self.path.read_text()) if self.path.exists() else {}
        )

    def _print(self, model: str, speech: np.ndarray) -> np.ndarray:
        extractor = self.extractors[model]
        stream = extractor.create_stream()
        stream.accept_waveform(SAMPLE_RATE, speech)
        stream.input_finished()
        vector = np.array(extractor.compute(stream), dtype=np.float32)
        return vector / (np.linalg.norm(vector) + 1e-9)

    def _save(self) -> None:
        write_private(self.path, json.dumps(self.people))

    @staticmethod
    def _center(vectors: list) -> np.ndarray:
        center = np.mean(np.array(vectors, dtype=np.float32), axis=0)
        return center / (np.linalg.norm(center) + 1e-9)

    def counts(self) -> dict[str, int]:
        with self.lock:
            return {name: len(samples) for name, samples in self.people.items()}

    def add(self, name: str, audio: np.ndarray) -> dict:
        speech = keep_speech(audio)
        seconds = round(len(speech) / SAMPLE_RATE, 2)
        with self.lock:
            accepted = seconds >= self.options["min_speech_seconds"]
            if accepted:
                prints = {
                    model: [round(float(x), 6) for x in self._print(model, speech)]
                    for model in self.extractors
                }
                self.people.setdefault(name, []).append(
                    {"seconds": seconds, "prints": prints}
                )
                self._save()
            return {
                "accepted": accepted,
                "speech_seconds": seconds,
                "count": len(self.people.get(name, [])),
            }

    def remove(self, name: str) -> bool:
        with self.lock:
            found = self.people.pop(name, None) is not None
            if found:
                self._save()
            return found

    def rename(self, old: str, new: str) -> str:
        """Give a person another name, never merge two people."""
        with self.lock:
            if old not in self.people:
                return "not_found"
            if new in self.people:
                return "exists"
            self.people[new] = self.people.pop(old)
            self._save()
            return "renamed"

    def identify(self, audio: np.ndarray) -> dict:
        speech = keep_speech(audio)
        out = {
            "result": "uncertain",
            "name": None,
            "reason": None,
            "score": None,
            "margin": None,
            "speech_seconds": round(len(speech) / SAMPLE_RATE, 2),
        }
        model = self.options["model"]
        with self.lock:
            centers = {
                name: self._center([s["prints"][model] for s in samples])
                for name, samples in self.people.items()
                if len(samples) >= MIN_SAMPLES
            }
            if not centers:
                return out | {"reason": "no_profiles"}
            if out["speech_seconds"] < self.options["min_speech_seconds"]:
                return out | {"reason": "too_short"}
        # Outside the lock, so that several devices can be compared at once
        voice = self._print(model, speech[:MAX_SPEECH])
        ranked = sorted(
            ((float(voice @ center), name) for name, center in centers.items()),
            reverse=True,
        )
        score, name = ranked[0]
        margin = score - ranked[1][0] if len(ranked) > 1 else None
        out["score"] = round(score, 3)
        out["margin"] = None if margin is None else round(margin, 3)
        if score < self.options["unrecognized_below"]:
            return out | {"result": "unrecognized", "reason": "low_score"}
        if score < self.options["threshold"]:
            return out | {"reason": "low_score"}
        if margin is not None and margin < self.options["margin"]:
            return out | {"reason": "ambiguous"}
        return out | {"result": "recognized", "name": name}

    def export(self) -> str:
        """Return the voice prints, to compare other rules with recordings."""
        with self.lock:
            return json.dumps(self.people, ensure_ascii=False)

    def quality(self) -> dict:
        """Score each stored sample against its own and the other voices."""
        report: dict = {}
        with self.lock:
            for model in self.extractors:
                rows = []
                for name, samples in self.people.items():
                    own = [s["prints"][model] for s in samples]
                    for index, sample in enumerate(samples):
                        rest = own[:index] + own[index + 1 :]
                        voice = np.array(sample["prints"][model], dtype=np.float32)
                        others = [
                            float(voice @ self._center([s["prints"][model] for s in o]))
                            for other, o in self.people.items()
                            if other != name and o
                        ]
                        rows.append(
                            {
                                "person": name,
                                "seconds": sample["seconds"],
                                "own": round(float(voice @ self._center(rest)), 3)
                                if rest
                                else None,
                                "best_other": round(max(others), 3) if others else None,
                            }
                        )
                report[model] = rows
        return report


class Recordings:
    """Audio for measurements, only for names that start with the prefix.

    Enrolling such a name keeps the audio instead of a voice print. It never
    takes part in the comparison and goes away by itself after some days.
    """

    def __init__(self, data: Path, prefix: str) -> None:
        self.folder = data / "recordings"
        self.prefix = (prefix or "").strip()
        self.lock = threading.Lock()

    def wanted(self, name: str) -> bool:
        return bool(self.prefix) and name.startswith(self.prefix)

    def _files(self) -> list[Path]:
        return sorted(self.folder.glob("*/*.wav"))

    def counts(self) -> dict[str, int]:
        with self.lock:
            found: dict[str, int] = {}
            for file in self._files():
                name = unquote(file.parent.name)
                found[name] = found.get(name, 0) + 1
            return found

    def add(self, name: str, audio: np.ndarray, raw: bytes) -> dict:
        seconds = round(len(keep_speech(audio)) / SAMPLE_RATE, 2)
        folder = self.folder / quote(name, safe=" ")
        with self.lock:
            count = len(list(folder.glob("*.wav")))
            accepted = seconds >= 0.3 and count < RECORDINGS_PER_NAME
            if accepted:
                folder.mkdir(mode=0o700, parents=True, exist_ok=True)
                stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%f")
                with wave.open(str(folder / f"{stamp}.wav"), "wb") as file:
                    file.setparams((1, 2, SAMPLE_RATE, 0, "NONE", ""))
                    file.writeframes(raw)
                count += 1
        return {"accepted": accepted, "speech_seconds": seconds, "count": count}

    def remove(self, name: str | None = None) -> bool:
        """Delete the recordings of one name, or all of them."""
        target = self.folder / quote(name, safe=" ") if name else self.folder
        with self.lock:
            if name in (".", "..") or not target.is_dir():
                return False
            shutil.rmtree(target)
            return True

    def expire(self) -> None:
        """Delete what is too old."""
        limit = time.time() - RECORDING_DAYS * 86400
        with self.lock:
            for file in self._files():
                if file.stat().st_mtime < limit:
                    file.unlink()

    def expire_forever(self) -> None:
        while True:
            self.expire()
            time.sleep(3600)

    def archive(self, voices: Voices | None = None) -> bytes:
        """Return all recordings, and the voice prints to compare them with."""
        out = io.BytesIO()
        with self.lock, zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
            for file in self._files():
                archive.write(file, f"{unquote(file.parent.name)}/{file.name}")
            if voices and self.prefix:
                archive.writestr("voices.json", voices.export())
        return out.getvalue()

    def check(self, voices: Voices) -> bytes:
        """Compare all recordings with the live settings, and take the time."""
        rows = []
        with self.lock:
            sounds = [
                (f"{unquote(file.parent.name)}/{file.name}", file.read_bytes())
                for file in self._files()
            ]
        for name, data in sounds:
            with wave.open(io.BytesIO(data)) as sound:
                raw = sound.readframes(sound.getnframes())
            begin = time.monotonic()
            found = voices.identify(np.frombuffer(raw, "<i2").astype(np.float32) / 32768)
            took = round((time.monotonic() - begin) * 1000)
            rows.append({"file": name, "ms": took, **found})
        return json.dumps(rows, ensure_ascii=False).encode()


PAGE = """<!doctype html><meta charset="utf-8">
<meta name="viewport" content="width=device-width"><title>Speaker ID</title>
<style>body{{font:16px system-ui;margin:2em;color-scheme:light dark}}</style>
<h1>Recordings for measurements</h1><p>{state}</p><ul>{rows}</ul>
<p>Deleted by itself after {days} days.</p>
<p><a href="recordings.zip" download>Download</a> · <a href="results.json">Compare with the current settings</a></p>
<form method="post" action="delete"
 onsubmit="return confirm('Delete all recordings?')"><button>Delete all</button></form>
"""


def make_page_handler(
    recordings: Recordings,
    allowed: str = INGRESS_FROM,
    voices: Voices | None = None,
) -> type[BaseHTTPRequestHandler]:
    """Build the handler of the page, reachable through Home Assistant only."""

    class Page(BaseHTTPRequestHandler):
        timeout = 60

        def log_message(self, *args) -> None:
            """Keep names and requests out of the log."""

        def _send(self, status: int, kind: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _route(self) -> None:
            if self.client_address[0] != allowed:
                self._send(403, "text/plain", b"Open this page in Home Assistant")
                return
            match (self.command, self.path.split("?")[0].strip("/")):
                case ("GET", "recordings.zip"):
                    self._send(200, "application/zip", recordings.archive(voices))
                case ("GET", "results.json") if voices:
                    self._send(200, "application/json", recordings.check(voices))
                case ("POST", "delete"):
                    recordings.remove()
                    self.send_response(303)
                    self.send_header("Location", "./")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                case ("GET", ""):
                    rows = "".join(
                        f"<li>{html.escape(name)}: {count}</li>"
                        for name, count in recordings.counts().items()
                    )
                    state = (
                        f"Names that start with {html.escape(recordings.prefix)!r}"
                        " are recorded, not enrolled."
                        if recordings.prefix
                        else "The recording mode is off."
                    )
                    page = PAGE.format(state=state, rows=rows, days=RECORDING_DAYS)
                    self._send(200, "text/html; charset=utf-8", page.encode())
                case _:
                    self._send(404, "text/plain", b"Not found")

        do_GET = do_POST = _route

    return Page


def make_handler(
    voices: Voices, key: str, recordings: Recordings | None = None
) -> type[BaseHTTPRequestHandler]:
    """Build the request handler."""

    def counts() -> dict[str, int]:
        return voices.counts() | (recordings.counts() if recordings else {})

    def remove(name: str) -> bool:
        if recordings and name in recordings.counts():
            return recordings.remove(name)
        return voices.remove(name)

    class Handler(BaseHTTPRequestHandler):
        timeout = 15

        def log_message(self, *args) -> None:
            """Keep names and requests out of the log."""

        def _send(self, status: int, data: dict) -> None:
            body = json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _route(self) -> None:
            given = self.headers.get("Authorization", "").encode()
            if not hmac.compare_digest(given, f"Bearer {key}".encode()):
                self._send(401, {"error": "unauthorized"})
                return
            parts = [unquote(p) for p in self.path.split("/") if p]
            match (self.command, parts):
                case ("GET", ["persons"]):
                    self._send(200, {"persons": counts()})
                case ("GET", ["quality"]):
                    self._send(200, voices.quality())
                case ("POST", ["identify"]):
                    if (audio := self._audio()) is not None:
                        self._send(200, voices.identify(audio))
                case ("POST", ["persons", name, "samples"]) if 0 < len(name) <= 50:
                    if (audio := self._audio()) is not None:
                        if recordings and recordings.wanted(name):
                            self._send(200, recordings.add(name, audio, self.raw))
                        else:
                            self._send(200, voices.add(name, audio))
                case ("POST", ["persons", old, "rename", new]) if 0 < len(new) <= 50:
                    self._send(200, {"result": voices.rename(old, new)})
                case ("DELETE", ["persons", name]):
                    self._send(200, {"removed": remove(name)})
                case _:
                    self._send(404, {"error": "not_found"})

        def _audio(self) -> np.ndarray | None:
            try:
                length = int(self.headers.get("Content-Length", ""))
            except ValueError:
                length = 0
            if not 0 < length <= MAX_BODY or length % 2:
                self.close_connection = True
                self._send(400, {"error": "bad_audio"})
                return None
            self.raw = self.rfile.read(length)
            return np.frombuffer(self.raw, dtype="<i2").astype(np.float32) / 32768

        do_GET = do_POST = do_DELETE = _route

    return Handler


def announce(key: str) -> None:
    """Hand address and key to Home Assistant, through the Supervisor only."""
    token = os.environ.get("SUPERVISOR_TOKEN")
    if not token:
        return
    body = json.dumps(
        {
            "service": DISCOVERY,
            "config": {"host": socket.gethostname(), "port": PORT, "api_key": key},
        }
    ).encode()
    for _ in range(20):
        request = urllib.request.Request(
            "http://supervisor/discovery",
            data=body,
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=10):
                print("Home Assistant informed")
                return
        except OSError as err:
            print(f"Home Assistant not informed yet: {err}")
            time.sleep(15)


def main() -> None:
    """Start the service."""
    data = Path(os.environ.get("DATA_DIR", "/data"))
    options_file = data / "options.json"
    options = json.loads(options_file.read_text()) if options_file.exists() else {}
    key_file = data / "api_key"
    if not key_file.exists():
        write_private(key_file, secrets.token_urlsafe(32))
    key = key_file.read_text().strip()
    voices = Voices(Path(os.environ.get("MODEL_DIR", "/models")), data, options)
    recordings = Recordings(data, voices.options["recording_prefix"])
    host = os.environ.get("BIND", "0.0.0.0")
    server = ThreadingHTTPServer((host, PORT), make_handler(voices, key, recordings))
    page = ThreadingHTTPServer(
        (host, INGRESS_PORT),
        make_page_handler(
            recordings, os.environ.get("INGRESS_FROM", INGRESS_FROM), voices
        ),
    )
    threading.Thread(target=page.serve_forever, daemon=True).start()
    threading.Thread(target=recordings.expire_forever, daemon=True).start()
    threading.Thread(target=announce, args=(key,), daemon=True).start()
    print(f"Ready, model {voices.options['model']}, {len(voices.people)} voices")
    server.serve_forever()


if __name__ == "__main__":
    main()
