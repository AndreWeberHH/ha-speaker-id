"""Local voice comparison service.

Takes raw audio (16 kHz, 16 bit, mono), returns who it sounds like. Only the
numeric voice prints are stored, never the audio.
"""

import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import secrets
import socket
import threading
import time
from urllib.parse import unquote
import urllib.request

import numpy as np
import sherpa_onnx

SAMPLE_RATE = 16000
MAX_BODY = SAMPLE_RATE * 2 * 40
FRAME = SAMPLE_RATE // 50
MIN_SAMPLES = 3
PORT = 8099
DISCOVERY = "voice_speaker_id"

DEFAULTS = {
    "model": "campplus",
    "threshold": 0.6,
    "unrecognized_below": 0.25,
    "margin": 0.1,
    "min_speech_seconds": 1.0,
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
            voice = self._print(model, speech)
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


def make_handler(voices: Voices, key: str) -> type[BaseHTTPRequestHandler]:
    """Build the request handler."""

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
                    self._send(200, {"persons": voices.counts()})
                case ("GET", ["quality"]):
                    self._send(200, voices.quality())
                case ("POST", ["identify"]):
                    if (audio := self._audio()) is not None:
                        self._send(200, voices.identify(audio))
                case ("POST", ["persons", name, "samples"]) if 0 < len(name) <= 50:
                    if (audio := self._audio()) is not None:
                        self._send(200, voices.add(name, audio))
                case ("POST", ["persons", old, "rename", new]) if 0 < len(new) <= 50:
                    self._send(200, {"result": voices.rename(old, new)})
                case ("DELETE", ["persons", name]):
                    self._send(200, {"removed": voices.remove(name)})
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
            raw = self.rfile.read(length)
            return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768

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
    host = os.environ.get("BIND", "0.0.0.0")
    server = ThreadingHTTPServer((host, PORT), make_handler(voices, key))
    threading.Thread(target=announce, args=(key,), daemon=True).start()
    print(f"Ready, model {voices.options['model']}, {len(voices.people)} voices")
    server.serve_forever()


if __name__ == "__main__":
    main()
