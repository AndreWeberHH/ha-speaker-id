"""Download the speaker models at build time and verify their checksums."""

import hashlib
from pathlib import Path
import sys
import urllib.request

BASE = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
    "speaker-recongition-models/"
)
MODELS = {
    "campplus.onnx": (
        "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx",
        "53cab20ba8f2eb2f6e2d89ecc18e88ef3222169b61b4419cbc13666744a4574b",
    ),
    "resnet34.onnx": (
        "wespeaker_en_voxceleb_resnet34_LM.onnx",
        "ce2c5db3fb2c438f1d58de35577c951bc27ea0d41ef74968de4a480a1a59e39b",
    ),
}

target = Path(sys.argv[1])
target.mkdir(parents=True, exist_ok=True)
for name, (source, checksum) in MODELS.items():
    with urllib.request.urlopen(BASE + source, timeout=120) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != checksum:
        sys.exit(f"Checksum mismatch: {source}")
    (target / name).write_bytes(data)
    print(f"{name}: {len(data)} bytes, checksum ok")
