#!/usr/bin/env python3
"""Fetch the verified, prebuilt Japanese ReazonSpeech WASM release (no training)."""
import argparse
import hashlib
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

VERSION = "1.12.35"
ARCHIVE = f"sherpa-onnx-wasm-simd-{VERSION}-vad-asr-ja-zipformer_reazonspeech.tar.bz2"
URL = f"https://github.com/k2-fsa/sherpa-onnx/releases/download/v{VERSION}/{ARCHIVE}"
SHA256 = "520364c1e6f50b783e9d5ebec584acc909d6d7c525f21540877a1fd613902f3b"
REQUIRED = {
    "sherpa-onnx-asr.js", "sherpa-onnx-vad.js",
    "sherpa-onnx-wasm-main-vad-asr.js",
    "sherpa-onnx-wasm-main-vad-asr.wasm",
    "sherpa-onnx-wasm-main-vad-asr.data",
}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("vendor/reazonspeech"))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / ARCHIVE
        subprocess.run(["curl", "--fail", "--location", "--retry", "3",
                        "--connect-timeout", "30", "--max-time", "600",
                        "--output", str(archive), URL], check=True)
        with archive.open("rb") as f:
            actual = hashlib.file_digest(f, "sha256").hexdigest()
        if actual != SHA256:
            raise RuntimeError("ReazonSpeech archive SHA256 mismatch")
        staging = Path(tmp) / "assets"
        staging.mkdir()
        found = set()
        with tarfile.open(archive, "r:bz2") as tf:
            for item in tf:
                name = Path(item.name).name
                if name not in REQUIRED or not item.isfile():
                    continue
                if name in found:
                    raise RuntimeError(f"Duplicate asset: {name}")
                with tf.extractfile(item) as src, (staging / name).open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                found.add(name)
        if found != REQUIRED:
            raise RuntimeError(f"Missing release assets: {sorted(REQUIRED - found)}")
        args.output.mkdir(parents=True, exist_ok=True)
        for name in sorted(found):
            shutil.copyfile(staging / name, args.output / name)
        print("ReazonSpeech ready:", args.output)

if __name__ == "__main__":
    main()
