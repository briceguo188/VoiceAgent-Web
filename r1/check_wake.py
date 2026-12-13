"""Offline comparison of thresholds using your own positive and negative WAV clips."""
import argparse
import json
import wave
from pathlib import Path

import numpy as np


def prepare(path):
    with wave.open(str(path)) as source:
        if (source.getnchannels(), source.getsampwidth(), source.getframerate()) != (1, 2, 16000):
            raise ValueError("Expected mono PCM16 WAV at 16 kHz")
        if not 0 < source.getnframes() <= 16000 * 30:
            raise ValueError("Use non-empty clips up to 30 seconds each")
        pcm = source.readframes(source.getnframes())
    audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
    # Match FrontEnd.boost; no playback reference is available in an isolated file.
    gain = 1.
    for pos in range(0, len(audio), 640):
        block = audio[pos:pos + 640]
        rms = np.sqrt(np.mean(block * block))
        target = min(2.6, .075 / rms) if .002 < rms < .075 else 1.
        gain += (target - gain) * (.35 if target < gain else .10)
        if gain > 1.02:
            np.clip(block * gain, -1, 1, out=block)
    return np.pad(audio, (0, 12000))


def detected(spot, audio):
    stream = spot.create_stream()
    for pos in range(0, len(audio), 640):
        stream.accept_waveform(16000, audio[pos:pos + 640])
        while spot.is_ready(stream):
            spot.decode_stream(stream)
            if spot.get_result(stream):
                return True
    return False


def main():
    import sherpa_onnx

    parser = argparse.ArgumentParser(description="Count wake hits and false triggers without uploading audio")
    parser.add_argument("--positive", nargs="+", required=True, type=Path, help="One wake phrase per clip")
    parser.add_argument("--negative", nargs="+", required=True, type=Path, help="No wake phrase")
    parser.add_argument("--thresholds", type=float, nargs="+")
    args = parser.parse_args()
    folder = Path(__file__).resolve().parent / "build" / "assets"
    config = json.loads((folder / "wake.json").read_text(encoding="ascii"))
    thresholds = args.thresholds or [config["threshold"]]
    if not all(.05 <= value <= .9 for value in thresholds):
        parser.error("Each threshold must be in [0.05, 0.90]")
    if {p.resolve() for p in args.positive} & {p.resolve() for p in args.negative}:
        parser.error("Use separate positive and negative clips")
    models = {name: str(folder / f"{name}.onnx") for name in ("encoder", "decoder", "joiner")}
    for threshold in thresholds:
        spot = sherpa_onnx.KeywordSpotter(
            **models, tokens=str(folder / "tokens.txt"), keywords_file=str(folder / "keywords.txt"),
            keywords_score=config["score"], keywords_threshold=threshold, num_trailing_blanks=1,
        )
        hits = sum(detected(spot, prepare(path)) for path in args.positive)
        false = sum(detected(spot, prepare(path)) for path in args.negative)
        print(f"threshold={threshold:g} score={config['score']:g} "
              f"hits={hits}/{len(args.positive)} false={false}/{len(args.negative)}")


if __name__ == "__main__":
    main()
