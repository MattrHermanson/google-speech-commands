import argparse
import io
import json
import math
from pathlib import Path

import numpy as np
import torch
from scipy.signal import resample_poly

from google_speech_commands.dataset_optimized import SAMPLE_RATE, AudioClipDataset
from google_speech_commands.main import (
    CONFIG_FILENAME,
    PACKAGED_MODEL_PATH,
    Config,
    build_model,
    get_device,
)

CLIP_SAMPLES = SAMPLE_RATE
PACKAGED_CLASSES_PATH = "./data/classes.txt"


def record(seconds: float = 1.0) -> tuple[np.ndarray, int]:
    import sounddevice as sd

    sr = int(sd.query_devices(kind="input")["default_samplerate"])
    audio = sd.rec(int(seconds * sr), samplerate=sr, channels=1, dtype="float32")
    sd.wait()
    return audio[:, 0], sr


def to_clip(audio: np.ndarray, sr: int) -> np.ndarray:
    g = math.gcd(sr, SAMPLE_RATE)
    audio = resample_poly(audio, SAMPLE_RATE // g, sr // g)  # down-sample to 16 kHz
    pcm = np.clip(np.round(audio * 32768), -32768, 32767).astype(np.int16)  # 16-bit PCM
    pcm = pcm[:CLIP_SAMPLES]
    return np.pad(pcm, (0, CLIP_SAMPLES - len(pcm)))  # pad the end with zeros if short


def load_class_names(path: str | None) -> list[str] | None:
    if path is not None:
        candidates = [Path(path)]
    else:
        candidates = [PACKAGED_CLASSES_PATH, Path("data/classes.txt")]
    for candidate in candidates:
        if candidate.exists():
            lines = candidate.read_text().splitlines()
            return [line.strip() for line in lines if line.strip()]
    if path is not None:
        raise FileNotFoundError(f"Class names file not found: {path}")
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-path",
        default=str(PACKAGED_MODEL_PATH),
        help=f"model weights (default: {PACKAGED_MODEL_PATH})",
    )
    parser.add_argument(
        "--config", default=None, help=f"default: {CONFIG_FILENAME} next to the model"
    )
    parser.add_argument(
        "--class-names",
        default=None,
        help=f"file with one class name per line (default: {PACKAGED_CLASSES_PATH}, then ./data/classes.txt)",
    )
    args = parser.parse_args()

    model_path = Path(args.model_path)
    meta = json.loads(
        (Path(args.config) if args.config else model_path.parent / CONFIG_FILENAME).read_text()
    )
    cfg = Config(**meta["config"])

    device = get_device()
    model = build_model(cfg, meta["input_shape"], device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()

    names = load_class_names(args.class_names)
    if names:
        print("Words I can recognize: " + ", ".join(names))
        if len(names) != cfg.num_classes:
            print(
                f"(warning: {len(names)} names listed but the model has {cfg.num_classes} classes)"
            )
    else:
        print(
            f"The model has {cfg.num_classes} classes (0-{cfg.num_classes - 1}). "
            f"No class names file found; add {PACKAGED_CLASSES_PATH} or pass --class-names."
        )

    while True:
        input("\nPress Enter, then speak for 1 second... ")
        audio, sr = record()
        clip = to_clip(audio, sr)
        print(f"recorded at {sr} Hz -> {len(clip)} samples, peak {np.abs(clip).max()} / 32767")

        x_file = io.StringIO()
        np.savetxt(x_file, clip[None], fmt="%d", delimiter=" ")
        x_file.seek(0)
        features = AudioClipDataset(x_file)[0]  # no labels -> just the features tensor

        with torch.no_grad():
            probs = torch.softmax(model(features.unsqueeze(0).to(device)), dim=1)[0].cpu()
        for p, idx in zip(*probs.topk(3)):
            idx = int(idx)
            print(f"  {names[idx] if names and idx < len(names) else idx}: {p:.1%}")


if __name__ == "__main__":
    main()
