from __future__ import annotations

import math
import os
import random
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as taF
import torchaudio.transforms as T
from scipy.signal import fftconvolve, resample_poly
from torch.utils.data import Dataset
from tqdm import tqdm

SAMPLE_RATE = 16000
WINDOW_SIZE = 400  # 25ms
HOP_SIZE = 160  # 10ms
N_FFT = 512

_EPS = 1e-10


@dataclass
class AugmentorConfig:
    seed: int | None = None
    pitch_prob: float = 0.0
    noise_prob: float = 0.0
    time_prob: float = 0.0
    reverb_prob: float = 0.0
    stretch_prob: float = 0.0

    pitch_range: float = 0.0  # max shift in +/-semitones

    noise_path: str | None = None  # path to noise file or dir of files
    noise_snr_db: tuple[float, float] = (10.0, 30.0)  # signal to noise ratio in dB [lo, hi]

    time_range: float = 0.0  # max shift in +/-milliseconds

    reverb_path: str | None = None  # path to impulse response file or dir of files
    reverb_drr_db: tuple[float, float] = (0.0, 15.0)  # direct to reverberant ratio in dB [lo, hi]

    stretch_range: float = 0.0  # max change in duration in milliseconds

    show_progress: bool = True  # show a tqdm progress bar while augmenting
    num_workers: int = 0  # 0 or 1: in-process, N > 1: N worker processes, -1: all CPUs

    def __post_init__(self) -> None:
        for name in ("pitch_prob", "noise_prob", "time_prob", "reverb_prob", "stretch_prob"):
            p = getattr(self, name)
            if not 0.0 <= p <= 1.0:
                raise ValueError(f"{name} is a probability and must be in [0, 1], got {p}")

        for name in ("noise_snr_db", "reverb_drr_db"):
            lo, hi = getattr(self, name)
            if lo > hi:
                raise ValueError(f"{name} must be (low, high) with low <= high, got {(lo, hi)}")

        if self.num_workers < -1:
            raise ValueError(f"num_workers must be >= -1, got {self.num_workers}")


def _rms(x: np.ndarray) -> float:
    """Compute the root mean square of the waveform."""
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


@lru_cache(maxsize=None)
def _pitch_fraction(n_steps: int, bins_per_octave: int) -> tuple[Fraction, Fraction]:
    """Return (pitch_rate, resample_ratio) for a pitch shift of `n_steps` bins."""
    pitch_rate = 2.0 ** (-n_steps / bins_per_octave)
    return pitch_rate, Fraction(pitch_rate).limit_denominator(256)


class WaveAugmentor:
    DIRECT_WINDOW_MS = 2.5
    PITCH_STEPS_PER_SEMITONE = 4

    # phase vocoder settings
    _VOC_NFFT = 512
    _VOC_HOP = 128

    def __init__(
        self,
        seed: int | None,
        config: AugmentorConfig,
        sample_rate: int = SAMPLE_RATE,
    ):
        resolved_seed = random.SystemRandom().getrandbits(64) if seed is None else seed

        self.seed: int = resolved_seed
        self.config = config
        self.sr = sample_rate

        self._noise_samples: list[np.ndarray] = []
        # (unit-energy direct path, unit-energy tail) per impulse response
        self._reverb_irs: list[tuple[np.ndarray, np.ndarray]] = []

        if config.noise_path is not None:
            self._load_noise(config.noise_path)
        if config.reverb_path is not None:
            self._load_reverb(config.reverb_path)

        # built once, reused for every clip
        self._stft_window = torch.hann_window(self._VOC_NFFT)
        self._phase_advance = torch.linspace(0, math.pi * self._VOC_HOP, self._VOC_NFFT // 2 + 1)[
            ..., None
        ]

    def _load_one(self, path: Path) -> np.ndarray:
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)  # [time, channels]
        mono = data.mean(axis=1)
        if sr != self.sr:
            g = math.gcd(sr, self.sr)
            mono = resample_poly(mono, self.sr // g, sr // g).astype(np.float32)
        if mono.size == 0:
            raise ValueError(f"Empty audio file: {path}")
        return np.ascontiguousarray(mono)

    def _load_audio_files(self, sample_path: str) -> list[np.ndarray]:
        path = Path(sample_path)
        if path.is_file():
            return [self._load_one(path)]
        if path.is_dir():
            files = sorted(path.glob("*.wav"))
            if not files:
                raise ValueError(f"No .wav files found in directory: {path}")
            return [self._load_one(f) for f in files]
        raise ValueError(f"Path not found: {path}")

    def _load_noise(self, sample_path: str) -> None:
        for noise in self._load_audio_files(sample_path):
            noise = noise - noise.mean()
            if _rms(noise) >= 1e-6:
                self._noise_samples.append(noise.astype(np.float32, copy=False))
        if not self._noise_samples:
            raise ValueError(f"All noise clips in {sample_path} are silent")

    def _load_reverb(self, sample_path: str) -> None:
        for ir in self._load_audio_files(sample_path):
            prepared = self._prepare_ir(ir)
            if prepared is not None:
                self._reverb_irs.append(prepared)
        if not self._reverb_irs:
            raise ValueError(f"No usable impulse responses in {sample_path}")

    def _prepare_ir(self, ir: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        peak = int(np.argmax(np.abs(ir)))
        ir = ir[peak:]  # align direct path with t=0 so the dry signal is not delayed
        split = max(1, int(self.DIRECT_WINDOW_MS * self.sr / 1000))

        direct, tail = ir[:split].astype(np.float64), ir[split:].astype(np.float64)
        e_direct = float(np.sum(direct**2))
        e_tail = float(np.sum(tail**2))
        if e_direct < _EPS or e_tail < _EPS:
            return None

        return (
            (direct / math.sqrt(e_direct)).astype(np.float32),
            (tail / math.sqrt(e_tail)).astype(np.float32),
        )

    @staticmethod
    def _fit_length(a: np.ndarray, n: int, rng: random.Random) -> np.ndarray:
        if len(a) < n:
            a = np.tile(a, int(math.ceil(n / len(a))))
        start = rng.randint(0, len(a) - n)  # randint is inclusive on both ends
        return a[start : start + n]

    @staticmethod
    def _fix_length(x: np.ndarray, n: int) -> np.ndarray:
        if len(x) >= n:
            return x[:n]
        return np.pad(x, (0, n - len(x)), mode="constant")

    def _sample_pitch_steps(self, rng: random.Random) -> int:
        if self.config.pitch_range <= 0:
            return 0
        max_steps = int(self.config.pitch_range * self.PITCH_STEPS_PER_SEMITONE)
        return rng.randint(-max_steps, max_steps)  # inclusive on both ends

    def _sample_stretch_delta(self, rng: random.Random, n: int) -> int:
        if self.config.stretch_range <= 0:
            return 0
        delta = int(rng.uniform(-1.0, 1.0) * self.config.stretch_range * self.sr / 1000)
        if n + delta < 1024 or abs(delta) < 1:
            return 0
        return delta

    def _pitch_and_stretch(self, x: np.ndarray, n_steps: int, delta: int) -> np.ndarray:
        n = len(x)
        if n <= self._VOC_NFFT:
            return x

        rate = 1.0  # phase vocoder rate (> 1 = shorter)
        resample = None
        if n_steps != 0:
            pitch_rate, ratio = _pitch_fraction(n_steps, 12 * self.PITCH_STEPS_PER_SEMITONE)
            rate *= pitch_rate
            resample = ratio
        if delta != 0:
            rate *= n / (n + delta)

        wav = torch.from_numpy(np.ascontiguousarray(x))
        spec = torch.stft(
            wav,
            self._VOC_NFFT,
            hop_length=self._VOC_HOP,
            window=self._stft_window,
            return_complex=True,
        )
        spec = taF.phase_vocoder(spec, rate, self._phase_advance)
        y = torch.istft(
            spec,
            self._VOC_NFFT,
            hop_length=self._VOC_HOP,
            window=self._stft_window,
            length=int(round(n / rate)),
        ).numpy()

        if resample is not None:
            y = resample_poly(y, resample.numerator, resample.denominator).astype(np.float32)
        return self._fix_length(y, n)

    def _add_noise(self, x: np.ndarray, rng: random.Random) -> np.ndarray:
        sig_rms = _rms(x)
        if sig_rms < 1e-6:  # check for silent clips
            return x

        noise = self._fit_length(rng.choice(self._noise_samples), len(x), rng)
        noise_rms = _rms(noise)
        if noise_rms < 1e-6:  # silent crop
            return x

        snr_db = rng.uniform(*self.config.noise_snr_db)
        target_noise_rms = sig_rms / (10.0 ** (snr_db / 20.0))
        return x + noise * (target_noise_rms / noise_rms)

    def _time_shift(self, x: np.ndarray, rng: random.Random) -> np.ndarray:
        if self.config.time_range <= 0:
            return x

        max_shift = int(self.config.time_range * self.sr / 1000)
        shift = rng.randint(-max_shift, max_shift)

        if shift == 0 or abs(shift) >= len(x):
            return x

        if shift > 0:
            return np.pad(x[:-shift], (shift, 0), mode="constant")  # delay
        else:
            return np.pad(x[-shift:], (0, -shift), mode="constant")  # advance

    def _add_reverb(self, x: np.ndarray, rng: random.Random) -> np.ndarray:
        sig_rms = _rms(x)
        if sig_rms < 1e-6:
            return x

        direct, tail = rng.choice(self._reverb_irs)
        drr_db = rng.uniform(*self.config.reverb_drr_db)

        # direct path has unit energy, tail is scaled
        tail_gain = np.float32(math.sqrt(10.0 ** (-drr_db / 10.0)))
        ir = np.concatenate([direct, tail * tail_gain])[: len(x)]

        y = fftconvolve(x, ir, mode="full")[: len(x)].astype(np.float32)
        return y * (sig_rms / max(_rms(y), _EPS))

    def augment_clip(self, clip: np.ndarray, index: int) -> np.ndarray:
        cfg = self.config
        rng = random.Random(f"{self.seed}:{index}")
        y = clip.astype(np.float32, copy=True)

        n_steps = self._sample_pitch_steps(rng) if rng.random() < cfg.pitch_prob else 0
        delta = self._sample_stretch_delta(rng, len(y)) if rng.random() < cfg.stretch_prob else 0
        if n_steps != 0 or delta != 0:
            y = self._pitch_and_stretch(y, n_steps, delta)

        if rng.random() < cfg.time_prob:
            y = self._time_shift(y, rng)

        if cfg.reverb_path is not None and rng.random() < cfg.reverb_prob:
            y = self._add_reverb(y, rng)

        if cfg.noise_path is not None and rng.random() < cfg.noise_prob:
            y = self._add_noise(y, rng)

        peak = float(np.max(np.abs(y))) if y.size else 0.0
        if peak > 1.0:
            y = y / peak
        return y

    def augment_array(self, x: np.ndarray, start_index: int = 0) -> np.ndarray:
        out = [self.augment_clip(clip, start_index + i) for i, clip in enumerate(x)]
        return np.stack(out, axis=0).astype(x.dtype, copy=False)

    def __call__(self, x: np.ndarray, start_index: int = 0) -> np.ndarray:
        squeeze = x.ndim == 1
        in_dtype = x.dtype
        if squeeze:
            x = x.reshape(1, -1)

        out = []
        for i, clip in enumerate(
            tqdm(
                x,
                desc="Augmenting",
                unit="clip",
                disable=squeeze or not self.config.show_progress,
            )
        ):
            out.append(self.augment_clip(clip, start_index + i))

        result = np.stack(out, axis=0).astype(in_dtype, copy=False)
        return result[0] if squeeze else result


class LogMelExtractor:
    """Waveforms -> per-clip standardized log-mel [clips, n_mels, frames]."""

    def __init__(self, sr: int = SAMPLE_RATE, n_mels: int = 80):
        self.window = torch.hann_window(WINDOW_SIZE, periodic=True)
        self.mel = T.MelScale(n_mels=n_mels, sample_rate=sr, n_stft=N_FFT // 2 + 1)
        self.to_db = T.AmplitudeToDB(stype="power")

    @torch.no_grad()
    def __call__(self, waveforms: np.ndarray) -> torch.Tensor:
        x = torch.from_numpy(np.ascontiguousarray(waveforms, dtype=np.float32))

        frames = x.unfold(-1, WINDOW_SIZE, HOP_SIZE)  # [clips, frames, window]
        spec = torch.fft.rfft(frames * self.window, n=N_FFT, dim=-1)
        power = spec.real.pow(2) + spec.imag.pow(2)

        mel = self.mel(power.transpose(-1, -2))  # [clips, n_mels, frames]
        log_mel = self.to_db(mel)

        mean = log_mel.mean(dim=(1, 2), keepdim=True)
        std = log_mel.std(dim=(1, 2), keepdim=True)
        return ((log_mel - mean) / (std + 1e-5)).to(torch.float32)


_WORKER_AUGMENTOR: WaveAugmentor | None = None
_WORKER_EXTRACTOR: LogMelExtractor | None = None


def _init_worker(augmentor: WaveAugmentor | None, extractor: LogMelExtractor) -> None:
    global _WORKER_AUGMENTOR, _WORKER_EXTRACTOR
    torch.set_num_threads(1)  # one thread per process, otherwise workers fight over the cores
    _WORKER_AUGMENTOR = augmentor
    _WORKER_EXTRACTOR = extractor


def _process_chunk(
    raw: np.ndarray,
    start_index: int,
    augmentor: WaveAugmentor | None,
    extractor: LogMelExtractor,
) -> np.ndarray:
    if augmentor is not None:
        raw = augmentor.augment_array(raw, start_index)
    return extractor(raw).numpy()


def _worker_task(raw: np.ndarray, start_index: int) -> np.ndarray:
    assert _WORKER_EXTRACTOR is not None
    return _process_chunk(raw, start_index, _WORKER_AUGMENTOR, _WORKER_EXTRACTOR)


class AudioClipDataset(Dataset):
    def __init__(
        self,
        data_path: str,
        labels_path: str | None = None,
        aug_config: AugmentorConfig | None = None,
        data_multiplier: float = 1.0,
        n_mels: int = 80,
        chunk_size: int = 128,
    ):
        raw_data = np.atleast_2d(np.loadtxt(data_path, dtype=np.float32, delimiter=" "))
        labels = None
        if labels_path is not None:
            labels = np.atleast_1d(np.loadtxt(labels_path, dtype=np.int64, delimiter=" "))

        # data size scaling
        n_src = len(raw_data)
        if data_multiplier > 1.0:
            src_idx = np.arange(int(round(n_src * data_multiplier))) % n_src
        else:
            src_idx = np.arange(n_src)
        if labels is not None:
            labels = np.asarray(labels)[src_idx]

        # create the augmentor
        augmentor = None
        if aug_config is not None:
            augmentor = WaveAugmentor(aug_config.seed, aug_config, SAMPLE_RATE)
        extractor = LogMelExtractor(SAMPLE_RATE, n_mels)

        features = self._build_features(
            raw_data, src_idx, augmentor, extractor, aug_config, chunk_size
        )

        self.data = features
        self.labels = self._labels_to_tensor(labels)

    @staticmethod
    def _labels_to_tensor(labels: np.ndarray | None) -> torch.Tensor | None:
        if labels is None:
            return None
        return torch.from_numpy(np.ascontiguousarray(labels))

    @staticmethod
    def _build_features(
        raw_data: np.ndarray,
        src_idx: np.ndarray,
        augmentor: WaveAugmentor | None,
        extractor: LogMelExtractor,
        aug_config: AugmentorConfig | None,
        chunk_size: int,
    ) -> torch.Tensor:
        total = len(src_idx)
        starts = range(0, total, chunk_size)

        def chunk(s: int) -> np.ndarray:
            return np.ascontiguousarray(raw_data[src_idx[s : s + chunk_size]], dtype=np.float32)

        n_workers = 0
        show = False
        if aug_config is not None:
            n_workers = aug_config.num_workers
            n_workers = (os.cpu_count() or 1) if n_workers == -1 else n_workers
            show = aug_config.show_progress

        results: list[np.ndarray] = []
        with tqdm(
            total=total,
            desc="Augmenting" if augmentor is not None else "Extracting features",
            unit="clip",
            disable=not show and augmentor is not None or augmentor is None and total == 0,
        ) as pbar:
            if n_workers > 1:
                with ProcessPoolExecutor(
                    n_workers, initializer=_init_worker, initargs=(augmentor, extractor)
                ) as pool:
                    # bounded submission so we never queue the whole dataset in memory
                    pending: deque = deque()
                    for s in starts:
                        if len(pending) >= 2 * n_workers:
                            results.append(pending.popleft().result())
                            pbar.update(len(results[-1]))
                        pending.append(pool.submit(_worker_task, chunk(s), s))
                    while pending:
                        results.append(pending.popleft().result())
                        pbar.update(len(results[-1]))
            else:
                for s in starts:
                    results.append(_process_chunk(chunk(s), s, augmentor, extractor))
                    pbar.update(len(results[-1]))

        return torch.from_numpy(np.concatenate(results, axis=0)).to(torch.float32)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        x = self.data[idx]
        if self.labels is None:
            return x
        return x, self.labels[idx]
