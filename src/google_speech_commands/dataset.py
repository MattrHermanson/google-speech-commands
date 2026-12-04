import math
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as taF
import torchaudio.transforms as T
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import fftconvolve, resample_poly
from torch.utils.data import Dataset
from tqdm import tqdm


class AudioClipDataset(Dataset):
    def __init__(
        self,
        data_path: str,
        labels_path: str,
        aug_config: AugmentorConfig | None = None,
        data_multiplier: float = 1.0,
        n_mels: int = 80,
    ):

        # constants
        sr = 16000
        window_size = 400  # 25ms
        hop_size = 160  # 10ms
        n_fft = 512

        raw_data = np.loadtxt(data_path, dtype=np.float32, delimiter=" ")
        labels = np.loadtxt(labels_path, dtype=np.int64, delimiter=" ")

        if data_multiplier > 1.0:
            num_duplicates = int(data_multiplier)
            raw_data = np.concatenate([raw_data] * num_duplicates, axis=0)
            labels = np.concatenate([labels] * num_duplicates, axis=0)

        if aug_config is not None:
            augmentor = WaveAugmentor(aug_config.seed, aug_config, sr)
            raw_data = augmentor(raw_data)

        # slice frames
        frames = sliding_window_view(raw_data, window_shape=window_size, axis=-1)[:, ::hop_size, :]
        frames_tensor = torch.from_numpy(frames.copy())

        # apply periodic Hann window
        window_fn = torch.hann_window(window_size, periodic=True)
        windowed_frames = frames_tensor * window_fn
        fft_frames = torch.fft.rfft(windowed_frames, n=n_fft, dim=-1)
        power_spec = fft_frames.abs().pow(2)

        # to mel scale
        mel_transform = T.MelScale(
            n_mels=n_mels,
            sample_rate=sr,
            n_stft=n_fft // 2 + 1,
        )
        mel_spec = mel_transform(power_spec.transpose(-1, -2))

        # convert to log-mel
        log_mel_spec = T.AmplitudeToDB(stype="power")(mel_spec)

        # per-clip standardization
        mean = log_mel_spec.mean(dim=(1, 2), keepdim=True)
        std = log_mel_spec.std(dim=(1, 2), keepdim=True)
        log_mel_spec = (log_mel_spec - mean) / (std + 1e-5)

        self.data = log_mel_spec.to(torch.float32)
        self.labels = torch.from_numpy(labels)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        x = self.data[idx]
        y = self.labels[idx]

        return x, y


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

    reverb_path: str | None = None  # path to noise file or dir of files
    reverb_drr_db: tuple[float, float] = (0.0, 15.0)  # direct to reverberant ratio in dB [lo, hi]

    stretch_range: float = 0.0  # max change in duration in milliseconds

    show_progress: bool = True  # show a tqdm progress bar while augmenting

    def __post_init__(self) -> None:
        for name in ("pitch_prob", "noise_prob", "time_prob", "reverb_prob", "stretch_prob"):
            p = getattr(self, name)
            if not 0.0 <= p <= 1.0:
                raise ValueError(f"{name} is a probability and must be in [0, 1], got {p}")

        for name in ("noise_snr_db", "reverb_drr_db"):
            lo, hi = getattr(self, name)
            if lo > hi:
                raise ValueError(f"{name} must be (low, high) with low <= high, got {(lo, hi)}")


def _rms(x: np.ndarray) -> float:
    """Compute the root mean square of the waveform."""
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


class WaveAugmentor:
    DIRECT_WINDOW_MS = 2.5
    PITCH_STEPS_PER_SEMITONE = 4

    def __init__(
        self,
        seed: int | None,
        config: AugmentorConfig,
        sample_rate: int = 16000,
    ):
        resolved_seed = random.SystemRandom().getrandbits(64) if seed is None else seed

        self.seed: int = resolved_seed
        self.rand = random.Random(self.seed)
        self.config = config
        self.sr = sample_rate

        self._noise_samples: list[np.ndarray] = []
        self._reverb_samples: list[np.ndarray] = []

        if config.noise_path is not None:
            self._load_audio_samples(config.noise_path, self._noise_samples)
        if config.reverb_path is not None:
            self._load_audio_samples(config.reverb_path, self._reverb_samples)

    def _load_one(self, path: Path) -> np.ndarray:
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)  # [time, channels]
        mono = data.mean(axis=1)
        if sr != self.sr:
            g = math.gcd(sr, self.sr)
            mono = resample_poly(mono, self.sr // g, sr // g).astype(np.float32)
        if mono.size == 0:
            raise ValueError(f"Empty audio file: {path}")
        return np.ascontiguousarray(mono)

    def _load_audio_samples(self, sample_path: str, samples_list: list) -> None:
        path = Path(sample_path)
        if path.is_file():
            samples_list.append(self._load_one(path))
        elif path.is_dir():
            files = sorted(path.glob("*.wav"))
            if not files:
                raise ValueError(f"No .wav files found in directory: {path}")
            for audio_file in files:
                samples_list.append(self._load_one(audio_file))
        else:
            raise ValueError(f"Path not found: {path}")

    def _fit_length(self, a: np.ndarray, n: int) -> np.ndarray:
        if len(a) < n:
            a = np.tile(a, int(math.ceil(n / len(a))))
        start = self.rand.randint(0, len(a) - n)  # randint is inclusive on both ends
        return a[start : start + n]

    @staticmethod
    def _fix_length(x: np.ndarray, n: int) -> np.ndarray:
        """Crop or zero-pad to n samples."""
        if len(x) >= n:
            return x[:n]
        return np.pad(x, (0, n - len(x)), mode="constant")

    def _shift_pitch(self, x: np.ndarray) -> np.ndarray:
        if self.config.pitch_range <= 0:
            return x

        max_steps = int(self.config.pitch_range * self.PITCH_STEPS_PER_SEMITONE)
        n_steps = self.rand.randint(-max_steps, max_steps)  # inclusive on both ends
        if n_steps == 0:
            return x

        waveform = torch.from_numpy(np.ascontiguousarray(x)).unsqueeze(0)
        shifted = taF.pitch_shift(
            waveform,
            self.sr,
            n_steps,
            bins_per_octave=12 * self.PITCH_STEPS_PER_SEMITONE,
        )
        return self._fix_length(shifted.squeeze(0).numpy(), len(x))

    def _add_noise(self, x: np.ndarray) -> np.ndarray:
        if self.config.noise_prob <= 0:
            return x

        sig_rms = _rms(x)
        if sig_rms < 1e-6:  # check for silent clips
            return x

        noise = self._fit_length(self.rand.choice(self._noise_samples), len(x))

        noise = noise - noise.mean()
        noise_rms = _rms(noise)
        if noise_rms < 1e-6:  # silent noise clip
            return x

        snr_db = self.rand.uniform(*self.config.noise_snr_db)
        target_noise_rms = sig_rms / (10.0 ** (snr_db / 20.0))
        return x + noise * (target_noise_rms / noise_rms)

    def _time_shift(self, x: np.ndarray) -> np.ndarray:
        if self.config.time_range <= 0:
            return x

        max_shift = int(self.config.time_range * self.sr / 1000)
        shift = self.rand.randint(-max_shift, max_shift)

        if shift == 0 or abs(shift) >= len(x):
            return x

        if shift > 0:
            return np.pad(x[:-shift], (shift, 0), mode="constant")  # delay
        else:
            return np.pad(x[-shift:], (0, -shift), mode="constant")  # advance

    def _set_drr(self, ir: np.ndarray, drr_db: float) -> np.ndarray | None:
        """Rescale the reverberant tail of ir so that its DRR equals drr_db."""
        peak = int(np.argmax(np.abs(ir)))
        ir = ir[peak:]  # align direct path with t=0 so the dry signal is not delayed
        split = max(1, int(self.DIRECT_WINDOW_MS * self.sr / 1000))

        direct, tail = ir[:split].astype(np.float64), ir[split:].astype(np.float64)
        e_direct = float(np.sum(direct**2))
        e_tail = float(np.sum(tail**2))
        if e_direct < _EPS or e_tail < _EPS:
            return None

        # normalise the direct path, then scale the tail
        direct = direct / math.sqrt(e_direct)
        tail = tail * math.sqrt(10.0 ** (-drr_db / 10.0) / e_tail)
        return np.concatenate([direct, tail]).astype(np.float32)

    def _add_reverb(self, x: np.ndarray) -> np.ndarray:
        if self.config.reverb_prob <= 0:
            return x

        sig_rms = _rms(x)
        if sig_rms < 1e-6:
            return x

        ir = self.rand.choice(self._reverb_samples)

        drr_db = self.rand.uniform(*self.config.reverb_drr_db)
        ir = self._set_drr(ir, drr_db)
        if ir is None:
            return x

        y = fftconvolve(x, ir, mode="full")[: len(x)].astype(np.float32)
        return y * (sig_rms / max(_rms(y), _EPS))

    def _time_stretch(self, x: np.ndarray) -> np.ndarray:
        if self.config.stretch_range <= 0:
            return x

        n = len(x)
        delta = int(self.rand.uniform(-1.0, 1.0) * self.config.stretch_range * self.sr / 1000)
        new_n = n + delta
        if new_n < 1024 or abs(delta) < 1:
            return x
        rate = n / new_n

        n_fft, hop = 512, 128
        window = torch.hann_window(n_fft)
        wav = torch.from_numpy(np.ascontiguousarray(x))
        spec = torch.stft(wav, n_fft, hop_length=hop, window=window, return_complex=True)
        phase_advance = torch.linspace(0, math.pi * hop, spec.shape[-2])[..., None]
        stretched = taF.phase_vocoder(spec, rate, phase_advance)
        y = torch.istft(stretched, n_fft, hop_length=hop, window=window, length=new_n)
        return self._fix_length(y.numpy(), n)

    def __call__(self, x: np.ndarray) -> np.ndarray:

        squeeze = x.ndim == 1
        in_dtype = x.dtype
        if squeeze:
            x = x.reshape(1, -1)

        cfg = self.config
        out = []
        for clip in tqdm(
            x,
            desc="Augmenting",
            unit="clip",
            disable=squeeze or not cfg.show_progress,
        ):
            y = clip.astype(np.float32, copy=True)

            if self.rand.random() < cfg.pitch_prob:
                y = self._shift_pitch(y)

            if self.rand.random() < cfg.stretch_prob:
                y = self._time_stretch(y)

            if self.rand.random() < cfg.time_prob:
                y = self._time_shift(y)

            if cfg.reverb_path is not None and self.rand.random() < cfg.reverb_prob:
                y = self._add_reverb(y)

            if cfg.noise_path is not None and self.rand.random() < cfg.noise_prob:
                y = self._add_noise(y)

            peak = float(np.max(np.abs(y))) if y.size else 0.0
            if peak > 1.0:
                y = y / peak

            out.append(y)

        result = np.stack(out, axis=0).astype(in_dtype, copy=False)
        return result[0] if squeeze else result
