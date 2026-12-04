import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.widgets import Button, RadioButtons
from torch.utils.data import DataLoader, Subset

from google_speech_commands.dataset import AudioClipDataset

TRAIN_PATH = "./data/train.X"
TRAIN_LABEL_PATH = "./data/train.CT"
DEV_PATH = "./data/dev.X"
DEV_LABEL_PATH = "./data/dev.CT"
CLASS_NAME_PATH = "./data/classes.txt"


class RawWaveforms:
    def __init__(self, path: str):
        self.path = path
        self.offsets = []
        pos = 0
        with open(path, "rb") as f:
            for line in f:
                if line.strip():
                    self.offsets.append(pos)
                pos += len(line)
        self._f = open(path, "rb")

    def __len__(self):
        return len(self.offsets)

    def __getitem__(self, i: int) -> np.ndarray:
        self._f.seek(self.offsets[i])
        line = self._f.readline()
        # int16 PCM -> float in [-1, 1]
        return np.array(line.split(), dtype=np.int32).astype(np.float32) / 32768.0


def _unwrap(source):
    return source.dataset if isinstance(source, DataLoader) else source


def _base_index(ds, idx: int):
    while isinstance(ds, Subset):
        idx = int(ds.indices[idx])
        ds = ds.dataset
    return idx


def _get_labels(ds) -> np.ndarray:
    if isinstance(ds, Subset):
        return _get_labels(ds.dataset)[np.asarray(ds.indices)]
    if hasattr(ds, "labels"):
        return torch.as_tensor(ds.labels).numpy()
    return np.array([int(ds[i][1]) for i in range(len(ds))])


def visualize_dataset(
    source,
    waveforms: RawWaveforms,
    class_names: dict | list | None = None,
    hop_size: int = 160,
    sr: int = 16000,
    cmap: str = "magma",
):
    ds = _unwrap(source)
    labels = _get_labels(ds)
    unique = np.unique(labels)

    def name_of(lbl):
        if class_names is None:
            return str(lbl)
        try:
            return f"{lbl}: {class_names[int(lbl)]}"
        except KeyError, IndexError:
            return str(lbl)

    filter_options = ["All"] + [name_of(l) for l in unique]
    option_to_label = {"All": None, **{name_of(l): int(l) for l in unique}}

    state = {"label": None, "indices": np.arange(len(ds)), "pos": 0}

    x0, _ = ds[0]
    n_mels, n_frames = x0.shape[-2:]
    duration = len(waveforms[0]) / sr

    # --- layout ---
    fig = plt.figure(figsize=(11, 6.5))
    ax_wave = fig.add_axes([0.25, 0.62, 0.58, 0.28])
    ax_spec = fig.add_axes([0.25, 0.20, 0.58, 0.36], sharex=ax_wave)
    cax = fig.add_axes([0.85, 0.20, 0.02, 0.36])
    rax = fig.add_axes([0.02, 0.25, 0.17, 0.6])
    prev_ax = fig.add_axes([0.35, 0.05, 0.1, 0.07])
    next_ax = fig.add_axes([0.55, 0.05, 0.1, 0.07])

    radio = RadioButtons(rax, filter_options, active=0)
    rax.set_title("Filter by label", fontsize=10)
    btn_prev = Button(prev_ax, "< Prev")
    btn_next = Button(next_ax, "Next >")

    im = ax_spec.imshow(
        np.zeros((n_mels, n_frames)),
        origin="lower",
        aspect="auto",
        cmap=cmap,
        extent=[0, duration, 0, n_mels],
    )
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("dB")
    ax_spec.set_xlabel("Time (s)")
    ax_spec.set_ylabel("Mel bin")

    t = np.arange(len(waveforms[0])) / sr
    (wave_line,) = ax_wave.plot(t, np.zeros_like(t), lw=0.6, color="tab:blue")
    ax_wave.set_ylabel("Amplitude")
    ax_wave.set_xlim(0, duration)
    ax_wave.set_ylim(-1, 1)
    ax_wave.grid(alpha=0.3)
    plt.setp(ax_wave.get_xticklabels(), visible=False)

    def draw():
        idx_list = state["indices"]
        if len(idx_list) == 0:
            ax_wave.set_title("No clips with this label")
            im.set_data(np.zeros((n_mels, n_frames)))
            wave_line.set_ydata(np.zeros_like(t))
            fig.canvas.draw_idle()
            return
        state["pos"] %= len(idx_list)
        idx = int(idx_list[state["pos"]])
        x, y = ds[idx]

        # spectrogram
        spec = x.detach().cpu().numpy().squeeze()
        im.set_data(spec)
        im.set_clim(spec.min(), spec.max())

        # raw waveform (index mapped back to the row in the .X file)
        wave = waveforms[_base_index(ds, idx)]
        wave_line.set_data(np.arange(len(wave)) / sr, wave)
        peak = float(np.max(np.abs(wave))) or 1.0
        ax_wave.set_ylim(-peak * 1.1, peak * 1.1)

        ax_wave.set_title(
            f"Dataset idx {idx}  |  label {name_of(int(y))}  |  "
            f"{state['pos'] + 1}/{len(idx_list)}"
            + ("" if state["label"] is None else "  (filtered)")
        )
        fig.canvas.draw_idle()

    def set_filter(label):
        state["label"] = label
        state["indices"] = np.arange(len(ds)) if label is None else np.flatnonzero(labels == label)
        state["pos"] = 0
        draw()

    def step(delta):
        state["pos"] += delta
        draw()

    def cycle_filter(delta):
        cur = filter_options.index("All" if state["label"] is None else name_of(state["label"]))
        new = (cur + delta) % len(filter_options)
        radio.set_active(new)  # triggers set_filter via callback

    def on_key(event):
        if event.key == "right":
            step(1)
        elif event.key == "left":
            step(-1)
        elif event.key == "up":
            cycle_filter(-1)
        elif event.key == "down":
            cycle_filter(1)
        elif event.key == "r" and len(state["indices"]):
            state["pos"] = np.random.randint(len(state["indices"]))
            draw()
        elif event.key == "a":
            radio.set_active(0)

    radio.on_clicked(lambda text: set_filter(option_to_label[text]))
    btn_prev.on_clicked(lambda _: step(-1))
    btn_next.on_clicked(lambda _: step(1))
    fig.canvas.mpl_connect("key_press_event", on_key)

    # keep references alive (widgets are garbage-collected otherwise)
    fig._widgets = (radio, btn_prev, btn_next)

    draw()
    plt.show()
    return fig


def load_class_names(path: str) -> dict:
    class_names = {}
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            label = int(parts[0])
            name = " ".join(parts[1:])
            class_names[label] = name
    return class_names


def main() -> None:
    print("starting visualization...")
    class_names = load_class_names(CLASS_NAME_PATH)
    print("loaded class names...")
    train = AudioClipDataset(TRAIN_PATH, TRAIN_LABEL_PATH)
    print("loaded dataset...")
    waveforms = RawWaveforms(TRAIN_PATH)
    print("indexed raw waveforms...")
    assert len(waveforms) == len(train), "waveform file and dataset length differ"
    visualize_dataset(train, waveforms, class_names)


if __name__ == "__main__":
    main()
