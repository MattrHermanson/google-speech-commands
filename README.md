# Google Speech Commands Classifier

This project is a Convolutional Neural Network in PyTorch that classifies a
subset of the google speech commands v0.02. Spoken-word clips are classified as
one of 10 words with 95% accuracy.

📄 **Full write-up:** [docs/whitepaper.md](docs/whitepaper.md)

## Description

This project teaches a model to recognize spoken words. Each one-second clip is
converted into a log-mel spectrogram and classified into one of 10 words by a
convolutional neural network, trained on clips augmented with pitch shifts,
noise, reverb and time shifts. It reaches 95% dev accuracy

## Results

| Model                                    | Dev Accuracy | Dev Macro F1 | Dev Loss   |
| ---------------------------------------- | ------------ | ------------ | ---------- |
| Logistic regression (published baseline) | ~30%         | –            | –          |
| Dense network on raw waveform            | ~10%         | –            | –          |
| **CNN-Final (submission)**               | **95.86%**   | **0.9585**   | **0.1236** |

![Train v. Dev loss](docs/images/loss-graph.png)

## Installation

Requires [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/MattrHermanson/google-speech-commands.git
cd google-speech-commands
uv sync
```

The live demo also needs a working microphone and
[PortAudio](https://www.portaudio.com/) (used by `sounddevice`). On macOS:
`brew install portaudio`; on Debian/Ubuntu: `sudo apt install libportaudio2`.

## Data

Place the data in `./data` (or pass your own paths with the flags below):

```
data/
├── train.X          # training clips
├── train.CT         # training labels
├── dev.X            # dev clips
├── dev.CT           # dev labels
├── classes.txt      # class names (optional, used by the demo)
├── noise-samples/   # background noise for augmentation
└── ir-samples/      # impulse responses for reverb augmentation
```

**`.X` (clips):** each line is one clip: 16000 space-separated integers, the raw
16-bit PCM waveform (range -32768 to 32767) at 16 kHz, mono. Clips shorter than
1 s are zero-padded at the end.

**`.CT` (classification targets):** N lines, each a single class label from 0 to
C − 1. Example with N = 3 and C = 7:

## Usage

All commands below run through `uv`. If you prefer, use
`python -m google_speech_commands.main ...` inside your own environment.

### Train

```bash
uv run main train \
    --train-path ./data/train.X --train-labels ./data/train.CT \
    --dev-path ./data/dev.X --dev-labels ./data/dev.CT \
    [--noise-path ./data/noise-samples] [--reverb-path ./data/ir-samples] \
    [--output-dir runs]
```

Each run creates `runs/<model-name>-<timestamp>/` containing:

| File                    | Contents                                                                        |
| ----------------------- | ------------------------------------------------------------------------------- |
| `model_best.pt`         | Weights from the epoch with the lowest dev loss                                 |
| `config.json`           | Hyperparameters and input shape, needed to rebuild the model at prediction time |
| `events.out.tfevents.*` | TensorBoard logs (loss, accuracy, macro F1 per epoch)                           |

View training curves:

```bash
uv run tb
```

### Predict

```bash
uv run main predict \
    --model-path runs/<run>/model_best.pt \
    --data-path ./data/dev.X \
    [--labels-path ./data/dev.CT] \
    [--output predictions.CT]
```

Predictions are written in `.CT` format (one class index per line). If you pass
`--labels-path`, accuracy and macro F1 are printed too. `config.json` must sit
next to the model file, or be given with `--config`.

#### Quick predict (packaged best model)

```bash
uv run predict path/to/data.X path/to/preds.CT
```

This uses the model and `config.json` in `model/` and writes a `.CT` file. Pass
`--model-path` to use a different checkpoint.

### Demo: classify your own voice

```bash
uv run demo [--class-names ./data/classes.txt]
```

It uses the packaged model in `model/model_best.pt` (pass `--model-path` to use
another) and lists the words it can recognize when it starts, read from
`model/classes.txt` (one class name per line, in label order; or pass
`--class-names`). Press Enter, say a word, and see the top predictions. Your
recording is resampled to 16 kHz and run through the same pipeline as the
dataset.

### Visualize the data

```bash
uv run visual
```

Browse clips with the waveform on top and the log-mel spectrogram below.

| Key   | Action                                           |
| ----- | ------------------------------------------------ |
| ← / → | Previous / next clip (within the current filter) |
| ↑ / ↓ | Cycle the label filter                           |
| `r`   | Jump to a random clip                            |
| `a`   | Clear the filter                                 |

## Configuration

Hyperparameters live in the `Config` dataclass in `main.py`. Every field is also
a flag on `train`, e.g. `--epochs 40 --lr 3e-4`.

| Flag             | Default                  | Description                                      |
| ---------------- | ------------------------ | ------------------------------------------------ |
| `--model`        | `CNN-V3-cosine-data_aug` | Run name (used for the output folder)            |
| `--input-dim`    | `16000`                  | Samples per clip (not currently used by the CNN) |
| `--num-classes`  | `10`                     | Number of output classes                         |
| `--batch-size`   | `32`                     | Batch size                                       |
| `--epochs`       | `25`                     | Training epochs                                  |
| `--lr`           | `0.001`                  | Initial learning rate (AdamW)                    |
| `--lr-min`       | `1e-5`                   | Final learning rate for cosine annealing         |
| `--weight-decay` | `0.02`                   | AdamW weight decay                               |
| `--dropout`      | `0.5`                    | Dropout in the classifier head                   |
| `--hidden-dim`   | `128`                    | Width of the fully connected layers              |
| `--aug-copies`   | `3`                      | Augmented copies of the training set             |

### Augmentation settings

Set in `build_aug_config()` in `main.py`. Each augmentation is applied
independently with the given probability.

| Setting                          | Meaning                                                     | Value |
| -------------------------------- | ----------------------------------------------------------- | ----- |
| `seed`                           | Seed for reproducible augmentation                          | TODO  |
| `pitch_prob` / `pitch_range`     | Pitch shift probability / range                             | TODO  |
| `noise_prob` / `noise_snr_db`    | Background noise probability / SNR range (dB)               | TODO  |
| `reverb_prob` / `reverb_drr_db`  | Reverb probability / direct-to-reverberant ratio range (dB) | TODO  |
| `time_prob` / `time_range`       | Time shift probability / range                              | TODO  |
| `stretch_prob` / `stretch_range` | Time stretch probability / range (0 disables it)            | TODO  |

## Model

![Model architecture diagram](docs/images/final-architecture.svg)

Log-mel spectrogram (80 × 98) → zero-mean convolution (64 filters) → six 3×3
convolution layers (64, 64, 128, 256, 256, 256 channels) with BatchNorm and
LeakyReLU, pooling along time only → mean and max over time → three 128-unit
fully connected layers (BatchNorm, LeakyReLU, dropout 0.5) → class scores.

## Project structure

```
google-speech-commands
├── data
│   ├── ir-samples            # impulse responses for augmentation
│   └── noise-samples         # background noise for augmentation
├── docs
│   └── whitepaper.md         # full project report
├── model                     # packaged best models
├── pyproject.toml
├── README.md
├── src
│   └── google_speech_commands
│       ├── dataset_optimized.py  # optimized dataset, augmentor, log-mel extractor
│       ├── dataset.py            # original dataset and augmentor
│       ├── demo.py               # interactive microphone demo
│       ├── main.py               # CLI, training loop, prediction
│       ├── model.py              # naive and final model architectures
│       ├── utils.py
│       └── visualize.py          # waveform and spectrogram browser
└── uv.lock
```

## Acknowledgements and references

- **Zero-mean convolution** (first layer of the CNN): Schlüter, J., & Lehner, B.
  (2018). Zero-mean convolutions for level-invariant singing voice detection. In
  *Proceedings of the 19th International Society for Music Information Retrieval
  Conference* (pp. 321–326).
- **Impulse responses** (reverb augmentation): Traer, J., & McDermott, J. H.
  (2016). *MIT acoustical reverberation scene statistics survey* [Data set].
  Computational Audition Lab, Massachusetts Institute of Technology.
  https://mcdermottlab.mit.edu/Reverb/IR_Survey.html
- **Background noise** (noise augmentation, CC0 public domain): Solórzano, J. H.
  (2023). *Ambient noise* [Data set]. Kaggle.
  https://www.kaggle.com/datasets/solorzano/ambient-noise
- **Speech commands data:** Warden, P. (2018). *Speech Commands: A Dataset for
  Limited-Vocabulary Speech Recognition.*

## Author

Matt Hermanson, DATA 471 Final Project
