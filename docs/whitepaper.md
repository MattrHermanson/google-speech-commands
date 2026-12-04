# DATA 471 Final Project Report

## Methods

### Data

The training data consisted of 26,966 clips. Each is one second of 16 kHz mono
16-bit PCM (Pulse Code Modulation), with short clips zero-padded at the end. The
recordings were clean, with every clip containing a word and no background
noise. The Dev set was not augmented.

### Data Augmentation

Training data was multiplied and augmented to synthesize more data. Training
data was tripled for the final training run. Each training clip gets a random
combination of the following augmentations, each applied with probability 0.5.
Pitch shifting (±4.0 semitones) was used to emulate different speakers' voice
pitches. Background noise (0.0–20.0 dB SNR) was added to synthesize dirtier
recordings in loud environments. Reverb (−5.0 to 20.0 dB DRR) was added to
account for recordings that have echo. Time shifting (range 10 milliseconds) was
used to force the model to learn the word, not when it was spoken. Time
stretching, which emulates faster and slower speakers, was implemented but
disabled for the final model (`stretch_range = 0.0`). Augmentation is
precomputed before training due to memory and computation constraints, so
training data isn't re-randomized each epoch other than shuffling. Data
augmentation is seeded (seed 1) and deterministic.

### Feature Extraction

Waveforms were converted to a spectrogram using a short-time Discrete Fourier
transform with a 25 ms Hann window, a 10 ms hop and a 512-point FFT, which turns
each 1-second, 16 kHz clip into 257 frequency bins by 98 time frames. The
magnitude of each frame was squared to give a power spectrum, and the 257
frequency bins were then mapped into 80 mel bands. The mel scale spaces the
bands how human hearing does. Finer resolution at low frequencies and coarser
resolution at high ones. The result was converted to decibels, a log scale that
compresses amplitude the way perceived loudness works, giving an 80 by 98
log-mel spectrogram for each clip. Finally, each clip was standardized by
subtracting its own mean and dividing by its own standard deviation, both
computed over the mel and time dimensions together. Because a change in
recording gain adds a constant offset in dB, this step removes overall volume
differences between clips.

## Model

### Motivation

The naive approach to classifying spoken words is inputting a waveform into a
dense feed forward neural network. Intuition and testing reveal that the
information in audio is not easy to recognize from a waveform, especially when
you introduce noise and reverb. A dense network has no built-in invariance to
shifts in time or pitch, and it has to learn complex relationships from raw
samples entirely from scratch. The next logical step would convert the waveform
to a spectrogram and feed that into the dense feed forward neural network. This
makes the task analogous to an image classification task, since phonemes show up
as patterns across both time and frequency. You could potentially get acceptable
accuracy on a subset of training samples that are normalized carefully to look
similar, but once deployed the model would fail on off-center, different volume
speech, with different noise. Every weight in a dense layer is tied to one exact
position in the spectrogram, so the same sound a little earlier or a little
higher would look like a completely different input. To address those problems,
a traditional convolutional neural network architecture was chosen and then
optimized for the auditory domain.

### Audio-Optimized Convolutional Neural Network

The first layer is a zero-mean convolution (Schlüter & Lehner, 2018), which uses
64 3×3 filters and subtracts each filter's mean on every forward pass, so each
filter sums to zero. This makes it respond to local contrast and ignore constant
offsets. This makes the network robust to volume on top of the per-clip
standardization. It is followed by six 3×3 convolution layers (64, 64, 128, 256,
256 and 256 channels), each with batch normalization and a LeakyReLU activation.
Pooling is only applied along the time axis, using one max pooling layer and one
average pooling layer that each halve the time dimension. After the
convolutions, the time axis is collapsed by concatenating the mean and the max
over time, while the frequency axis is kept. The classifier therefore sees which
frequency patterns (formants) are present but not when they occurred, which lets
the network learn formants without also learning timing. The classifier head is
three 128-unit fully connected layers, each with batch normalization, a
LeakyReLU activation and dropout of 0.5, followed by a final linear layer that
outputs the class scores. Linear layers were initialized with Xavier normal and
convolution layers with Kaiming normal.

![Model architecture diagram](docs/images/final-architecture.svg)

## Training and Tuning

The model was trained for 25 epochs with a batch size of 32 using the AdamW
optimizer, an initial learning rate of 1×10⁻³ and a weight decay of 0.02, with
cross-entropy as the loss function. The learning rate was decayed with cosine
annealing down to a minimum of 1×10⁻⁵ by the final epoch, which allows large
updates early on and fine adjustments near the end. Dropout of 0.5 in the
classifier head, weight decay and the augmented training data were the main
forms of regularization.

After each epoch the model was evaluated on the dev set, and the checkpoint with
the lowest dev loss was saved as the submission model. Because the same dev set
was used to choose the checkpoint and to report the final score, the dev results
are slightly optimistic compared to what a separate held-out test set would
show. The augmentation seed was fixed at 1 so the augmented training set is
reproducible, but no global seed was set for PyTorch, so weight initialization,
batch order and dropout vary between runs.

Loss, accuracy and macro F1 were logged to TensorBoard during training for both
the training and dev sets, which enabled analysis of overfitting and comparing
runs side by side. Macro F1 was tracked alongside accuracy because it weights
every class equally, so a weak class cannot be hidden by strong performance
elsewhere.

## Baselines

The published naive baseline for this task is logistic regression, which reaches
approx. 39.5% accuracy on the dev set. As a second baseline, I trained the dense
feed forward network on the raw waveform, the approach described in the methods
section. It scored 10%, which is the chance level for ten classes, so it learned
nothing useful from the raw samples. This is consistent with the expectation
that a dense network cannot pick out frequency structure from a waveform,
especially once noise and reverb are added. Compared against these two, the CNN
trained on log-mel spectrograms reached 95.86% accuracy, more than twice the
published baseline.

## Submission

### Dev-Set Score

| Dev Loss | Dev Accuracy | Dev Macro F1 |
| -------- | ------------ | ------------ |
| 0.1236   | 95.86%       | 0.9585       |

### Project Structure

```
google-speech-commands
├── data
│   ├── ir-samples # impulse response samples for augmentation
│   └── noise-samples # background noise samples for augmentation
├── docs
├── model # packaged best models
├── pyproject.toml
├── README.md
├── src
│   └── google_speech_commands
│       ├── dataset_optimized.py # multi-threaded and optimized dataset.py
│       ├── dataset.py # original dataset and augmentor
│       ├── demo.py # interactive classifier demo
│       ├── main.py # cli, train-loop, prediction logic
│       ├── model.py # naive and final model architectures
│       ├── utils.py
│       └── visualize.py # waveform and spectrogram visualizer
└── uv.lock
```

### Usage

To reproduce test predictions:

```bash
uv sync
uv run predict [path/to/data.X] [path/to/preds.CT]
```

For fun, I've also included a demo for you to classify your own voice:

```bash
uv sync
uv run demo
```

## Results and Analysis

### Figures

![Train v. Dev loss](docs/images/loss-graph.png)
![No waveform and spectrogram](docs/images/no-example.png)
![Go waveform and spectrogram](docs/images/go-example.png)
![Down waveform and spectrogram](docs/images/down-example.png)

### Key Findings

It is not trivial that human brains are able to understand and separate sounds
from each other. A single observed waveform may originate from either an
isolated acoustic event or a superposition of multiple concurrent sources, with
the true number of underlying sources inherently unobservable from the mixture
alone. Moving from a one-dimensional waveform to a two-dimensional spectrogram
greatly simplifies the task of learning the sounds. Spectrograms make recurring
patterns and phonetic or lexical cues more distinguishable by separating signal
energy across frequency and time rather than collapsing it into a single
amplitude trace. By moving into the second dimension more information is
unfolded out of a waveform and a model has more to learn from.

The next hurdle in learning to classify words is not learning the relative
variables of speech that do not change what is being said. A word's overall
pitch, volume, or time it occupies in the recording should not affect what word
we think it is because speech is necessarily dynamic in those qualities because
humans vary in voice. Data augmentation in those qualities yielded a marginal
improvement in Dev set performance, but given a dirtier and broader Dev set it
is hypothesized that the trained model would prove to be robust. The
augmentation is also one reason the Dev set can look easier than the training
set. The training clips are augmented with noise, reverb, pitch shifts and time
shifts and are passed through dropout, while the Dev clips are clean and
evaluated without dropout, so Dev accuracy can sit at or above training accuracy
early in training, as seen in the learning curves.

Next steps in developing a more accurate model should investigate classifying
formants and then doing attention over formants in a recording. The current
model pools over time using the mean and max, which treats every time step
equally, while attention could instead weight the moments in a word where the
formants carry the most information. More augmentation is another clear path,
since the augmentation helped even in its current form. Deeper domain knowledge
over speech could also reveal new paths to continue this work.

### Effect of Hyperparameters

Hyperparameter tuning had only a marginal effect on the final model, with no
single setting changing dev accuracy by more than 1%. The choice of
representation and architecture mattered far more than any individual
hyperparameter. Cosine annealing stabilized training but slowed learning to some
degree. Weight decay (0.02) and dropout (0.5) both had a useful regularizing
effect, keeping the train set from reaching 0.0 loss before the dev set reached
full accuracy.

## Conclusions

Working with audio requires domain knowledge about how frequency and time
interact, how DFTs work, how the window and hop size trade time resolution
against frequency resolution, and why mel and log scales are used. It also
requires understanding how humans interpret sound. Building that into the
pipeline was central to the design and is likely the next step forward with more
understanding. Data augmentation gave a marginal improvement on the clean dev
set, but it is expected to matter more on noisier, more varied audio.

## References

- Schlüter, J., & Lehner, B. (2018). Zero-mean convolutions for level-invariant
  singing voice detection. In *Proceedings of the 19th International Society for
  Music Information Retrieval Conference* (pp. 321–326).
- Traer, J., & McDermott, J. H. (2016). *MIT acoustical reverberation scene
  statistics survey* [Data set]. Computational Audition Lab, Massachusetts
  Institute of Technology. https://mcdermottlab.mit.edu/Reverb/IR_Survey.html
- Solórzano, J. H. (2023). *Ambient noise* [Data set]. Kaggle.
  https://www.kaggle.com/datasets/solorzano/ambient-noise
