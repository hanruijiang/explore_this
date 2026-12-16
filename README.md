# Explore This!

Beat and downbeat tracking from audio using a learned tatum grid and subgrid.

## Installation

Python 3.10+ with matching PyTorch and TorchAudio builds for CPU or CUDA.

```bash
pip install .
```

For pinned dependencies (Python 3.10–3.12):

```bash
pip install -r requirements.txt
pip install --no-deps .
```

## Model weights

[Download pretrained checkpoints](https://cloud.cp.jku.at/index.php/s/wAkMA2T6NjxJjTo). Use trusted checkpoints only.

## Command line

```bash
explore-this song.wav --checkpoint model.ckpt --output song.beats
```

Use `--device cuda` for GPU inference and `--mask-method viterbi` for Viterbi decoding. Set `--viterbi-transition-prob` to control the transition probability (default: 0.3).

The output is a TSV file with beat times in seconds and beat numbers (1 = downbeat). Audio formats are those supported by SoundFile.

## Python API

```python
from explore_this.inference import load_model, predict_file

model = load_model("model.ckpt", device="cpu")
beats, downbeats = predict_file(model, "song.wav")
```

Use `predict_audio(model, signal, sample_rate)` for mono or channels-last NumPy audio. Both functions return NumPy arrays of timestamps in seconds. Float audio uses the [-1, 1] scale; integer PCM is normalized by dtype.

### Multiple files

```python
from explore_this.preprocessing import LogMelSpect

log_mel = LogMelSpect(device="cpu")
for path in ["song1.wav", "song2.wav"]:
    beats, downbeats = predict_file(model, path, log_mel=log_mel)
```

### Viterbi decoding

```python
model.subgrid_processor.mask_method = "viterbi"
model.subgrid_processor.viterbi_transition_prob = 0.3
beats, downbeats = predict_file(model, "song.wav")
```

### Spectrogram inference

```python
from explore_this.inference import split_predict_aggregate

prediction = split_predict_aggregate(
    spect, None, "keep_first", model, end_goal="grid"
)
```

The input is a (time, 128) log-mel spectrogram at 50 frames per second on the model's device. The audio frontend resamples to 22050 Hz.

Use `end_goal="grid"` for the tatum mask or `end_goal="subgrid"` with a full checkpoint for the tatum, beat and downbeat masks and beat/downbeat activations. Chunk size defaults to approximately 1500 frames, aligned to the model's grid window.

## License

The code and published model weights are released under the [MIT license](LICENSE). See [dataset licensing](https://github.com/CPJKU/beat_this/issues/18).

## Cite
```
@inproceedings{explorethis2026,
  author       = {Robert Kihlborg and
                  Andr{\´e} Holzapfel and
                  Jan Schl{\"u}ter},
  title        = {Explore This! Beat and Downbeat Tracking From a Learned Tatum Grid},
  year         = {2026},
  booktitle    = {Proceedings of the International Society for Music Information Retrieval Conference (ISMIR)},
}
```
