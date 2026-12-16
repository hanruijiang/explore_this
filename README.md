# Explore This!

Beat and downbeat tracking from audio using a learned tatum grid and subgrid. Based on [Explore This!](https://github.com/CPJKU/explore_this) and [Beat This!](https://github.com/CPJKU/beat_this).

## Installation

Python 3.10+ with matching PyTorch and TorchAudio builds for CPU or CUDA.

```bash
pip install .
```

For pinned dependency versions (Python 3.10–3.12):

```bash
pip install -r requirements.txt
pip install --no-deps .
```

## Model weights

[Download pretrained checkpoints](https://cloud.cp.jku.at/index.php/s/wAkMA2T6NjxJjTo). Use a trusted full model checkpoint for beat and downbeat prediction.

## Command line

```bash
explore-this song.wav --checkpoint model.ckpt --output song.beats
```

Use `--device cuda` for GPU inference. The output is a TSV file containing beat times in seconds and beat numbers (1 = downbeat). Audio formats depend on TorchAudio and SoundFile.

## Python API

```python
from explore_this.inference import load_model, predict_file

model = load_model("model.ckpt", device="cpu")
beats, downbeats = predict_file(model, "song.wav")
```

Use `predict_audio(model, signal, sample_rate)` for mono or channels-last NumPy audio. Float samples use the usual [-1, 1] scale; integer PCM is normalized by dtype. Both functions return NumPy arrays of timestamps in seconds.

Audio is resampled to 22050 Hz and converted to a 128-bin log-mel spectrogram at 50 frames per second. Inference uses overlapping, window-aligned chunks.

### Batch inference

Reuse the log-mel transform when processing multiple files:

```python
from explore_this.preprocessing import LogMelSpect

log_mel = LogMelSpect(device="cpu")
for audio_path in ["song1.wav", "song2.wav"]:
    beats, downbeats = predict_file(model, audio_path, log_mel=log_mel)
```

Use the default transform on the model's device.

### Viterbi decoding

Set the transition probability between 0 and 1.

```python
model.subgrid_processor.mask_method = "viterbi"
model.subgrid_processor.viterbi_transition_prob = 0.3
beats, downbeats = predict_file(model, "song.wav")
```

### Spectrogram inference

```python
from explore_this.inference import split_predict_aggregate

prediction = split_predict_aggregate(spect, 1500, "keep_first", model, end_goal="grid")
```

The spectrogram has shape (time, 128) and is on the model's device. Chunk size must be a multiple of the grid window size and at least two windows long. Use `end_goal="grid"` for grid-only checkpoints or `end_goal="subgrid"` for beat and downbeat masks and activations from full checkpoints.

## License

The code and published model weights are released under the [MIT license](LICENSE). See [training material licensing](https://github.com/CPJKU/beat_this/issues/18) for dataset licensing information.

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
