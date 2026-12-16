# Explore This!

Beat and downbeat tracking from audio using a learned tatum grid and subgrid. Based on [Explore This!](https://github.com/CPJKU/explore_this) and [Beat This!](https://github.com/CPJKU/beat_this).

## Installation

Use Python 3.10 or newer and compatible PyTorch and TorchAudio builds for your CPU or CUDA environment.

```bash
pip install .
```

The reference dependency versions are listed in `requirements.txt`.

## Pretrained checkpoints

[Download model weights](https://cloud.cp.jku.at/index.php/s/wAkMA2T6NjxJjTo). Use a full model checkpoint for beat and downbeat prediction. Load checkpoints only from trusted sources.

## Command line

```bash
explore-this song.wav --checkpoint model.ckpt --output song.beats
```

Use `--device cuda` for GPU inference. The output is a tab-separated file with beat times in seconds and beat numbers (1 marks a downbeat).

## Python API

```python
from explore_this.inference import load_model, predict_file

model = load_model("model.ckpt", device="cpu")
beats, downbeats = predict_file(model, "song.wav")
```

For in-memory audio, use `predict_audio(model, signal, sample_rate)` with a mono or channels-last array. Both prediction functions return NumPy arrays of timestamps in seconds. Audio is resampled to 22050 Hz, transformed into a 128-bin log-mel spectrogram at 50 frames per second, and processed in overlapping, window-aligned chunks by default.

To use Viterbi decoding instead of threshold decoding:

```python
model.subgrid_processor.mask_method = "viterbi"
model.subgrid_processor.viterbi_transition_prob = 0.3
beats, downbeats = predict_file(model, "song.wav")
```

For spectrogram input and grid-only checkpoints:

```python
from explore_this.inference import split_predict_aggregate

prediction = split_predict_aggregate(spect, 1500, "keep_first", model, end_goal="grid")
```

The spectrogram has shape (time, 128) and must be on the model's device. The chunk size must be a positive multiple of the grid window size. For full checkpoints, use `end_goal="subgrid"` to obtain beat and downbeat masks and activations.

## License

The code and published model weights are released under the [MIT license](LICENSE). See [training material licensing](https://github.com/CPJKU/beat_this/issues/18) for information about the datasets.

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
