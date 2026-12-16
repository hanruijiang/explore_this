# Explore This! — inference

Inference-only version of [Explore This!](https://github.com/CPJKU/explore_this), originally a fork of [Beat This!](https://github.com/CPJKU/beat_this). It predicts beats and downbeats from audio using a learned tatum grid and subgrid.

## Installation

Python 3.10 or newer. Install compatible PyTorch and torchaudio builds for your CPU or CUDA environment, then install this package:

```bash
pip install .
```

For the original reference dependency versions, use `pip install -r requirements.txt` before installing the package. If your audio format needs a SoundFile fallback, install with `pip install ".[audio]"`.

## Pretrained checkpoints

Download the published model weights [here](https://cloud.cp.jku.at/index.php/s/wAkMA2T6NjxJjTo) and choose a full model checkpoint. Only load checkpoints from trusted sources: legacy Lightning checkpoints are deserialized using PyTorch with `weights_only=False`.

## Command line

```bash
explore-this song.wav --checkpoint /path/to/model.ckpt --output song.beats
```

Use `--device cuda` for GPU inference. The output is a tab-separated file containing beat times in seconds and beat numbers (1 marks a downbeat).

## Python API

```python
from explore_this.inference import load_model, predict_file

model = load_model("/path/to/model.ckpt", device="cpu")
beats, downbeats = predict_file(model, "song.wav")
```

Both outputs are NumPy arrays of timestamps in seconds. Reuse the loaded model for multiple files. For in-memory audio use `predict_audio(model, signal, sample_rate)` (mono or channels-last audio). The inference pipeline resamples to 22050 Hz, computes a log-mel spectrogram at 50 frames/second, and predicts in overlapping chunks.

For spectrogram input or grid-only checkpoints, use `split_predict_aggregate(spect, 1500, "keep_first", model, end_goal="grid")`. The spectrogram must have shape (time, 128) on the model's device. The chunk size must be a multiple of the model's grid window size.

## License

The code and published model weights are released under the [MIT license](LICENSE). Some original training material is copyrighted or subject to other licenses; see [the upstream discussion](https://github.com/CPJKU/beat_this/issues/18).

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
