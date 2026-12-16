import argparse
import inspect

import numpy as np
import soxr
import torch
import torch.nn.functional as F

from explore_this.model.beat_tracker import ExploreThis, ModelOutput
from explore_this.preprocessing import LogMelSpect, load_audio
from explore_this.utils import replace_state_dict_key, save_beat_tsv


def load_checkpoint(checkpoint_path: str, device: str | torch.device = "cpu") -> dict:
    """Load a trusted model checkpoint."""
    return torch.load(checkpoint_path, map_location=device, weights_only=False)


def load_model(checkpoint_path: str | None, device: str | torch.device = "cpu") -> ExploreThis:
    """Load a model and move it to the inference device."""
    if checkpoint_path is None:
        return ExploreThis().to(device).eval()

    checkpoint = load_checkpoint(checkpoint_path)
    hparams = checkpoint["hyper_parameters"]
    model_args = {
        k: v for k, v in hparams.items() if k in inspect.signature(ExploreThis).parameters
    }
    model_args.setdefault("use_subgrid", hparams.get("training_type") != "grid")
    model = ExploreThis(**model_args)

    state_dict = replace_state_dict_key(dict(checkpoint["state_dict"]), "_orig_mod.", "")
    if any(key.startswith("model.") for key in state_dict):
        state_dict = {
            key[len("model."):]: value
            for key, value in state_dict.items()
            if key.startswith("model.")
        }
    model.load_state_dict(state_dict)
    return model.to(device).eval()


def zeropad(spect: torch.Tensor, left: int = 0, right: int = 0) -> torch.Tensor:
    """Pad a (time, mel bins) spectrogram with zeros."""
    return F.pad(spect, (0, 0, left, right))


def split_piece(spect: torch.Tensor, chunk_size: int, overlap: int = 0):
    """Split a spectrogram into overlapping chunks and pad the final chunk."""
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")
    stride = chunk_size - overlap
    starts = list(range(0, max(1, len(spect) - chunk_size + stride), stride))

    chunks = []
    for start in starts:
        chunk = spect[start : start + chunk_size]
        chunks.append(zeropad(chunk, right=chunk_size - len(chunk)))
    return chunks, starts


def aggregate_tensor(
    chunks: list[torch.Tensor],
    starts,
    full_size: int,
    chunk_size: int,
    device: str | torch.device,
    overlap_mode: str = "keep_last",
    trim: int = 0,
) -> torch.Tensor:
    """Merge chunks, excluding their internal edge regions."""
    result = torch.zeros(
        (full_size, *chunks[0].shape[1:]), device=device, dtype=chunks[0].dtype
    )
    indices = range(len(chunks))
    if overlap_mode == "keep_first":
        indices = reversed(indices)

    for i in indices:
        start = starts[i]
        left = trim if i > 0 else 0
        right = chunk_size - (trim if i < len(chunks) - 1 else 0)
        right = min(right, full_size - start)
        result[start + left : start + right] = chunks[i][left:right]

    return result


@torch.inference_mode()
def split_predict_aggregate(
    spect: torch.Tensor,
    chunk_size: int,
    overlap_mode: str,
    model: ExploreThis,
    end_goal: str = "subgrid",
) -> ModelOutput:
    """Predict a (time, mel bins) spectrogram in window-aligned chunks."""
    if spect.ndim != 2 or len(spect) == 0:
        raise ValueError("Expected a non-empty (time, mel bins) spectrogram")
    window = model.grid_processor.window_size
    if chunk_size <= 0 or chunk_size % window:
        raise ValueError("chunk_size must be a positive multiple of the grid window size")
    if overlap_mode not in ("keep_first", "keep_last"):
        raise ValueError("Unknown overlap mode")
    if end_goal not in ("grid", "subgrid"):
        raise ValueError("end_goal must be 'grid' or 'subgrid'")
    if end_goal == "subgrid" and not model.use_subgrid:
        raise ValueError("Beat and downbeat prediction requires a subgrid checkpoint")

    model.eval()
    overlap = min(2 * window, chunk_size - window)
    trim = max(1, overlap // 4) if overlap >= 2 else 0
    chunks, starts = split_piece(spect, chunk_size, overlap)

    def aggregate(values):
        return aggregate_tensor(
            values, starts, len(spect), chunk_size, spect.device, overlap_mode, trim
        )

    if end_goal == "grid":
        masks = [
            model.grid_forward(
                model.pre_grid_forward(chunk.unsqueeze(0).float())
            ).mask.squeeze(0)
            for chunk in chunks
        ]
        return ModelOutput(
            grid_features=None,
            grid_activations=None,
            grid_mask=aggregate(masks),
            subgrid_features=None,
            beat_activation=None,
            beat_mask=None,
            downbeat_activation=None,
            downbeat_mask=None,
        )

    predictions = []
    for chunk in chunks:
        pred = model(chunk.unsqueeze(0).float())
        predictions.append(
            (
                pred.grid_mask.squeeze(0),
                pred.beat_activation.squeeze(0),
                pred.beat_mask.squeeze(0),
                pred.downbeat_activation.squeeze(0),
                pred.downbeat_mask.squeeze(0),
            )
        )

    grid_mask, beat_activation, beat_mask, downbeat_activation, downbeat_mask = (
        aggregate(list(values)) for values in zip(*predictions)
    )
    return ModelOutput(
        grid_features=None,
        grid_activations=None,
        grid_mask=grid_mask,
        subgrid_features=None,
        beat_activation=beat_activation,
        beat_mask=beat_mask,
        downbeat_activation=downbeat_activation,
        downbeat_mask=downbeat_mask,
    )


@torch.inference_mode()
def predict_audio(
    model: ExploreThis,
    signal: np.ndarray,
    sample_rate: int,
    chunk_size: int = 1500,
    *,
    log_mel: LogMelSpect | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return beat and downbeat times from mono or channels-last audio.

    Float samples use the usual [-1, 1] audio scale; integer PCM is normalized
    by its dtype. An optional log_mel can be reused on the model's device.
    """
    if not model.use_subgrid:
        raise ValueError("Beat and downbeat prediction requires a subgrid checkpoint")

    signal = np.asarray(signal)
    if signal.ndim not in (1, 2) or signal.size == 0:
        raise ValueError("Expected non-empty mono or channels-last audio")
    if sample_rate <= 0:
        raise ValueError("Sample rate must be positive")

    if np.issubdtype(signal.dtype, np.signedinteger):
        signal = signal.astype(np.float64) / float(-int(np.iinfo(signal.dtype).min))
    elif np.issubdtype(signal.dtype, np.unsignedinteger):
        midpoint = (int(np.iinfo(signal.dtype).max) + 1) / 2
        signal = (signal.astype(np.float64) - midpoint) / midpoint
    elif not np.issubdtype(signal.dtype, np.floating):
        raise ValueError("Expected floating-point audio or integer PCM samples")
    elif signal.dtype not in (np.float32, np.float64):
        signal = signal.astype(np.float32)

    if signal.ndim == 2:
        signal = signal.mean(axis=1)
    if not np.isfinite(signal).all():
        raise ValueError("Audio contains non-finite samples")
    if sample_rate != 22050:
        signal = soxr.resample(signal, sample_rate, 22050)
    if signal.size == 0:
        return np.empty(0), np.empty(0)

    device = next(model.parameters()).device
    waveform = torch.as_tensor(signal, dtype=torch.float32, device=device)
    # Reflect padding requires more than n_fft / 2 samples.
    if waveform.numel() <= 512:
        waveform = F.pad(waveform, (0, 513 - waveform.numel()))

    if log_mel is None:
        log_mel = LogMelSpect(device=device)
    spect = log_mel(waveform)
    prediction = split_predict_aggregate(spect, chunk_size, "keep_first", model)
    duration = len(signal) / 22050
    beats = np.flatnonzero(prediction.beat_mask.cpu().numpy()) / 50.0
    downbeats = np.flatnonzero(prediction.downbeat_mask.cpu().numpy()) / 50.0
    return beats[beats < duration], downbeats[downbeats < duration]


def predict_file(
    model: ExploreThis,
    audio_path: str,
    chunk_size: int = 1500,
    *,
    log_mel: LogMelSpect | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Load audio and return beats and downbeats in seconds."""
    signal, sample_rate = load_audio(audio_path)
    return predict_audio(model, signal, sample_rate, chunk_size, log_mel=log_mel)


def main():
    parser = argparse.ArgumentParser(description="Explore This! beat and downbeat inference")
    parser.add_argument("audio", help="Input audio file")
    parser.add_argument("--checkpoint", required=True, help="Local model checkpoint")
    parser.add_argument("--output", required=True, help="Output .beats TSV path")
    parser.add_argument("--device", default="cpu", help="PyTorch device (cpu or cuda)")
    parser.add_argument("--chunk-size", type=int, default=1500, help="Frames per inference chunk")
    args = parser.parse_args()
    model = load_model(args.checkpoint, args.device)
    beats, downbeats = predict_file(model, args.audio, args.chunk_size)
    save_beat_tsv(beats, downbeats, args.output)


if __name__ == "__main__":
    main()
