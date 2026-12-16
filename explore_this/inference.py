import argparse
import inspect

import numpy as np
import torch
import torch.nn.functional as F
from torchaudio.functional import resample

from explore_this.model.beat_tracker import ExploreThis, ModelOutput
from explore_this.preprocessing import FPS, N_FFT, SAMPLE_RATE, LogMelSpect, load_audio
from explore_this.utils import replace_state_dict_key, save_beat_tsv


def load_checkpoint(checkpoint_path: str) -> dict:
    """Load a trusted checkpoint on CPU."""
    return torch.load(checkpoint_path, map_location="cpu", weights_only=False)


def load_model(checkpoint_path: str, device: str | torch.device = "cpu") -> ExploreThis:
    """Load a model on the inference device."""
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
            key.removeprefix("model."): value
            for key, value in state_dict.items()
            if key.startswith("model.")
        }
    model.load_state_dict(state_dict, strict=True)
    return model.to(device).eval()


def split_piece(spect: torch.Tensor, chunk_size: int, overlap: int, reverse=False):
    """Yield padded chunks and their starting frames."""
    stride = chunk_size - overlap
    starts = range(0, max(1, len(spect) - chunk_size + stride), stride)
    if reverse:
        starts = reversed(starts)
    for start in starts:
        chunk = spect[start : start + chunk_size]
        yield F.pad(chunk, (0, 0, 0, chunk_size - len(chunk))), start


@torch.inference_mode()
def split_predict_aggregate(
    spect: torch.Tensor,
    chunk_size: int | None,
    overlap_mode: str,
    model: ExploreThis,
    end_goal: str = "subgrid",
) -> ModelOutput:
    """Predict a spectrogram in overlapping, window-aligned chunks."""
    if spect.ndim != 2 or len(spect) == 0:
        raise ValueError("Expected a non-empty (time, mel bins) spectrogram")
    window = model.grid_processor.window_size
    if chunk_size is None:
        chunk_size = max(2 * window, (1500 // window) * window)
    if chunk_size < 2 * window or chunk_size % window:
        raise ValueError("chunk_size must be a multiple of the grid window and at least two windows long")
    if overlap_mode not in ("keep_first", "keep_last"):
        raise ValueError("Unknown overlap mode")
    if end_goal not in ("grid", "subgrid"):
        raise ValueError("end_goal must be 'grid' or 'subgrid'")
    if end_goal == "subgrid" and not model.use_subgrid:
        raise ValueError("Beat and downbeat prediction requires a subgrid checkpoint")

    model.eval()
    overlap = min(2 * window, chunk_size - window)
    trim = overlap // 4
    fields = ("grid_mask",)
    if end_goal == "subgrid":
        fields += ("beat_activation", "beat_mask", "downbeat_activation", "downbeat_mask")

    merged = {}
    for chunk, start in split_piece(spect, chunk_size, overlap, overlap_mode == "keep_first"):
        x = chunk.unsqueeze(0).float()
        if end_goal == "grid":
            pred = ModelOutput(grid_mask=model.grid_forward(model.pre_grid_forward(x)).mask)
        else:
            pred = model(x)

        left = trim if start else 0
        right = chunk_size - trim if start + chunk_size < len(spect) else len(spect) - start
        for name in fields:
            value = getattr(pred, name).squeeze(0)
            if name not in merged:
                merged[name] = value.new_empty((len(spect), *value.shape[1:]))
            merged[name][start + left : start + right] = value[left:right]

    return ModelOutput(**merged)


@torch.inference_mode()
def predict_audio(
    model: ExploreThis,
    signal: np.ndarray,
    sample_rate: int,
    chunk_size: int | None = None,
    *,
    log_mel: LogMelSpect | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return beat and downbeat times from mono or channels-last audio."""
    signal = np.asarray(signal)
    if signal.ndim not in (1, 2) or signal.size == 0 or sample_rate <= 0:
        raise ValueError("Expected non-empty audio and a positive sample rate")

    if np.issubdtype(signal.dtype, np.signedinteger):
        signal = signal.astype(np.float64) / -int(np.iinfo(signal.dtype).min)
    elif np.issubdtype(signal.dtype, np.unsignedinteger):
        midpoint = (int(np.iinfo(signal.dtype).max) + 1) / 2
        signal = (signal.astype(np.float64) - midpoint) / midpoint
    elif not np.issubdtype(signal.dtype, np.floating):
        raise ValueError("Expected floating-point audio or integer PCM samples")

    device = next(model.parameters()).device
    waveform = torch.as_tensor(
        np.ascontiguousarray(signal, dtype=np.float32), device=device
    )
    if waveform.ndim == 2:
        waveform = waveform.mean(dim=1)
    if not torch.isfinite(waveform).all():
        raise ValueError("Audio contains non-finite samples")
    if sample_rate != SAMPLE_RATE:
        waveform = resample(waveform, sample_rate, SAMPLE_RATE)

    duration = waveform.numel() / SAMPLE_RATE
    waveform = F.pad(waveform, (0, max(0, N_FFT // 2 + 1 - waveform.numel())))
    if log_mel is None:
        log_mel = LogMelSpect(device=device)
    spect = log_mel.to(device)(waveform)
    prediction = split_predict_aggregate(spect, chunk_size, "keep_first", model)
    beats = np.flatnonzero(prediction.beat_mask.cpu().numpy()) / FPS
    downbeats = np.flatnonzero(prediction.downbeat_mask.cpu().numpy()) / FPS
    return beats[beats < duration], downbeats[downbeats < duration]


def predict_file(
    model: ExploreThis,
    audio_path: str,
    chunk_size: int | None = None,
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
    parser.add_argument("--chunk-size", type=int, help="Frames per inference chunk")
    parser.add_argument("--mask-method", choices=("threshold", "viterbi"), default="threshold")
    parser.add_argument("--viterbi-transition-prob", type=float, default=0.3)
    args = parser.parse_args()
    model = load_model(args.checkpoint, args.device)
    if not model.use_subgrid:
        parser.error("Beat and downbeat prediction requires a subgrid checkpoint")
    model.subgrid_processor.mask_method = args.mask_method
    model.subgrid_processor.viterbi_transition_prob = args.viterbi_transition_prob
    beats, downbeats = predict_file(model, args.audio, args.chunk_size)
    save_beat_tsv(beats, downbeats, args.output)


if __name__ == "__main__":
    main()
