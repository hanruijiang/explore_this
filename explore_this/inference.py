import argparse
import inspect

import numpy as np
import soxr
import torch
import torch.nn.functional as F

from explore_this.model.beat_tracker import ExploreThis, ModelOutput

from explore_this.model.grid import GridOutput
from explore_this.preprocessing import LogMelSpect, load_audio
from explore_this.utils import replace_state_dict_key, save_beat_tsv


def load_checkpoint(checkpoint_path: str, device: str | torch.device = "cpu") -> dict:
    """
    Load a ExploreThis checkpoint as a dictionary.

    Args:
        checkpoint_path (str): The path to the checkpoint.
        device (torch.device or str): The device to load the model on.

    Returns:
        dict: The loaded checkpoint dictionary.
    """
    try:
        # try interpreting as local file name
        weights_only = {"weights_only": False} if torch.__version__ >= "2" else {}
        return torch.load(checkpoint_path, map_location=device, **weights_only)
    except FileNotFoundError:
        raise ValueError(
            "Could not load the checkpoint given the provided name",
            checkpoint_path,
        )


def load_model(checkpoint_path: str, device: str | torch.device = "cpu") -> ExploreThis:
    """
    Load a ExploreThis model from a checkpoint.

    Args:
        checkpoint_path (str): The path to the checkpoint.
        device (torch.device or str): The device to load the model on.

    Returns:
        ExploreThis: The loaded model.
    """
    if checkpoint_path is not None:
        checkpoint = load_checkpoint(checkpoint_path, device)
        # Retrieve the model hyperparameters as it could be the small model
        hparams = checkpoint["hyper_parameters"]
        # Filter only those hyperparameters that apply to the model itself
        hparams = {
            k: v
            for k, v in hparams.items()
            if k in set(inspect.signature(ExploreThis).parameters)
        }
        # Grid-only Lightning checkpoints do not store use_subgrid explicitly.
        if "use_subgrid" not in hparams:
            hparams["use_subgrid"] = (
                checkpoint["hyper_parameters"].get("training_type") != "grid"
            )
        model = ExploreThis(**hparams)
        # The PLExploreThis (LightningModule) state_dict contains the ExploreThis
        # state_dict under the "model." prefix; remove the prefix to load it
        state_dict = replace_state_dict_key(dict(checkpoint["state_dict"]), "_orig_mod.", "")
        if any(key.startswith("model.") for key in state_dict):
            state_dict = {
                key[len("model."):]: value
                for key, value in state_dict.items()
                if key.startswith("model.")
            }
        model.load_state_dict(state_dict)
    else:
        model = ExploreThis()
    return model.to(device).eval()


def zeropad(spect: torch.Tensor, left: int = 0, right: int = 0):
    """
    Pads a tensor spectrogram matrix of shape (time x bins) with `left` frames in the beginning and `right` frames in the end.
    """
    if left == 0 and right == 0:
        return spect
    else:
        return F.pad(spect, (0, 0, left, right), "constant", 0)


def split_piece(
    spect: torch.Tensor,
    chunk_size: int,
    border_size: int = 0,
    avoid_short_end: bool = True,
):
    """
    Split a tensor spectrogram matrix of shape (time x bins) into time chunks of `chunk_size` and return the chunks and starting positions.
    The `border_size` is the number of frames assumed to be discarded in the predictions on either side (since the model was not trained on the input edges due to the max-pool in the loss).
    To cater for this, the first and last chunk are padded by `border_size` on the beginning and end, respectively, and consecutive chunks overlap by `border_size`.
    If `avoid_short_end` is true, the last chunk start is shifted left to ends at the end of the piece, therefore the last chunk can potentially overlap with previous chunks more than border_size, otherwise it will be a shorter segment.
    If the piece is shorter than `chunk_size`, avoid_short_end is ignored and the piece is returned as a single shorter chunk.

    Args:
        spect (torch.Tensor): The input spectrogram tensor of shape (time x bins).
        chunk_size (int): The size of the chunks to produce.
        border_size (int, optional): The size of the border to overlap between chunks. Defaults to 6.
        avoid_short_end (bool, optional): If True, the last chunk is shifted left to end at the end of the piece. Defaults to True.
    """
    # generate the start and end indices
    starts = np.arange(
        -border_size, len(spect) - border_size, chunk_size - 2 * border_size
    )
    if avoid_short_end and len(spect) > chunk_size - 2 * border_size:
        # if we avoid short ends, move the last index to the end of the piece - (chunk_size - border_size)
        starts[-1] = len(spect) - (chunk_size - border_size)
    # generate the chunks

    chunks = [
        zeropad(
            spect[max(start, 0) : min(start + chunk_size, len(spect))],
            left=max(0, -start),
            right=max(0, min(border_size, start + chunk_size - len(spect))),
        )
        for start in starts
    ]

    if chunks[-1].shape[0] < chunk_size:
        chunks[-1] = zeropad(chunks[-1], right=chunk_size - chunks[-1].shape[0])

    return chunks, starts


def aggregate_tensor(
    chunks: list[torch.Tensor],
    starts,
    full_size: int,
    chunk_size: int,
    device: str | torch.device,
    overlap_mode: str = "keep_last",
) -> torch.Tensor:
    res = torch.zeros(
        size=(max(chunk_size, full_size), *chunks[0].shape[1:]),
        device=device,
        dtype=chunks[0].dtype,
    )

    if overlap_mode == "keep_first":
        # process in reverse order, so predictions of earlier excerpts overwrite later ones
        chunks = reversed(list(chunks))  # type: ignore
        starts = reversed(list(starts))

    for start, chunk in zip(starts, chunks):
        res[start : start + chunk_size] = chunk

    return res[:full_size]


@torch.inference_mode()
def split_predict_aggregate(
    spect: torch.Tensor,
    chunk_size: int,
    overlap_mode: str,
    model: ExploreThis,
    end_goal: str = "subgrid",  # grid or subgrid
) -> ModelOutput:
    """
    Function for pieces that are longer than the training length of the model.
    Split the input piece into chunks, run the model on them, and aggregate the predictions.
    The spect is supposed to be a torch tensor of shape (time x bins), i.e., unbatched, and the output is also unbatched.

    Args:
        spect (torch.Tensor): the input piece
        chunk_size (int): the length of the chunks
        border_size (int): the size of the border that is discarded from the predictions
        overlap_mode (str): how to handle overlaps between chunks
        model (torch.nn.Module): the model to run

    Returns:
        dict: the model framewise predictions for the hole piece as a dictionary containing 'beat' and 'downbeat' predictions.
    """
    if spect.ndim != 2 or spect.shape[0] == 0:
        raise ValueError("Expected a non-empty (time, mel bins) spectrogram")
    if chunk_size <= 0 or chunk_size % model.grid_processor.window_size:
        raise ValueError("chunk_size must be a positive multiple of the grid window size")
    if overlap_mode not in ("keep_first", "keep_last"):
        raise ValueError("Unknown overlap mode")
    if end_goal not in ("grid", "subgrid"):
        raise ValueError("end_goal must be 'grid' or 'subgrid'")
    if end_goal == "subgrid" and not model.use_subgrid:
        raise ValueError("This checkpoint contains only the grid model; use end_goal='grid'")
    # split the piece into chunks
    chunks, starts = split_piece(spect, chunk_size, border_size=0, avoid_short_end=True)

    if end_goal == "grid":
        # run the model
        pred_grid_chunks: list[GridOutput] = [
            model.grid_forward(model.pre_grid_forward(chunk.unsqueeze(0).float()))[
                0
            ].squeeze(0)
            for chunk in chunks
        ]

        g_mask: torch.Tensor = aggregate_tensor(
            chunks=[p.mask for p in pred_grid_chunks],
            starts=starts,  # type: ignore
            full_size=spect.shape[0],
            chunk_size=chunk_size,
            device=spect.device,
            overlap_mode=overlap_mode,
        )
        return ModelOutput(
            grid_features=None,  # type: ignore
            grid_activations=None,  # type: ignore
            grid_mask=g_mask,
            subgrid_features=None,
            beat_activation=None,
            beat_mask=None,
            downbeat_activation=None,
            downbeat_mask=None,
        )

    pred_chunks: list[ModelOutput] = [
        model.forward(chunk.unsqueeze(0).float()).squeeze(0) for chunk in chunks
    ]

    def aggregate(x):
        return aggregate_tensor(
            chunks=[getattr(p, x) for p in pred_chunks],  # type: ignore
            starts=starts,  # type: ignore
            full_size=spect.shape[0],
            chunk_size=chunk_size,
            device=spect.device,
            overlap_mode=overlap_mode,
        )

    return ModelOutput(
        grid_features=None,  # type: ignore
        grid_activations=None,  # type: ignore
        grid_mask=aggregate("grid_mask"),
        subgrid_features=None,  # type: ignore
        beat_activation=aggregate("beat_activation"),
        beat_mask=aggregate("beat_mask"),
        downbeat_activation=aggregate("downbeat_activation"),
        downbeat_mask=aggregate("downbeat_mask"),
    )


@torch.inference_mode()
def predict_audio(
    model: ExploreThis,
    signal: np.ndarray,
    sample_rate: int,
    chunk_size: int = 1500,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (beats, downbeats) in seconds from mono or channels-last audio."""
    if not model.use_subgrid:
        raise ValueError("Beat and downbeat prediction requires a full subgrid checkpoint")
    signal = np.asarray(signal)
    if signal.ndim == 2:
        signal = signal.mean(axis=1)
    if signal.ndim != 1 or signal.size == 0 or sample_rate <= 0:
        raise ValueError("Expected non-empty mono or channels-last audio and a positive sample rate")
    if sample_rate != 22050:
        signal = soxr.resample(signal, sample_rate, 22050)
    device = next(model.parameters()).device
    waveform = torch.as_tensor(signal, dtype=torch.float32, device=device)
    # Reflect padding in the mel transform needs more than n_fft / 2 samples.
    if waveform.numel() <= 512:
        waveform = F.pad(waveform, (0, 513 - waveform.numel()))
    spect = LogMelSpect(device=device)(waveform)
    model.eval()
    prediction = split_predict_aggregate(
        spect, chunk_size, "keep_first", model
    )
    duration = len(signal) / 22050
    beats = np.flatnonzero(prediction.beat_mask.cpu().numpy()) / 50.0
    downbeats = np.flatnonzero(prediction.downbeat_mask.cpu().numpy()) / 50.0
    return beats[beats < duration], downbeats[downbeats < duration]


def predict_file(
    model: ExploreThis, audio_path: str, chunk_size: int = 1500
) -> tuple[np.ndarray, np.ndarray]:
    """Load audio and return (beats, downbeats) in seconds."""
    signal, sample_rate = load_audio(audio_path)
    return predict_audio(model, signal, sample_rate, chunk_size)


def main():
    parser = argparse.ArgumentParser(description="Explore This! beat and downbeat inference")
    parser.add_argument("audio", help="Input audio file")
    parser.add_argument("--checkpoint", required=True, help="Trusted local model checkpoint")
    parser.add_argument("--output", required=True, help="Output .beats TSV path")
    parser.add_argument("--device", default="cpu", help="PyTorch device (e.g. cpu or cuda)")
    parser.add_argument("--chunk-size", type=int, default=1500, help="Frames per inference chunk")
    args = parser.parse_args()
    model = load_model(args.checkpoint, args.device)
    beats, downbeats = predict_file(model, args.audio, args.chunk_size)
    save_beat_tsv(beats, downbeats, args.output)


if __name__ == "__main__":
    main()
