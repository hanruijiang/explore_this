import numpy as np
import torch
import torchaudio


def load_audio(path):
    """Read mono or channels-last float64 audio and its sample rate."""
    try:
        waveform, samplerate = torchaudio.load(path, channels_first=False)
    except Exception:
        import soundfile as sf

        return sf.read(path, dtype="float64")

    waveform = waveform.numpy()
    if waveform.ndim == 2 and waveform.shape[1] == 1:
        waveform = waveform[:, 0]
    return np.asarray(waveform, dtype=np.float64), samplerate


class LogMelSpect(torch.nn.Module):
    def __init__(
        self,
        sample_rate=22050,
        n_fft=1024,
        hop_length=441,
        f_min=30,
        f_max=11000,
        n_mels=128,
        mel_scale="slaney",
        normalized="frame_length",
        power=1,
        log_multiplier=1000,
        device="cpu",
    ):
        super().__init__()
        self.spect_class = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            f_min=f_min,
            f_max=f_max,
            n_mels=n_mels,
            mel_scale=mel_scale,
            normalized=normalized,
            power=power,
        ).to(device)
        self.log_multiplier = log_multiplier

    def forward(self, x):
        """Convert a mono waveform to a (time, mel bins) log-mel spectrogram."""
        return torch.log1p(self.log_multiplier * self.spect_class(x).T)
