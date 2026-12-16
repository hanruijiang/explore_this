import soundfile as sf
import torch
import torchaudio

SAMPLE_RATE = 22050
N_FFT = 1024
HOP_LENGTH = 441
N_MELS = 128
FPS = SAMPLE_RATE / HOP_LENGTH


def load_audio(path):
    """Read mono or channels-last audio and its sample rate."""
    return sf.read(path, dtype="float32")


class LogMelSpect(torch.nn.Module):
    def __init__(self, device="cpu"):
        super().__init__()
        self.spect_class = torchaudio.transforms.MelSpectrogram(
            sample_rate=SAMPLE_RATE,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH,
            f_min=30,
            f_max=11000,
            n_mels=N_MELS,
            mel_scale="slaney",
            normalized="frame_length",
            power=1,
        ).to(device)

    def forward(self, x):
        """Convert mono audio to a (time, mel bins) log-mel spectrogram."""
        return torch.log1p(1000 * self.spect_class(x).T)
