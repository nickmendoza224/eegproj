"""Log band power per channel: the feature vector for the isolation forest."""
import numpy as np

BANDS = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 13),
         "beta": (13, 30), "gamma": (30, 45)}


def band_power(rec, chunk=256):
    """rec.data (epochs x channels x samples) -> (epochs x channels*5).

    For each epoch and channel: FFT -> power at each frequency -> sum inside
    each band -> log. 19 channels x 5 bands = 95 numbers per epoch.
    """
    n_samples = rec.data.shape[-1]
    freqs = np.fft.rfftfreq(n_samples, d=1 / rec.fs)
    masks = [(freqs >= lo) & (freqs < hi) for lo, hi in BANDS.values()]

    out = []
    for i in range(0, len(rec.data), chunk):
        x = np.asarray(rec.data[i:i + chunk], dtype=np.float64)
        x = x - x.mean(axis=-1, keepdims=True)
        power = np.abs(np.fft.rfft(x, axis=-1)) ** 2             # epochs x ch x freqs
        bands = np.stack([power[..., m].sum(axis=-1) for m in masks], axis=-1)
        out.append(np.log(bands + 1e-30).reshape(len(x), -1))   # epochs x (ch*5)
    return np.concatenate(out)
