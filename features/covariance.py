"""Turn each EEG epoch into a channels x channels covariance matrix
(the input for detectors/riemann.py)."""
import numpy as np
from scipy.signal import butter, sosfiltfilt


def bandpass(epochs, fs, lo=1.0, hi=40.0, order=4):
    """Zero-phase Butterworth band-pass along the samples axis.
    Removes slow drift (< 1 Hz) and high-frequency noise (> 40 Hz)."""
    sos = butter(order, [lo, hi], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, epochs, axis=-1)


def covariances(rec, band=(1.0, 40.0), shrink=0.01, chunk=256):
    """rec.data (epochs x channels x samples) -> (epochs x channels x channels).

    Per epoch:  center each channel, C = X X^T / (n - 1)   (same formula as cov_xy)
    shrink pulls C slightly toward a scaled identity so it is always invertible.
    Done in chunks so long recordings fit in memory.
    """
    out = []
    for i in range(0, len(rec.data), chunk):
        x = np.asarray(rec.data[i:i + chunk], dtype=np.float64)
        x = bandpass(x, rec.fs, *band)
        x = x - x.mean(axis=-1, keepdims=True)               # center each channel
        C = x @ np.swapaxes(x, -1, -2) / (x.shape[-1] - 1)   # covariance per epoch
        scale = np.trace(C, axis1=1, axis2=2) / C.shape[1]   # average variance
        out.append((1 - shrink) * C + shrink * scale[:, None, None] * np.eye(C.shape[1]))
    return np.concatenate(out)
