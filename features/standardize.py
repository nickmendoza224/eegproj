from dataclasses import replace

import numpy as np

EPOCH_SECONDS = 2.5   # the standard epoch length for every dataset


def make_epochs(rec, seconds=EPOCH_SECONDS):
    # Siena files are already in epochs, so leave them alone.
    if rec.data.ndim == 3:
        return rec

    samples_per_epoch = int(seconds * rec.fs)       #2.5 x 256 = 640 samples per epoch
    n_channels, n_samples = rec.data.shape          #23, 921,600
    n_epochs = n_samples // samples_per_epoch       #921,600 // 640 = 1440 epochs


    #trims and then tranposes the data into epochs x channels x samples
    usable = rec.data[:, : n_epochs * samples_per_epoch]
    epochs = usable.reshape(n_channels, n_epochs, samples_per_epoch)
    epochs = epochs.transpose(1, 0, 2)

    return replace(rec, data=epochs)


def label_epochs(rec, seizures, seconds=EPOCH_SECONDS):
    n_epochs = rec.data.shape[0]
    epoch_starts = np.arange(n_epochs) * seconds     # 0, 2.5, 5.0, ...
    epoch_ends = epoch_starts + seconds

    labels = np.zeros(n_epochs)                      # start with all normal
    for start, end in seizures:
        overlap = np.minimum(epoch_ends, end) - np.maximum(epoch_starts, start)
        overlap = np.clip(overlap, 0, None)
        labels += overlap / seconds                  # fraction of the epoch that's seizure

    return replace(rec, labels=labels)