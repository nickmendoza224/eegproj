# eeg_io.recording is the data container maker. Since the .h5 /hdf files come with several pieces that belong together: signal, sampling rate, channels used and file name.
# recording.py defines a Recording class that holds all of these pieces together. It is used to pass around the data in a convenient way.

# The Recording is the box every loaded file goes into.  One long signal (what an EDF file gives you):
# EDF:  19 channels × 6,000,000 samples      ← one long strip
# H5:   924 pieces × 19 channels × 1280 samples   ← many short strips
#       + 924 labels (0 = normal, 1 = seizure)



# OLD VERSION FOR ONLY .EDF FILES
# from dataclasses import dataclass
# @dataclass
# class Recording:
#     data: object        # the EEG signal: channels x samples
#     fs: float           # sampling rate (samples per second)
#     ch_names: list      # electrode names, like "Fp1"
#     name: str           # the file name

#     def summary(self):
#         n_channels = self.data.shape[0]
#         minutes = self.data.shape[1] / self.fs / 60
#         return f"{self.name}: {n_channels} channels, {self.fs:g} Hz, {minutes:.1f} min"
#     # example of expected rsult PN00-1.edf: 35 channels, 512 Hz, 198.3 min


# NEW VERSION FOR BOTH .EDF AND .H5 FILES
from dataclasses import dataclass


@dataclass
class Recording:
    data: object            # EEG signal
    fs: float               # sampling rate (samples per second)
    ch_names: list          # electrode names
    name: str               # file name
    labels: object = None   # one value per epoch: fraction that is seizure (0 to 1)

    def summary(self):
        if self.data.ndim == 2:   # one long signal: channels x samples
            n_channels, n_samples = self.data.shape
            minutes = n_samples / self.fs / 60
            return f"{self.name}: {n_channels} channels, {self.fs:g} Hz, {minutes:.1f} min"

        # already cut into epochs: epochs x channels x samples
        n_epochs, n_channels, n_samples = self.data.shape
        epoch_sec = n_samples / self.fs
        minutes = n_epochs * epoch_sec / 60
        text = (f"{self.name}: {n_epochs} epochs, {n_channels} channels, "
                f"{epoch_sec:g} s each, {minutes:.1f} min")
        if self.labels is not None:
            n_seizure = int((self.labels > 0).sum())
            text += f", {n_seizure} seizure epochs"
        return text