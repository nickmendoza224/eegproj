# Path used get file names mne is library for EEG data. It can read many formats, including .edf files. The load_edf function uses mne to read the .edf file and returns a Recording object with the data, sampling rate, channel names, and file name.
# Recording is the data class container that holds the data " the blue print."

from pathlib import Path

import h5py
import mne

from .recording import Recording

H5_FS = 128   # Siena .h5 files: 1280 samples per 10 s window
DATA_DIR = Path.home() / "eeg-data" / "siena" / "data-label"

# H5_FS = 512   # FOR .H5 Files sampling rate for our .h5 files. NOT stored in the file - confirm it!
# DATA_DIR = Path.home() / "eeg-data"   # change to the folder that holds your .edf / .h5 files


def find_files(folder):
    """Every .edf and .h5 file inside a folder, sorted by name."""
    folder = Path(folder)
    return sorted(list(folder.glob("*.edf")) + list(folder.glob("*.h5")))

##################################################################################################################

# This grabs the file path such as /tmp/abc123/PN00-1.edf.
#loads it into mne, which reads the .edf file and returns a raw object. The raw object has the data, sampling rate, channel names, and file name. The function then creates a Recording object with these pieces of information and returns it
def load_edf(path):
    raw = mne.io.read_raw_edf(path, preload=True, verbose="ERROR")
    
    #filling in the fields from the recording.py  data class.
    return Recording(
        data=raw.get_data(),
        fs=raw.info["sfreq"],
        ch_names=raw.ch_names,
        name=Path(path).name,
    )
# Prints everything inside an .h5 file so we can see what the data is called.
def inspect_h5(path):
    def show(name, obj):
        print(name, obj)
        for key, value in obj.attrs.items():
            print("    @", key, "=", value)

    with h5py.File(path, "r") as f:
        print("file-level labels:", dict(f.attrs))
        f.visititems(show)

# More geneeric place holder loader
# same thing as load_edf but for a .h5 file. It opens the .h5 file, reads the data, sampling rate, channel names, and file name, and returns a Recording object with these pieces of information.
# def load_h5(path):
#     with h5py.File(path, "r") as f:
#         data = f["SIGNAL_NAME"][()]
#         fs = f.attrs["RATE_NAME"]
#         ch_names = list(f["CHANNELS_NAME"][()])

#     return Recording(
#         data=data,
#         fs=fs,
#         ch_names=ch_names,
#         name=Path(path).name,
#     )
#################################
#H5 LOADER FUNCTINOS


#Does what 37-49 however less flexible 
def load_h5(path):
    with h5py.File(path, "r") as f:
        data = f["data"][()]          # epochs x channels x samples Similar to line 40 however with a bigger scope
        labels = f["labelper"][()]    # one value per epoch

    n_channels = data.shape[1]
    return Recording(
        data=data,                      
        fs=H5_FS,
        ch_names=[f"ch{i}" for i in range(n_channels)],
        name=Path(path).name,
        labels=labels,
    )


def load_any(path):
    suffix = Path(path).suffix.lower()
    if suffix == ".edf":
        return load_edf(path)
    if suffix == ".h5":
        return load_h5(path)
    raise ValueError(f"Don't know how to read {suffix} files")