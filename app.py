
#Built in Python modules
import tempfile
from pathlib import Path

#Installed modules with pip
import numpy as np
import streamlit as st

#My own modules
from detectors import DETECTORS
from eeg_io import load_any, read_summary
from features import make_epochs, label_epochs, log_power
from features.standardize import EPOCH_SECONDS
st.title("EEG Seizure Detection")

#######################################################################################
#Front end for streamlit app.
# ---- controls in the left sidebar ----
ALGORITHM = st.sidebar.selectbox("Algorithm", list(DETECTORS))
TRAIN_MINUTES = st.sidebar.slider("Training minutes (normal EEG only)", 1, 20, 3)
ALPHA = st.sidebar.slider("Target false-alarm rate (alpha)", 0.01, 0.20, 0.05)

#Creates a object to be used Line 36 
files = st.file_uploader("Drop EEG files here", accept_multiple_files=True)

temp_folder = Path(tempfile.mkdtemp())
########################################################################################





# 1. Read any CHB-MIT summary files first.
#storing a dictionary for key -> Value ex "chb01_03.edf": [(2996, 3036)],
seizure_times = {}

for f in files:
    if f.name.endswith(".txt"):
        path = temp_folder / f.name     # Joining the temp folder path with the file name to create a new path for the summary file.
        path.write_bytes(f.getvalue())  #actually saving the summary
        seizure_times.update(read_summary(path))

# 2. Then load, score and plot each recording.
for f in files:
    if f.name.endswith(".txt"):
        continue
    st.subheader(f.name)    
    path = temp_folder / f.name
    path.write_bytes(f.getvalue())
    rec = make_epochs(load_any(path))
    if f.name in seizure_times:
        rec = label_epochs(rec, seizure_times[f.name])

    st.write(rec.summary())
    if rec.labels is None:
        continue

    # features: one row of numbers per epoch
    X = log_power(rec)

    # training set: the first few minutes, normal epochs only
    n_train = int(TRAIN_MINUTES * 60 / EPOCH_SECONDS)
    normal_early = np.where((np.arange(len(X)) < n_train) & (rec.labels == 0))[0]
    if len(normal_early) < 20:
        st.warning("Not enough normal epochs to train on. Raise 'Training minutes'.")
        continue

    # split them: 70% to fit the model, 30% held back to set the threshold
    split = int(0.7 * len(normal_early))
    fit_idx, val_idx = normal_early[:split], normal_early[split:]

    # fit the chosen detector and score every epoch
    model = DETECTORS[ALGORITHM]().fit(X[fit_idx])
    scores = model.score(X)

    # threshold: only ALPHA of the held-back normal epochs score above it
    threshold = np.percentile(scores[val_idx], 100 * (1 - ALPHA))
    flagged = scores > threshold

    # results, counted only on epochs the model never saw during training
    test = np.ones(len(X), dtype=bool)
    test[normal_early] = False
    n_seizure = int((rec.labels > 0).sum())
    caught = int((flagged & (rec.labels > 0)).sum())
    test_normal = test & (rec.labels == 0)
    false_alarms = int((flagged & test_normal).sum())
    st.write(f"**{ALGORITHM}** | seizure epochs flagged: {caught} of {n_seizure} | "
             f"false alarms: {false_alarms} of {int(test_normal.sum())} unseen normal epochs")

    # scores can be negative (-log p), so use a log scale that keeps the sign
    def signed_log(v):
        return np.sign(v) * np.log10(1 + np.abs(v))

    left, right = st.columns(2)
    left.caption("Seizure labels")
    left.line_chart(rec.labels)
    right.caption(f"{ALGORITHM} score vs threshold")
    right.line_chart({"score": signed_log(scores),
                      "threshold": np.full(len(scores), signed_log(threshold))})
