# EEG Seizure Detection with Anomaly Detectors (CSci 198, Fall 2026)

Saul Mendoza, California State University, Fresno. Supervised by Dr. Hubert Cecotti.

Seizures are rare, so instead of training a classifier on them, each detector
learns what **normal** EEG (electroencephalogram) looks like and raises an alarm
when an epoch departs from it.

## Results (Siena Scalp EEG, 41 recordings, 14 patients)

| Detector | Training | Seizures caught | False alarms / hour | Mean AUROC |
|---|---|---|---|---|
| Riemannian distance | first 10 min of each recording | 34 / 47 | 64.4 | 0.773 |
| Isolation forest | first 10 min of each recording | 39 / 47 | 46.3 | 0.813 |
| Isolation forest | leave one patient out | 9 / 47 | 4.3 | 0.796 |

AUROC = area under the receiver operating characteristic curve (0.5 = chance, 1.0 = perfect).
A seizure counts as caught if any of its 10 s epochs is above the threshold.
Per-recording threshold = mu + 3 sigma of the training scores; cross-patient
threshold = 99th percentile of the training scores.

Full numbers: `results/*.csv` and `results/summary.md`. Figures: `results/figures/`.

## Project layout

```
main.py               load every recording and print a one-line summary
run_experiments.py    run both detectors on all recordings, write results + figures
app.py                Streamlit app: upload a file, pick a detector, see scores
evaluate.py           seizures caught, false alarms per hour, AUROC

eeg_io/               loading data
  loaders.py          .h5 (Siena, Dr. Cecotti's format) and .edf loaders, DATA_DIR
  recording.py        Recording: data, sampling rate, channels, labels
  chbmit.py           reads seizure times from CHB-MIT summary files

features/             turning epochs into numbers
  covariance.py       19 x 19 covariance matrix per epoch (input to Riemann)
  bandpower.py        log power in 5 bands x 19 channels (input to isolation forest)
  extract.py          log power per channel (used by app.py)
  standardize.py      cut long recordings into epochs, label them

detectors/            every detector has fit(normal_data) and score(data)
  gaussian.py         single Gaussian, Mahalanobis distance
  gmm.py              Gaussian mixture fit by EM (expectation-maximization)
  parzen.py           Parzen window density
  nn_ratio.py         nearest-neighbor distance ratio
  riemann.py          Riemannian (Karcher) mean + affine-invariant distance, numpy only
  iforest.py          isolation forest (scikit-learn) baseline
  riemann_by_hand.py  step-by-step exercise with a checker against pyRiemann
```

## How to run

```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python main.py /path/to/siena/data-label            # check the data loads
python run_experiments.py /path/to/siena/data-label # results + figures (about 1 min after first run)
streamlit run app.py                                # interactive app
```

The EEG data (about 10 GB of .h5 files) is not included. Set `DATA_DIR` in
`eeg_io/loaders.py` or pass the folder on the command line.

## Method

1. **Data**: Siena .h5 files, 10 s epochs, 19 channels, 128 Hz; `labelper` = fraction of each epoch that is seizure.
2. **Riemannian detector**: band-pass 1-40 Hz, covariance per epoch, Riemannian mean of the training epochs, score = distance of each epoch to that mean.
3. **Isolation forest**: log band power (delta, theta, alpha, beta, gamma) per channel, 200 trees.
4. **Protocols**: (a) per recording, train on the first 10 minutes (seizure-free in all 41 recordings), test on the rest; (b) cross-patient, train on the normal epochs of 13 patients, test on the 14th.

## Authorship

The loaders, `main.py`, `app.py` and the Gaussian, GMM, Parzen and nearest-neighbor
detectors are my own work. 

AI HELP

`detectors/riemann.py`, `detectors/iforest.py`,
`features/covariance.py`, `features/bandpower.py`, `evaluate.py` and
`run_experiments.py` were written with the help of Claude (an AI assistant);
the Riemannian mean and distance were checked against pyRiemann (agreement to 1e-10).
