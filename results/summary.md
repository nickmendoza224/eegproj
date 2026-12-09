# Results

Data: 41 Siena recordings, 14 patients, 10 s epochs, 19 channels, 128 Hz.

| Detector | Protocol | Seizures caught | False alarms / h | Mean AUROC |
|---|---|---|---|---|
| Riemannian distance | per recording, first 10 min | 34/47 | 64.38 | 0.773 |
| Isolation forest | per recording, first 10 min | 39/47 | 46.32 | 0.813 |
| Isolation forest | cross-patient (leave one patient out) | 9/47 | 4.29 | 0.796 |

Threshold: per recording = mu + 3 sigma of training scores; cross-patient = 99th percentile of training scores.
Skipped 0 recording(s) in the per-recording protocol:
