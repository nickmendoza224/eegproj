"""Run the Riemannian detector and the isolation-forest baseline on every
Siena recording and write the results + poster figures.

    python run_experiments.py                     # uses DATA_DIR from eeg_io/loaders.py
    python run_experiments.py /path/to/data-label

Steps
  1. prepare  : load each .h5 once, compute covariances + band power, cache them
  2. experiment A (same protocol for both detectors, per recording):
       train on the first 10 min (must be seizure-free), threshold = mu + 3 sigma
       of the training scores, evaluate on the rest of the recording
  3. experiment B (isolation forest, cross-patient):
       leave one patient out, train on normal epochs of the other 13 patients
  4. write results/*.csv, results/summary.md and results/figures/*.png
"""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from detectors.iforest import IsolationForestDetector
from detectors.riemann import RiemannDetector
from eeg_io.loaders import DATA_DIR, find_files, load_h5
from evaluate import EPOCH_SEC, evaluate, pool
from features.bandpower import band_power
from features.covariance import covariances

TRAIN_MIN = 10                                   # minutes of each recording used for training
N_TRAIN = int(TRAIN_MIN * 60 / EPOCH_SEC)        # = 60 epochs
K = 3.0                                          # threshold = mu + K * sigma
RESULTS = Path("results")
FIGS = RESULTS / "figures"


def patient_of(name):                            # "05_PN05-2.h5" -> "PN05"
    return name.split("_")[1].split("-")[0]


# ------------------------------------------------------------------ 1. prepare
def prepare(data_dir):
    """Covariances + band power for every recording, cached next to the data."""
    cache = Path(data_dir).parent / "cache"
    cache.mkdir(exist_ok=True)
    recs = {}
    for path in find_files(data_dir):
        f = cache / (path.stem + ".npz")
        if not f.exists():
            rec = load_h5(path)
            np.savez(f, covs=covariances(rec), bp=band_power(rec), labels=rec.labels)
            print(f"  prepared {path.name}", flush=True)
        z = np.load(f)
        recs[path.name] = {"covs": z["covs"], "bp": z["bp"], "labels": z["labels"]}
    return recs


# ------------------------------------------------------------------ 2. experiment A
def per_recording(recs):
    by_det = {"riemann": defaultdict(list), "iforest": defaultdict(list)}
    timelines, skipped = {}, []
    for name, r in recs.items():
        lab = r["labels"]
        if len(lab) <= N_TRAIN + 1:
            skipped.append((name, "shorter than the training segment")); continue
        if (lab[:N_TRAIN] > 0).any():
            skipped.append((name, f"seizure inside the first {TRAIN_MIN} min")); continue

        test_lab = lab[N_TRAIN:]
        # Riemann: covariance matrices
        rd = RiemannDetector(k=K).fit(r["covs"][:N_TRAIN])
        r_scores = rd.score(r["covs"][N_TRAIN:])
        by_det["riemann"][patient_of(name)].append(evaluate(r_scores, rd.threshold, test_lab))

        # Isolation forest: band-power features, same split, same threshold rule
        fd = IsolationForestDetector().fit(r["bp"][:N_TRAIN])
        train_s = fd.score(r["bp"][:N_TRAIN])
        f_thr = train_s.mean() + K * train_s.std(ddof=1)
        f_scores = fd.score(r["bp"][N_TRAIN:])
        by_det["iforest"][patient_of(name)].append(evaluate(f_scores, f_thr, test_lab))

        timelines[name] = (test_lab, r_scores, rd.threshold, f_scores, f_thr)
        print(f"  {name:18s} riemann {by_det['riemann'][patient_of(name)][-1]['caught']}/"
              f"{by_det['riemann'][patient_of(name)][-1]['events']}  "
              f"iforest {by_det['iforest'][patient_of(name)][-1]['caught']}/"
              f"{by_det['iforest'][patient_of(name)][-1]['events']}", flush=True)

    rows = {det: [pool(parts, patient=p, recordings=len(parts))
                  for p, parts in sorted(d.items())] for det, d in by_det.items()}
    return rows, timelines, skipped


# ------------------------------------------------------------------ 3. experiment B
def cross_patient(recs, max_train=20000, seed=0):
    rng = np.random.default_rng(seed)
    patients = sorted({patient_of(n) for n in recs})
    rows = []
    for held_out in patients:
        train = np.concatenate([r["bp"][r["labels"] == 0] for n, r in recs.items()
                                if patient_of(n) != held_out])
        if len(train) > max_train:                         # subsample for speed
            train = train[rng.choice(len(train), max_train, replace=False)]
        det = IsolationForestDetector().fit(train)
        thr = np.percentile(det.score(train), 99)          # 1% of normal training epochs alarm
        parts = [evaluate(det.score(r["bp"]), thr, r["labels"])
                 for n, r in recs.items() if patient_of(n) == held_out]
        rows.append(pool(parts, patient=held_out, recordings=len(parts)))
        print(f"  held out {held_out}: AUROC {rows[-1]['auroc']}", flush=True)
    return rows


# ------------------------------------------------------------------ 4. output
def overall(rows):
    ev, ca = sum(r["events"] for r in rows), sum(r["caught"] for r in rows)
    fa, hrs = sum(r["false_alarms"] for r in rows), sum(r["normal_hours"] for r in rows)
    au = np.nanmean([r["auroc"] for r in rows])
    return {"caught": ca, "events": ev, "fa_per_hour": fa / hrs, "mean_auroc": au, "hours": hrs}


def write_csv(rows, path):
    import csv
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def figures(rows_a, timelines):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # (1) per-patient AUROC, both detectors, same protocol
    pts = [r["patient"] for r in rows_a["riemann"]]
    x = np.arange(len(pts))
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(x - 0.2, [r["auroc"] for r in rows_a["riemann"]], 0.4, label="Riemannian distance")
    ax.bar(x + 0.2, [r["auroc"] for r in rows_a["iforest"]], 0.4, label="Isolation forest")
    ax.axhline(0.5, color="gray", ls="--", lw=1, label="chance")
    ax.set_xticks(x, pts, rotation=45); ax.set_ylim(0, 1); ax.set_ylabel("AUROC")
    ax.set_title("Per-patient AUROC (trained on first 10 min of each recording)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
    fig.tight_layout(); fig.savefig(FIGS / "auroc_per_patient.png", dpi=200)
    plt.close(fig)

    # (2) example timelines: recordings where Riemann separates seizures best
    best = sorted(timelines, key=lambda n: -_auroc(timelines[n][0], timelines[n][1]))[:3]
    for name in best:
        lab, rs, rthr, fs, fthr = timelines[name]
        minutes = (np.arange(len(lab)) * EPOCH_SEC + TRAIN_MIN * 60) / 60
        fig, axes = plt.subplots(2, 1, figsize=(11, 5), sharex=True)
        for ax, s, thr, title in [(axes[0], rs, rthr, "Riemannian distance to normal mean"),
                                  (axes[1], fs, fthr, "Isolation-forest anomaly score")]:
            for a, b in _runs(lab > 0):
                ax.axvspan(minutes[a], minutes[b - 1] + EPOCH_SEC / 60, color="orange", alpha=0.35)
            ax.plot(minutes, s, lw=0.8)
            ax.axhline(thr, color="red", ls="--", lw=1, label="threshold (mu + 3 sigma)")
            ax.set_title(title, fontsize=10); ax.legend(loc="upper right", fontsize=8)
        axes[1].set_xlabel("minutes into recording (orange = labelled seizure)")
        fig.suptitle(name.replace(".h5", "")); fig.tight_layout()
        fig.savefig(FIGS / f"timeline_{name.replace('.h5', '')}.png", dpi=200); plt.close(fig)


def _auroc(lab, s):
    from sklearn.metrics import roc_auc_score
    y = lab > 0
    return roc_auc_score(y, s) if 0 < y.sum() < len(y) else 0


def _runs(mask):
    d = np.diff(np.r_[0, mask.astype(int), 0])
    return zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1))


def main():
    data_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else DATA_DIR
    FIGS.mkdir(parents=True, exist_ok=True)

    print("1. preparing features ...")
    recs = prepare(data_dir)
    print(f"   {len(recs)} recordings, {len({patient_of(n) for n in recs})} patients")

    print("2. per-recording protocol (Riemann vs isolation forest) ...")
    rows_a, timelines, skipped = per_recording(recs)
    print("3. cross-patient isolation forest (leave one patient out) ...")
    rows_b = cross_patient(recs)

    write_csv(rows_a["riemann"], RESULTS / "riemann_per_recording.csv")
    write_csv(rows_a["iforest"], RESULTS / "iforest_per_recording.csv")
    write_csv(rows_b, RESULTS / "iforest_cross_patient.csv")
    figures(rows_a, timelines)

    lines = ["# Results", "",
             f"Data: {len(recs)} Siena recordings, 14 patients, 10 s epochs, 19 channels, 128 Hz.", "",
             "| Detector | Protocol | Seizures caught | False alarms / h | Mean AUROC |",
             "|---|---|---|---|---|"]
    for label, rows, proto in [("Riemannian distance", rows_a["riemann"], f"per recording, first {TRAIN_MIN} min"),
                               ("Isolation forest", rows_a["iforest"], f"per recording, first {TRAIN_MIN} min"),
                               ("Isolation forest", rows_b, "cross-patient (leave one patient out)")]:
        o = overall(rows)
        lines.append(f"| {label} | {proto} | {o['caught']}/{o['events']} | "
                     f"{o['fa_per_hour']:.2f} | {o['mean_auroc']:.3f} |")
    lines += ["", f"Threshold: per recording = mu + {K:g} sigma of training scores; "
              "cross-patient = 99th percentile of training scores.",
              f"Skipped {len(skipped)} recording(s) in the per-recording protocol:"]
    lines += [f"- {n}: {why}" for n, why in skipped]
    (RESULTS / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
