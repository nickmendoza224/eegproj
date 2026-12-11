"""Run the Riemannian detector and the isolation-forest baseline on every
Siena recording and write the results + poster figures.

    python run_experiments.py                     # uses DATA_DIR from eeg_io/loaders.py
    python run_experiments.py /path/to/data-label

Steps
  1. prepare  : load each .h5 once, compute covariances + band power, cache them
  2. experiment A (same protocol for every detector in PER_RECORDING):
       train on the first 10 min (must be seizure-free), threshold = mu + 3 sigma
       of the training scores, evaluate on the rest of the recording
  3. experiment B (isolation forest, cross-patient):
       leave one patient out, train on normal epochs of the other 13 patients
  4. experiment C (settings sweeps, same protocol as A):
       K-centers with K = 1, 3, 5, 10; SVDD with kernel width 1, 2, 3, 5 x median distance
  5. write results/*.csv, results/summary.md and results/figures/*.png
"""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from detectors.iforest import IsolationForestDetector
from detectors.kcenters import KCentersDetector
from detectors.riemann import RiemannDetector
from detectors.svdd import SVDDDetector
from eeg_io.loaders import DATA_DIR, find_files, load_h5
from evaluate import EPOCH_SEC, evaluate, pool
from features.bandpower import band_power
from features.covariance import covariances

TRAIN_MIN = 10                                   # minutes of each recording used for training
N_TRAIN = int(TRAIN_MIN * 60 / EPOCH_SEC)        # = 60 epochs
K = 3.0                                          # threshold = mu + K * sigma
K_SWEEP = (1, 3, 5, 10)                          # K-centers: K values tried in experiment C
WIDTH_SWEEP = (1, 2, 3, 5)                       # SVDD: kernel width (x median distance) tried
RESULTS = Path("results")
FIGS = RESULTS / "figures"


# Detectors in experiment A: key, label for the table, how to build a fresh one,
# and which cached feature it reads ("covs" = covariance matrices, "bp" = band power).
# To add a detector: write it with fit() / score() and add one line here.
PER_RECORDING = [
    ("riemann",  "Riemannian distance", lambda: RiemannDetector(k=K),            "covs"),
    ("iforest",  "Isolation forest",    lambda: IsolationForestDetector(),       "bp"),
    ("kcenters", "K-centers (K = 5)",   lambda: KCentersDetector(n_centers=5),   "bp"),
    ("svdd",     "SVDD",                lambda: SVDDDetector(),                  "bp"),
]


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
def train_and_test(det, feats, labels):
    """The one protocol every detector gets, so the comparison is fair:
    fit on the first N_TRAIN epochs, threshold = mu + K sigma of the training
    scores, score the rest of the recording."""
    det.fit(feats[:N_TRAIN])
    train_s = det.score(feats[:N_TRAIN])
    thr = train_s.mean() + K * train_s.std(ddof=1)
    scores = det.score(feats[N_TRAIN:])
    return evaluate(scores, thr, labels[N_TRAIN:]), scores, thr


def usable(lab):
    """Why a recording can't be used in the per-recording protocol (None = fine)."""
    if len(lab) <= N_TRAIN + 1:
        return "shorter than the training segment"
    if (lab[:N_TRAIN] > 0).any():
        return f"seizure inside the first {TRAIN_MIN} min"
    return None


def per_recording(recs, detectors=PER_RECORDING):
    by_det = {key: defaultdict(list) for key, *_ in detectors}
    timelines, skipped = {}, []
    for name, r in recs.items():
        why = usable(r["labels"])
        if why:
            skipped.append((name, why)); continue

        runs, line = {}, f"  {name:18s}"
        for key, _, make, feat in detectors:
            res, scores, thr = train_and_test(make(), r[feat], r["labels"])
            by_det[key][patient_of(name)].append(res)
            runs[key] = (scores, thr)
            line += f" {key} {res['caught']}/{res['events']}"
        timelines[name] = (r["labels"][N_TRAIN:], runs)
        print(line, flush=True)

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


# ------------------------------------------------------------------ 4. experiment C
def sweep(recs, values, make, feat="bp"):
    """Experiment A protocol for one detector, once per setting value.
    make(v) builds a fresh detector for setting v. Returns {v: per-patient rows}."""
    out = {}
    for v in values:
        by_patient = defaultdict(list)
        for name, r in recs.items():
            if usable(r["labels"]):
                continue
            res, _, _ = train_and_test(make(v), r[feat], r["labels"])
            by_patient[patient_of(name)].append(res)
        out[v] = [pool(parts, patient=p, recordings=len(parts))
                  for p, parts in sorted(by_patient.items())]
        o = overall(out[v])
        print(f"  {v:>4}: caught {o['caught']}/{o['events']}, "
              f"{o['fa_per_hour']:.2f} false alarms / h, mean AUROC {o['mean_auroc']:.3f}", flush=True)
    return out


# ------------------------------------------------------------------ 5. output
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


def figures(rows_a, timelines, detectors=PER_RECORDING):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # (1) per-patient AUROC, every detector, same protocol
    pts = [r["patient"] for r in rows_a[detectors[0][0]]]
    x, w = np.arange(len(pts)), 0.8 / len(detectors)
    fig, ax = plt.subplots(figsize=(10, 4))
    for i, (key, label, *_) in enumerate(detectors):
        ax.bar(x + (i - (len(detectors) - 1) / 2) * w, [r["auroc"] for r in rows_a[key]], w, label=label)
    ax.axhline(0.5, color="gray", ls="--", lw=1, label="chance")
    ax.set_xticks(x, pts, rotation=45); ax.set_ylim(0, 1); ax.set_ylabel("AUROC")
    ax.set_title("Per-patient AUROC (trained on first 10 min of each recording)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=len(detectors) + 1)
    fig.tight_layout(); fig.savefig(FIGS / "auroc_per_patient.png", dpi=200)
    plt.close(fig)

    # (2) example timelines: recordings where Riemann separates seizures best
    first = detectors[0][0]
    best = sorted(timelines, key=lambda n: -_auroc(timelines[n][0], timelines[n][1][first][0]))[:3]
    for name in best:
        lab, runs = timelines[name]
        minutes = (np.arange(len(lab)) * EPOCH_SEC + TRAIN_MIN * 60) / 60
        fig, axes = plt.subplots(len(detectors), 1, figsize=(11, 2.5 * len(detectors)), sharex=True)
        for ax, (key, label, *_) in zip(axes, detectors):
            s, thr = runs[key]
            for a, b in _runs(lab > 0):
                ax.axvspan(minutes[a], minutes[b - 1] + EPOCH_SEC / 60, color="orange", alpha=0.35)
            ax.plot(minutes, s, lw=0.8)
            ax.axhline(thr, color="red", ls="--", lw=1, label="threshold (mu + 3 sigma)")
            ax.set_title(f"{label} score", fontsize=10); ax.legend(loc="upper right", fontsize=8)
        axes[-1].set_xlabel("minutes into recording (orange = labelled seizure)")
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

    print("2. per-recording protocol (" + ", ".join(k for k, *_ in PER_RECORDING) + ") ...")
    rows_a, timelines, skipped = per_recording(recs)
    print("3. cross-patient isolation forest (leave one patient out) ...")
    rows_b = cross_patient(recs)
    print("4a. K-centers: choice of K ...")
    rows_k = sweep(recs, K_SWEEP, lambda k: KCentersDetector(n_centers=k))
    print("4b. SVDD: kernel width (x median distance) ...")
    rows_w = sweep(recs, WIDTH_SWEEP, lambda f: SVDDDetector(width_factor=f))

    for key, *_ in PER_RECORDING:
        write_csv(rows_a[key], RESULTS / f"{key}_per_recording.csv")
    write_csv(rows_b, RESULTS / "iforest_cross_patient.csv")
    write_csv([{"K": k, **overall(rows)} for k, rows in rows_k.items()],
              RESULTS / "kcenters_k_sweep.csv")
    write_csv([{"width_x_median": f, **overall(rows)} for f, rows in rows_w.items()],
              RESULTS / "svdd_width_sweep.csv")
    figures(rows_a, timelines)

    lines = ["# Results", "",
             f"Data: {len(recs)} Siena recordings, {len({patient_of(n) for n in recs})} patients, "
             "10 s epochs, 19 channels, 128 Hz.", "",
             "| Detector | Protocol | Seizures caught | False alarms / h | Mean AUROC |",
             "|---|---|---|---|---|"]
    table = [(label, rows_a[key], f"per recording, first {TRAIN_MIN} min")
             for key, label, *_ in PER_RECORDING]
    table.append(("Isolation forest", rows_b, "cross-patient (leave one patient out)"))
    for label, rows, proto in table:
        o = overall(rows)
        lines.append(f"| {label} | {proto} | {o['caught']}/{o['events']} | "
                     f"{o['fa_per_hour']:.2f} | {o['mean_auroc']:.3f} |")
    lines += ["", f"Threshold: per recording = mu + {K:g} sigma of training scores; "
              "cross-patient = 99th percentile of training scores.",
              f"Skipped {len(skipped)} recording(s) in the per-recording protocol:"]
    lines += [f"- {n}: {why}" for n, why in skipped]
    for title, col, res in [("K-centers: choice of K", "K", rows_k),
                            ("SVDD: kernel width (x median distance)", "Width", rows_w)]:
        lines += ["", f"## {title} (per recording, first {TRAIN_MIN} min)", "",
                  f"| {col} | Seizures caught | False alarms / h | Mean AUROC |", "|---|---|---|---|"]
        for v, rows in res.items():
            o = overall(rows)
            lines.append(f"| {v} | {o['caught']}/{o['events']} | {o['fa_per_hour']:.2f} | {o['mean_auroc']:.3f} |")
    (RESULTS / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
