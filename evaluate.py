"""Shared scoring for every detector: seizures caught, false alarms per hour, AUROC."""
import numpy as np
from sklearn.metrics import roc_auc_score

EPOCH_SEC = 10   # Siena .h5 epochs are 10 s


def seizure_events(is_seizure):
    """Group consecutive seizure epochs into events: list of (start, end) indices."""
    d = np.diff(np.r_[0, is_seizure.astype(int), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def evaluate(scores, threshold, labels):
    """One stretch of epochs.  A seizure counts as caught if ANY of its epochs alarms."""
    is_seizure, normal = labels > 0, labels == 0
    alarm = scores > threshold
    events = seizure_events(is_seizure)
    return {
        "events": len(events),
        "caught": sum(int(alarm[a:b].any()) for a, b in events),
        "false_alarms": int((alarm & normal).sum()),
        "normal_hours": normal.sum() * EPOCH_SEC / 3600,
        "_scores": scores, "_is_seizure": is_seizure,
    }


def pool(parts, **extra):
    """Combine several evaluate() results (e.g. one patient's recordings) into one row."""
    y = np.concatenate([p["_is_seizure"] for p in parts])
    s = np.concatenate([p["_scores"] for p in parts])
    auroc = roc_auc_score(y, s) if 0 < y.sum() < len(y) else np.nan
    fa = sum(p["false_alarms"] for p in parts)
    hours = sum(p["normal_hours"] for p in parts)
    return {**extra,
            "auroc": round(float(auroc), 3),
            "events": sum(p["events"] for p in parts),
            "caught": sum(p["caught"] for p in parts),
            "false_alarms": fa,
            "normal_hours": round(hours, 2),
            "fa_per_hour": round(fa / hours, 2) if hours else np.nan}
