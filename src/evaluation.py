"""evaluation.py — model, miary jakości i porównanie wyników wspólne dla badań detekcji."""
import statistics

from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, precision_recall_fscore_support

METRICS = ("precyzja", "pelnosc", "f1", "pr_auc")


def forest(seed, n_jobs=-1):
    """Las losowy o ustawieniach używanych we wszystkich badaniach."""
    return RandomForestClassifier(n_estimators=100, class_weight="balanced",
                                  random_state=seed, n_jobs=n_jobs)


def scores(y, probability):
    """Miary w kolejności METRICS, przy progu decyzyjnym 0,5."""
    precision, recall, f1, _ = precision_recall_fscore_support(
        y, probability >= 0.5, average="binary", zero_division=0)
    return precision, recall, f1, average_precision_score(y, probability)


def mean_ci(values):
    """Średnia i 95-procentowy przedział ufności t-Studenta: (średnia, od, do)."""
    mean = statistics.mean(values)
    half = stats.t.ppf(0.975, len(values) - 1) * statistics.stdev(values) / len(values) ** 0.5
    return mean, mean - half, mean + half


def compare(rows, without, with_anchors):
    """Porównuje dwie kolumny parami, czyli w obrębie tego samego ziarna."""
    change, low, high = mean_ci([row[with_anchors] - row[without] for row in rows])
    return {"bez": round(statistics.mean(row[without] for row in rows), 4),
            "z": round(statistics.mean(row[with_anchors] for row in rows), 4),
            "zmiana": round(change, 4), "ci_od": round(low, 4), "ci_do": round(high, 4),
            "n_ziaren": len(rows)}
