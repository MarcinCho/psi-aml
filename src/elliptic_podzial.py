"""
elliptic_podzial.py — o ile podział losowy zawyża ocenę modelu na zbiorze Elliptic?

Ten sam las losowy (165 cech zbioru) ocenia się przy dwóch podziałach transakcji
z etykietą:
  - losowy 70/30, warstwowy, losowany na nowo w każdym powtórzeniu,
  - czasowy: uczenie na krokach 1-34, test na krokach 35-49 (Weber i in., 2019).
Przy podziale czasowym między powtórzeniami zmienia się tylko ziarno modelu.

Uruchomienie: python3 elliptic_podzial.py [liczba_ziaren] [katalog_danych]
"""
import statistics
import sys

import numpy as np
from sklearn.model_selection import train_test_split

from detection import TRAIN_MAX
from elliptic_kotwice import load
from evaluation import METRICS, forest, scores
from results import DATA_DIR, results_dir, write_csv


def run(seed, step, feats, y):
    labelled = np.flatnonzero(y >= 0)
    in_train = step[labelled] <= TRAIN_MAX
    splits = {"losowy": train_test_split(labelled, test_size=0.3, stratify=y[labelled],
                                         random_state=seed),
              "czasowy": (labelled[in_train], labelled[~in_train])}
    rows = []
    for name, (train, test) in splits.items():
        model = forest(seed).fit(feats[train], y[train])
        values = scores(y[test], model.predict_proba(feats[test])[:, 1])
        rows.append({"ziarno": seed, "podzial": name, "n_uczenie": len(train), "n_test": len(test),
                     **{metric: round(float(v), 4) for metric, v in zip(METRICS, values)}})
    return rows


def summarise(rows):
    summary = []
    for name in ("losowy", "czasowy"):
        for metric in METRICS:
            values = [row[metric] for row in rows if row["podzial"] == name]
            summary.append({"podzial": name, "miara": metric,
                            "srednia": round(statistics.mean(values), 4),
                            "odch_std": round(statistics.stdev(values), 4),
                            "n_ziaren": len(values)})
    return summary


def main(n_seeds, data_dir):
    _, step, feats, y, _ = load(data_dir)
    rows = [row for seed in range(801, 801 + n_seeds) for row in run(seed, step, feats, y)]
    folder = results_dir()
    write_csv(folder / "elliptic_podzial.csv", rows)
    summary = summarise(rows)
    write_csv(folder / "elliptic_podzial_podsumowanie.csv", summary)
    for row in summary:
        print(*row.values())


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 20,
         sys.argv[2] if len(sys.argv) > 2 else DATA_DIR)
