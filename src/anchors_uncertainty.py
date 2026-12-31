"""
anchors_uncertainty.py — czy zmiany pełności na Elliptic i Elliptic++ to nie przypadek?

Przedziały ufności z elliptic_anchors.py i ellipticpp_anchors.py obejmują tylko losowy
przydział do instytucji, bo zbiór testowy jest w każdym powtórzeniu ten sam. Tutaj
dochodzą dwie kontrole:
  1. szum modelu: drugi las bez kotwic, uczony z innym ziarnem,
  2. bootstrap, czyli losowanie ze zwracaniem, powtórzeń i całych kroków czasowych testu,
     bo transakcje z jednego kroku są od siebie zależne.
Pełność liczy się łącznie dla wszystkich instytucji, na pełnym zestawie cech.

Uruchomienie: python3 anchors_uncertainty.py [liczba_ziaren]
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import cache

import numpy as np

import elliptic_anchors
import ellipticpp_anchors
from evaluation import forest
from results import DATA_DIR, results_dir, write_csv

# (model, przesunięcie ziarna), pierwszy jest punktem odniesienia
MODELS = {"bez": ("bez", 0), "psi": ("psi", 0), "losowe": ("losowe", 0),
          "bez_inne_ziarno": ("bez", 10000)}
FIRST_SEED = {"czasowy": 301, "wewnatrz": 301, "ellipticpp": 501}
N_BOOTSTRAP = 10000


@cache
def elliptic_data():
    return elliptic_anchors.load(DATA_DIR)


@cache
def ellipticpp_data():
    data = ellipticpp_anchors.load(DATA_DIR / "ellipticpp")
    return data, ellipticpp_anchors.build_graphs(data)


def first_step(steps):
    """Numer najniższego ustawionego bitu, czyli pierwszy krok, w którym widać adres."""
    return np.array([(int(s) & -int(s)).bit_length() - 1 for s in steps])


def test_hits(dataset, seed):
    """Zwraca krok czasowy każdej nielegalnej pozycji testu i tablicę
    model x pozycja z informacją, czy model ją wykrył."""
    if dataset == "ellipticpp":
        data, graphs = ellipticpp_data()
        y = data[1]
        scenario = ellipticpp_anchors.draw_scenario(seed, data, graphs[0])
        inputs_per_silo = ellipticpp_anchors.model_inputs(data, graphs, scenario, "pelne")
    else:
        data = elliptic_data()
        y = data[3]
        scenario = elliptic_anchors.draw_scenario(seed, data, dataset)
        inputs_per_silo = elliptic_anchors.model_inputs(data, scenario, "pelne")

    hits = np.zeros((len(MODELS), len(y)), bool)
    tested = np.zeros(len(y), bool)
    for train, test, inputs in inputs_per_silo:
        tested |= test
        for i, (name, seed_shift) in enumerate(MODELS.values()):
            X_train, X_test = inputs[name]
            model = forest(seed + seed_shift, n_jobs=2).fit(X_train, y[train])
            hits[i, test] = model.predict_proba(X_test)[:, 1] >= 0.5
    illicit = tested & (y == 1)
    step = first_step(data[2][illicit]) if dataset == "ellipticpp" else data[1][illicit]
    return step, hits[:, illicit]


def count_by_step(repetitions):
    """Tablica powtórzenie x krok x (liczba nielegalnych, trafienia kolejnych modeli)."""
    steps = np.unique(np.concatenate([step for step, _ in repetitions]))
    return np.array([[[(step == s).sum(), *hits[:, step == s].sum(axis=1)] for s in steps]
                     for step, hits in repetitions], float)


def bootstrap_recall(counts, rng):
    """Pełność każdego modelu w kolejnych losowaniach powtórzeń i kroków."""
    n_repetitions, n_steps, _ = counts.shape
    totals = np.empty((N_BOOTSTRAP, counts.shape[2]))
    for b in range(N_BOOTSTRAP):
        repetitions = rng.integers(0, n_repetitions, n_repetitions)
        steps = rng.integers(0, n_steps, n_steps)
        totals[b] = counts[repetitions][:, steps].sum(axis=(0, 1))
    return totals[:, 1:] / totals[:, :1]


def summarise(dataset, counts, rng):
    totals = counts.sum(axis=(0, 1))
    recall = dict(zip(MODELS, totals[1:] / totals[0]))
    sampled = dict(zip(MODELS, bootstrap_recall(counts, rng).T))
    per_repetition = counts.sum(axis=1)

    def row(quantity, value, samples, spread=""):
        low, high = np.percentile(samples, [2.5, 97.5])
        return {"zbior": dataset, "wielkosc": quantity, "wartosc": round(value, 4),
                "ci_od": round(low, 4), "ci_do": round(high, 4),
                "odch_miedzy_powtorzeniami": spread,
                "n_illicit_test": round(totals[0] / len(counts))}

    rows = [row("pelnosc_bez_kotwic", recall["bez"], sampled["bez"])]
    for i, name in enumerate(MODELS):
        if name == "bez":
            continue
        change = (per_repetition[:, i + 1] - per_repetition[:, 1]) / per_repetition[:, 0]
        rows.append(row(f"zmiana_{name}", recall[name] - recall["bez"],
                        sampled[name] - sampled["bez"], round(change.std(ddof=1), 4)))
    rows.append(row("psi_minus_losowe", recall["psi"] - recall["losowe"],
                    sampled["psi"] - sampled["losowe"]))
    return rows


def main(n_seeds):
    jobs = [(dataset, first + i) for dataset, first in FIRST_SEED.items() for i in range(n_seeds)]
    with ProcessPoolExecutor(5) as pool:
        repetitions = list(pool.map(test_hits, *zip(*jobs)))
    rng = np.random.default_rng(2026)
    rows = []
    for dataset in FIRST_SEED:
        own = [result for (name, _), result in zip(jobs, repetitions) if name == dataset]
        rows += summarise(dataset, count_by_step(own), rng)
    write_csv(results_dir() / "anchors_uncertainty.csv", rows)
    for row in rows:
        print(*row.values())


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 20)
