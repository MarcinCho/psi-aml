"""
elliptic_kotwice.py — czy kotwice z PSI poprawiają detekcję na zbiorze Elliptic?

Transakcje przydziela się losowo do pięciu instytucji, bo zbiór nie podaje, kto je
obserwuje. Instytucja zna etykiety tylko z własnej listy i ocenia własne transakcje.
Porównuje się trzy modele: bez kotwic, z kotwicami z PSI i z losowymi transakcjami
w miejscu kotwic (kontrola).

W Elliptic krawędzie łączą tylko transakcje z tego samego kroku. Kotwice z kroków 1-34
nie mają więc połączenia z żadną transakcją testową z kroków 35-49. Stąd dwa warianty:
  czasowy   uczenie na krokach 1-34, test na krokach 35-49,
  wewnatrz  w każdym kroku znane jest 70% etykiet, a ocenia się pozostałe 30%. Pokazuje,
            czy kotwice pomagają, gdy połączenie w grafie istnieje, ale nie jest prognozą.

Uruchomienie: python3 elliptic_kotwice.py [liczba_ziaren] [katalog_danych]
"""
import random
import secrets
import statistics
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import psi_threshold
from detection import D_CAP, TRAIN_MAX, dist_excluding_self
from evaluation import METRICS, compare, forest, scores
from results import DATA_DIR, results_dir, write_csv

N_SILOS = 5
PSI_T = 2
SPLITS = ("czasowy", "wewnatrz")
FEATURE_SETS = ("grafowe", "pelne")
MODELS = ("bez", "psi", "losowe")


@dataclass
class Scenario:
    silo: np.ndarray          # numer instytucji dla każdej transakcji
    known: np.ndarray         # czy etykieta należy do okna uczenia
    watchlists: list
    anchors: dict             # "psi" i "losowe" -> zbiór transakcji
    adj: dict


def load(data_dir):
    """Zwraca (identyfikatory, kroki, cechy, etykiety, krawędzie). Etykieta -1 oznacza brak."""
    data_dir = Path(data_dir)
    cache = data_dir / "elliptic_cache.npz"
    if not cache.exists():
        raw = np.loadtxt(data_dir / "elliptic_txs_features.csv", delimiter=",")
        np.savez(cache, ids=raw[:, 0].astype(np.int64), step=raw[:, 1].astype(np.int16),
                 feats=raw[:, 2:].astype(np.float32))
    arrays = np.load(cache)
    ids, step, feats = arrays["ids"], arrays["step"], arrays["feats"]
    with open(data_dir / "elliptic_txs_classes.csv") as f:
        next(f)
        classes = dict(line.strip().split(",") for line in f)
    y = np.array([{"1": 1, "2": 0}.get(classes[str(i)], -1) for i in ids], np.int8)
    position = {int(tx): i for i, tx in enumerate(ids)}
    pairs = np.loadtxt(data_dir / "elliptic_txs_edgelist.csv", delimiter=",", skiprows=1,
                       dtype=np.int64)
    edges = [(position[int(a)], position[int(b)]) for a, b in pairs]
    return ids, step, feats, y, edges


def draw_scenario(seed, data, split):
    """Losuje przydział do instytucji, tworzy listy i wyznacza kotwice protokołem PSI."""
    _, step, _, y, edges = data
    rnd = random.Random(seed)
    silo = np.array([rnd.randrange(N_SILOS) for _ in y], np.int8)
    if split == "czasowy":
        known = step <= TRAIN_MAX
    else:
        known = np.random.default_rng(seed).random(len(y)) < 0.7

    adj = defaultdict(set)
    for a, b in edges:
        adj[a].add(b)
        adj[b].add(a)
    watchlists = [set() for _ in range(N_SILOS)]
    for tx in np.flatnonzero((y == 1) & known):
        for k in {silo[tx]} | {silo[other] for other in adj[tx]}:
            watchlists[k].add(int(tx))

    lists = [sorted(map(str, watchlist)) for watchlist in watchlists]
    result, _ = psi_threshold.run_aggregator(lists, secrets.token_bytes(32), PSI_T)
    assert result == psi_threshold.ground_truth(lists, PSI_T), "PSI niezgodne ze stanem faktycznym"
    anchors = {int(tx) for tx in result}
    pool = [int(tx) for tx in np.flatnonzero(known)]
    return Scenario(silo, known, watchlists,
                    {"psi": anchors, "losowe": set(rnd.sample(pool, len(anchors)))}, adj)


def set_features(adj, members, n):
    """Dla każdej transakcji: odległość do zbioru i liczba sąsiadów ze zbioru."""
    distance = np.full(n, D_CAP + 1, np.float32)
    for tx, value in dist_excluding_self(adj, members).items():
        distance[tx] = value
    neighbours = np.zeros(n, np.float32)
    for member in members:
        for tx in adj[member]:
            neighbours[tx] += 1
    return np.c_[distance, neighbours]


def model_inputs(data, scenario, feature_set):
    """Dla każdej instytucji: maska uczenia, maska testu i {model: (X_uczenie, X_test)}."""
    _, _, feats, y, _ = data
    n = len(y)
    labelled = y >= 0
    degree = np.array([len(scenario.adj[tx]) for tx in range(n)], np.float32)
    anchor_columns = {name: set_features(scenario.adj, members, n)
                      for name, members in scenario.anchors.items()}
    for k in range(N_SILOS):
        columns = [degree, set_features(scenario.adj, scenario.watchlists[k], n)]
        if feature_set == "pelne":
            columns.insert(0, feats)
        base = np.column_stack(columns)
        own = (scenario.silo == k) & labelled
        train, test = own & scenario.known, own & ~scenario.known
        inputs = {"bez": (base[train], base[test])}
        for name, extra in anchor_columns.items():
            inputs[name] = tuple(np.c_[base[mask], extra[mask]] for mask in (train, test))
        yield train, test, inputs


def mean_scores(inputs_per_silo, y, seed):
    """Uczy modele każdej instytucji i uśrednia miary: {miara_model: wartość}."""
    values = defaultdict(list)
    for train, test, inputs in inputs_per_silo:
        for name, (X_train, X_test) in inputs.items():
            model = forest(seed).fit(X_train, y[train])
            for metric, value in zip(METRICS, scores(y[test], model.predict_proba(X_test)[:, 1])):
                values[f"{metric}_{name}"].append(value)
    return {f"{metric}_{name}": round(statistics.mean(values[f"{metric}_{name}"]), 4)
            for name in MODELS for metric in METRICS}


def run(seed, data, split, feature_set):
    y = data[3]
    scenario = draw_scenario(seed, data, split)
    test = (y >= 0) & ~scenario.known
    distance = set_features(scenario.adj, scenario.anchors["psi"], len(y))[:, 0]
    return {"ziarno": seed, "wariant": split, "cechy": feature_set,
            "n_kotwic": len(scenario.anchors["psi"]),
            "test_w_zasiegu_kotwic": round(float((distance[test] <= D_CAP).mean()), 4),
            **mean_scores(model_inputs(data, scenario, feature_set), y, seed)}


def summarise(rows, group_columns):
    """Zmiana każdej miary po dodaniu kotwic, osobno dla każdej grupy wierszy."""
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[column] for column in group_columns)].append(row)
    return [{**dict(zip(group_columns, group)), "kotwice": kind, "miara": metric,
             **compare(members, f"{metric}_bez", f"{metric}_{kind}")}
            for group, members in groups.items()
            for kind in ("psi", "losowe") for metric in METRICS]


def main(n_seeds, data_dir):
    data = load(data_dir)
    _, step, _, _, edges = data
    print("krawędzie między krokami:", sum(step[a] != step[b] for a, b in edges), "z", len(edges))
    rows = []
    for split in SPLITS:
        for feature_set in FEATURE_SETS:
            rows += [run(seed, data, split, feature_set) for seed in range(301, 301 + n_seeds)]
            print(split, feature_set, "gotowe", flush=True)
    folder = results_dir()
    write_csv(folder / "elliptic_kotwice.csv", rows)
    summary = summarise(rows, ("wariant", "cechy"))
    write_csv(folder / "elliptic_kotwice_podsumowanie.csv", summary)
    for row in summary:
        print(*row.values())


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 20,
         sys.argv[2] if len(sys.argv) > 2 else DATA_DIR)
