"""
ellipticpp_kotwice.py — czy kotwice z PSI poprawiają detekcję na zbiorze Elliptic++?

Elementami list są prawdziwe adresy Bitcoin (Elmougy i Liu, KDD 2023). Adres może
występować w wielu krokach czasowych, więc inaczej niż w Elliptic adresy znane
w oknie uczenia mają połączenia z późniejszymi.

Podział czasowy:
  - uczenie: adresy widziane w krokach 1-34, bez tych, które są aktywne także później,
  - test: adresy, które po raz pierwszy pojawiają się w krokach 35-49,
  - listy i kotwice powstają tylko z adresów okna uczenia,
  - graf uczenia zawiera krawędzie, których oba adresy mają wspólny krok do 34. To
    przybliżenie, bo plik krawędzi nie podaje czasu.
Cechy w pliku opisują całe życie adresu, dlatego pomija się te, które zdradzają czas
(SKIPPED). Przydział adresów do instytucji jest umowny i losowany.

Uruchomienie: python3 ellipticpp_kotwice.py [liczba_ziaren] [katalog_danych]
"""
import secrets
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import psi_threshold
from detection import D_CAP, TRAIN_MAX
from elliptic_kotwice import FEATURE_SETS, N_SILOS, PSI_T, mean_scores, summarise
from results import DATA_DIR, results_dir, write_csv

SKIPPED = ("block_appeared", "lifetime", "sent_block", "received_block", "num_timesteps")
TRAIN_STEPS = (1 << (TRAIN_MAX + 1)) - 1      # maska bitowa kroków okna uczenia


@dataclass
class Scenario:
    silo: np.ndarray
    train: np.ndarray         # adresy, na których uczą się modele
    test: np.ndarray
    watchlists: np.ndarray    # tablica instytucja x adres
    anchors: dict             # "psi" i "losowe" -> maska adresów
    psi_rows: list            # przebiegi protokołu


# ---------- dane i graf ----------

def read_files(data_dir):
    with open(data_dir / "wallets_classes.csv") as f:
        next(f)
        classes = dict(line.strip().split(",") for line in f)
    addresses = sorted(classes)
    position = {address: i for i, address in enumerate(addresses)}
    y = np.array([{"1": 1, "2": 0}.get(classes[a], -1) for a in addresses], np.int8)

    steps = np.zeros(len(addresses), np.int64)     # bit s = adres obecny w kroku s
    with open(data_dir / "wallets_features.csv") as f:
        header = next(f).strip().split(",")
        kept = [i for i, name in enumerate(header)
                if i > 1 and not any(skipped in name for skipped in SKIPPED)]
        feats = np.zeros((len(addresses), len(kept)), np.float32)
        for line in f:
            values = line.rstrip().split(",")
            i = position[values[0]]
            if not steps[i]:
                feats[i] = [float(values[column] or 0) for column in kept]
            steps[i] |= 1 << int(values[1])

    with open(data_dir / "AddrAddr_edgelist.csv") as f:
        next(f)
        pairs = (line.strip().split(",") for line in f)
        edges = [(position[a], position[b]) for a, b in pairs if a != b]
    return {"addr": np.array(addresses), "y": y, "steps": steps, "feats": feats,
            "e": np.array(edges, np.int32)}


def load(data_dir):
    """Zwraca (adresy, etykiety, kroki, cechy, krawędzie). Etykieta -1 oznacza brak."""
    data_dir = Path(data_dir)
    cache = data_dir / "cache.npz"
    if not cache.exists():
        np.savez(cache, **read_files(data_dir))
    arrays = np.load(cache)
    return tuple(arrays[name] for name in ("addr", "y", "steps", "feats", "e"))


class Graph:
    """Graf nieskierowany zapisany jako posortowana lista krawędzi (CSR)."""

    def __init__(self, edges, n):
        edges = np.unique(np.sort(edges, axis=1), axis=0)
        source = np.r_[edges[:, 0], edges[:, 1]]
        target = np.r_[edges[:, 1], edges[:, 0]]
        order = np.argsort(source, kind="stable")
        self.n = n
        self.source, self.target = source[order], target[order]
        self.degree = np.bincount(source, minlength=n)
        self.connected = np.flatnonzero(self.degree)
        self.start = np.r_[0, np.cumsum(self.degree)][self.connected]

    def features(self, member):
        """Dla każdego węzła: odległość do INNEGO węzła zbioru i liczba sąsiadów ze zbioru.

        W promieniu r od węzła v jest inny węzeł zbioru wtedy i tylko wtedy, gdy najmniejszy
        lub największy numer węzła zbioru w tym promieniu jest różny od v. Wystarczy
        więc przekazywać sąsiadom te dwa numery.
        """
        node = np.arange(self.n)
        lowest, highest = np.where(member, node, self.n), np.where(member, node, -1)
        distance = np.full(self.n, D_CAP + 1, np.float32)
        for radius in range(1, D_CAP + 1):
            from_neighbours = np.minimum.reduceat(lowest[self.target], self.start)
            lowest[self.connected] = np.minimum(lowest[self.connected], from_neighbours)
            from_neighbours = np.maximum.reduceat(highest[self.target], self.start)
            highest[self.connected] = np.maximum(highest[self.connected], from_neighbours)
            other = (lowest < self.n) & ((lowest != node) | (highest != node))
            distance[other & (distance > D_CAP)] = radius
        neighbours = np.bincount(self.source, weights=member[self.target], minlength=self.n)
        return np.c_[distance, neighbours].astype(np.float32)


def build_graphs(data):
    """(graf znany w oknie uczenia, graf pełny)"""
    _, y, steps, _, edges = data
    common_step = (steps[edges[:, 0]] & steps[edges[:, 1]] & TRAIN_STEPS) != 0
    return Graph(edges[common_step], len(y)), Graph(edges, len(y))


# ---------- badanie ----------

def draw_scenario(seed, data, train_graph):
    """Losuje przydział do instytucji, tworzy listy i wyznacza kotwice protokołem PSI."""
    addresses, y, steps, _, _ = data
    n = len(y)
    rng = np.random.default_rng(seed)
    silo = rng.integers(0, N_SILOS, n)
    early = (steps & TRAIN_STEPS) != 0
    late = (steps & ~TRAIN_STEPS) != 0

    illicit = (y == 1) & early
    watchlists = np.zeros((N_SILOS, n), bool)
    watchlists[silo[illicit], np.flatnonzero(illicit)] = True
    from_illicit = illicit[train_graph.source]
    watchlists[silo[train_graph.target[from_illicit]], train_graph.source[from_illicit]] = True

    lists = [[str(address) for address in addresses[watchlist]] for watchlist in watchlists]
    results, psi_rows = {}, []
    for t in (PSI_T, 3):
        results[t], stats = psi_threshold.run_aggregator(lists, secrets.token_bytes(32), t)
        assert results[t] == psi_threshold.ground_truth(lists, t), \
            "PSI niezgodne ze stanem faktycznym"
        psi_rows.append({"ziarno": seed, "t": t,
                         "dlugosci_list": "|".join(str(len(x)) for x in lists),
                         "n_wspolnych": len(results[t]), "czas_s": round(stats["time_total_s"], 4),
                         "bajty": stats["bytes_recv"]})
    anchors = np.isin(addresses, list(results[PSI_T]))
    control = np.zeros(n, bool)
    control[rng.choice(np.flatnonzero(early), anchors.sum(), replace=False)] = True
    return Scenario(silo, early & ~late & (y >= 0), ~early & (y >= 0), watchlists,
                    {"psi": anchors, "losowe": control}, psi_rows)


def model_inputs(data, graphs, scenario, feature_set):
    """Dla każdej instytucji: maska uczenia, maska testu i {model: (X_uczenie, X_test)}."""
    feats = data[3]
    anchor_columns = {name: [graph.features(members) for graph in graphs]
                      for name, members in scenario.anchors.items()}
    for k in range(N_SILOS):
        masks = [mask & (scenario.silo == k) for mask in (scenario.train, scenario.test)]
        base = []
        for graph, mask in zip(graphs, masks):
            columns = [graph.degree[mask], graph.features(scenario.watchlists[k])[mask]]
            if feature_set == "pelne":
                columns.append(feats[mask])
            base.append(np.column_stack(columns))
        inputs = {"bez": tuple(base)}
        for name, columns in anchor_columns.items():
            inputs[name] = tuple(np.c_[part, extra[mask]]
                                 for part, extra, mask in zip(base, columns, masks))
        yield *masks, inputs


def run(seed, data, graphs):
    """Zwraca (wiersze wyników dla obu zestawów cech, przebiegi PSI)."""
    y = data[1]
    scenario = draw_scenario(seed, data, graphs[0])
    test, test_illicit = scenario.test, scenario.test & (y == 1)
    in_reach = graphs[1].features(scenario.anchors["psi"])[:, 0] <= D_CAP
    size = {"n_kotwic": int(scenario.anchors["psi"].sum()), "n_test": int(test.sum()),
            "n_test_illicit": int(test_illicit.sum()),
            "zasieg_test": round(float(in_reach[test].mean()), 4),
            "zasieg_test_illicit": round(float(in_reach[test_illicit].mean()), 4)}
    rows = [{"ziarno": seed, "cechy": feature_set, **size,
             **mean_scores(model_inputs(data, graphs, scenario, feature_set), y, seed)}
            for feature_set in FEATURE_SETS]
    return rows, scenario.psi_rows


def main(n_seeds, data_dir):
    data = load(data_dir)
    graphs = build_graphs(data)
    rows, psi_rows = [], []
    for seed in range(501, 501 + n_seeds):
        new_rows, new_psi_rows = run(seed, data, graphs)
        rows += new_rows
        psi_rows += new_psi_rows
        print("ziarno", seed, "gotowe", flush=True)
    folder = results_dir()
    write_csv(folder / "ellipticpp_kotwice.csv", rows)
    write_csv(folder / "ellipticpp_psi.csv", psi_rows)
    summary = summarise(rows, ("cechy",))
    write_csv(folder / "ellipticpp_kotwice_podsumowanie.csv", summary)
    for row in summary:
        print(*row.values())


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 20,
         sys.argv[2] if len(sys.argv) > 2 else DATA_DIR / "ellipticpp")
