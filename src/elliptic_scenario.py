"""
elliptic_scenario.py — symetryczne nadprogowe PSI na grafie zbioru Elliptic.

Zbiór nie podaje, kto obserwuje transakcję, więc przydział do instytucji jest umowny:
txId mod liczba instytucji. Na listę instytucji trafiają nielegalne transakcje własne
i te, które mają krawędź do jej transakcji. Dzięki temu część wspólna list wynika
z prawdziwych krawędzi. Plik cech Elliptic nie jest potrzebny.

Wynik protokołu porównuje się z niezależnie policzonym stanem faktycznym.

Uruchomienie: python3 elliptic_scenario.py [katalog_danych] [liczba_instytucji] [próg_t]
"""
import csv
import secrets
import sys
import time
from collections import defaultdict
from pathlib import Path

import psi_threshold
from results import DATA_DIR, append_csv, results_dir


def load(data_dir):
    """Zwraca ({transakcja: klasa}, krawędzie). Klasa "1" oznacza transakcję nielegalną."""
    data_dir = Path(data_dir)
    with open(data_dir / "elliptic_txs_classes.csv") as f:
        next(f)
        classes = {int(tx): label for tx, label in (line.strip().split(",") for line in f)}
    with open(data_dir / "elliptic_txs_edgelist.csv") as f:
        next(f)
        edges = [tuple(map(int, line.strip().split(","))) for line in f]
    return classes, edges


def build_watchlists(classes, edges, n_silos):
    neighbour_silos = defaultdict(set)
    for a, b in edges:
        neighbour_silos[a].add(b % n_silos)
        neighbour_silos[b].add(a % n_silos)
    watchlists = [set() for _ in range(n_silos)]
    for tx, label in classes.items():
        if label == "1":
            for k in {tx % n_silos} | neighbour_silos[tx]:
                watchlists[k].add(str(tx))
    return [sorted(watchlist) for watchlist in watchlists]


def write_anchors(path, result):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["txId", "n_holders", "holders"])
        for tx, holders in sorted(result.items()):
            writer.writerow([tx, len(holders), "|".join(map(str, holders))])


def main(data_dir, n_silos, t):
    classes, edges = load(data_dir)
    watchlists = build_watchlists(classes, edges, n_silos)
    expected = psi_threshold.ground_truth(watchlists, t)

    start = time.time()
    result, stats = psi_threshold.run_aggregator(watchlists, secrets.token_bytes(32), t)
    row = {"n_silos": n_silos, "t": t,
           "n_illicit_total": sum(label == "1" for label in classes.values()),
           "watchlist_sizes": "|".join(str(len(watchlist)) for watchlist in watchlists),
           "n_ground_truth": len(expected), "n_recovered": stats["n_recovered"],
           "match_ground_truth": result == expected,
           "time_total_s": round(stats["time_total_s"], 4), "bytes_recv": stats["bytes_recv"],
           "wall_s": round(time.time() - start, 2)}
    folder = results_dir()
    write_anchors(folder / f"elliptic_anchors_n{n_silos}_t{t}.csv", result)
    append_csv(folder / "elliptic_scenario.csv", [row], ("n_silos", "t"))
    print(*row.values())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else DATA_DIR,
         int(sys.argv[2]) if len(sys.argv) > 2 else 5,
         int(sys.argv[3]) if len(sys.argv) > 3 else 2)
