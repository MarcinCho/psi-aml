"""
ekspozycja_tipping_off.py — ile z listy instytucji ujawnia wynik protokołu przy progu t?

Art. 73 ust. 1 AMLR zakazuje ujawniania informacji o zgłoszeniach, a art. 75 ust. 4
lit. k wymaga zgody FIU na wymianę informacji o podejrzanych transakcjach. Wspólny
element podany razem z posiadaczami zdradza, że dana instytucja go oznaczyła.

Dla list ze zbioru Elliptic liczy się dwie miary:
  ekspozycja  część listy instytucji, która znalazła się w wyniku z posiadaczami,
  nowe_id     ile identyfikatorów instytucja poznaje od innych, jeśli dostaje sam
              wynik bez posiadaczy.
Próg t = 1 odpowiada jawnej wymianie list. Wynik protokołu jest równy stanowi
faktycznemu (sprawdza to elliptic_scenario.py), więc miary liczy się wprost z list.

Uruchomienie: python3 ekspozycja_tipping_off.py [katalog_danych]
"""
import sys
from collections import Counter
from statistics import mean

from elliptic_scenario import build_watchlists, load
from results import DATA_DIR, results_dir, write_csv


def exposure(watchlists, t):
    holders = Counter(tx for watchlist in watchlists for tx in watchlist)
    revealed = {tx for tx, count in holders.items() if count >= t}
    exposed = [len(watchlist & revealed) / len(watchlist) for watchlist in watchlists]
    new_ids = [len(revealed - watchlist) for watchlist in watchlists]
    counts = list(holders.values())
    return {"n": len(watchlists), "t": t, "suma_list": len(holders),
            "elementy_na_1_liscie": counts.count(1), "ujawnione_I_t": len(revealed),
            "ujawnione_z_dokladnie_t_posiadaczami": counts.count(t),
            "ekspozycja_srednia": round(mean(exposed), 4),
            "ekspozycja_min": round(min(exposed), 4), "ekspozycja_max": round(max(exposed), 4),
            "nowe_id_srednia": round(mean(new_ids), 1),
            "nowe_id_min": min(new_ids), "nowe_id_max": max(new_ids)}


def main(data_dir):
    classes, edges = load(data_dir)
    rows = []
    for n_silos in (5, 8):
        watchlists = [set(w) for w in build_watchlists(classes, edges, n_silos)]
        rows += [exposure(watchlists, t) for t in range(1, n_silos + 1)]
    write_csv(results_dir() / "ekspozycja_tipping_off.csv", rows)
    for row in rows:
        print(*row.values())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else DATA_DIR)
