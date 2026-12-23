"""
detection_warianty.py — czy wynik zależy od ustawień generatora z detection.py?

Każdy wariant zmienia jedno ustawienie i powtarza porównanie bez kotwic i z kotwicami
(perspektywa lokalna, podział czasowy) na tych samych ziarnach.
  bez_granicy  obcina łańcuchy na granicy okna uczenia, więc żaden nie sięga do testu,
  wyzszy_prog  wyznacza kotwice przy progu t = 3.

Uruchomienie: python3 detection_warianty.py [liczba_ziaren]
"""
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor

from detection import TRAIN_MAX, local_scores, prepare
from evaluation import METRICS, compare
from results import results_dir, write_csv

VARIANTS = {
    "podstawowy": {},
    "rzadkie_przejscia": {"hop_p": 0.2},
    "czeste_przejscia": {"hop_p": 0.6},
    "mniej_lancuchow": {"n_chains": 60},
    "wiecej_lancuchow": {"n_chains": 240},
    "wieksze_tlo": {"bg_per_step": 180},
    "wyzszy_prog": {"t": 3},
    "bez_granicy": {"cut_at": TRAIN_MAX},
}


def run_variant(name, seed):
    scenario = prepare(seed, **VARIANTS[name])
    without, with_anchors = local_scores(scenario, scenario.anchors, seed)
    row = {"wariant": name, "ziarno": seed, "n_transakcji": len(scenario.nodes),
           "n_kotwic": len(scenario.anchors)}
    for i, metric in enumerate(METRICS):
        row[f"{metric}_bez"] = round(without[i], 4)
        row[f"{metric}_z"] = round(with_anchors[i], 4)
    return row


def summarise(rows):
    summary = []
    for name in VARIANTS:
        group = [row for row in rows if row["wariant"] == name]
        size = {column: round(statistics.mean(row[column] for row in group))
                for column in ("n_transakcji", "n_kotwic")}
        for metric in METRICS:
            summary.append({"wariant": name, "miara": metric,
                            **compare(group, f"{metric}_bez", f"{metric}_z"), **size})
    return summary


def main(n_seeds):
    jobs = [(name, seed) for name in VARIANTS for seed in range(401, 401 + n_seeds)]
    with ProcessPoolExecutor(5) as pool:
        rows = list(pool.map(run_variant, *zip(*jobs)))
    folder = results_dir()
    write_csv(folder / "detection_warianty.csv", rows)
    summary = summarise(rows)
    write_csv(folder / "detection_warianty_podsumowanie.csv", summary)
    for row in summary:
        print(*row.values())


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 20)
