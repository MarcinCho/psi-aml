"""
experiment.py — pomiar czasu, komunikacji i poprawności trzech protokołów PSI.

Listy są syntetyczne i mają postać adresów Bitcoin (34 znaki base58). Generator umieszcza:
  - 200 elementów nadprogowych, co drugi u dokładnie t stron, pozostałe u losowej liczby
    stron od t do n, co sprawdza wskazywanie posiadaczy,
  - 200 elementów u dokładnie t-1 stron, które nie mogą zostać ujawnione,
  - unikatowe wypełnienie do długości listy m.
Ziarna są jawne, więc listy powtarzają się w każdym uruchomieniu. Ten sam pomiar nie może
trafić do pliku dwa razy.

Uruchomienie: python3 experiment.py [oś [wartość]]
  oś: m, n, t, grid (wszystkie trzy) albo ecdh. Bez argumentów całość.
"""
import json
import os
import platform
import random
import secrets
import string
import sys
import zlib
from multiprocessing import Process

import psi_ecdh
import psi_leader
import psi_threshold
from net import serve_one
from results import append_csv, results_dir

BASE58 = "".join(c for c in string.digits + string.ascii_uppercase + string.ascii_lowercase
                 if c not in "0OIl")
BASE_SEED = 20260726
REPEATS = 10
N_PLANTED = 200

# oś -> punkty (n, m, t), w których zmienia się jeden parametr
GRID = {
    "m": [(5, m, 3) for m in (1000, 2000, 5000, 10000, 20000)],
    "n": [(n, 5000, 2) for n in (3, 5, 8)],
    "t": [(5, 5000, t) for t in (2, 3, 5)],
}
ECDH_SIZES = (1000, 5000, 10000, 20000)

KEY_FIELDS = ("protocol", "axis", "n", "m", "t", "repeat")
FIELDS = [*KEY_FIELDS, "seed", "time_total_s", "time_collect_s", "time_reconstruct_s",
          "time_sharegen_s", "time_exchange_s", "bytes_sent", "bytes_recv", "precision", "recall",
          "leaked_subthreshold", "n_ground_truth", "n_recovered"]


# ---------- listy syntetyczne ----------

def grid_seed(axis, n, m, t, rep):
    """Ziarno punktu pomiarowego. CRC32 zamiast hash(), bo hash() napisu jest w każdym
    procesie inny."""
    return BASE_SEED + zlib.crc32(f"{axis}|{n}|{m}|{t}".encode()) % 10**6 + rep


def synth_addr(rnd):
    return "1" + "".join(rnd.choice(BASE58) for _ in range(33))


def fill(elements, m, rnd):
    """Dopełnia listę unikatowymi adresami do długości m."""
    return elements + [synth_addr(rnd) for _ in range(m - len(elements))]


def make_watchlists(n, m, t, seed=0):
    """Zwraca (listy, {element nadprogowy: posiadacze}, zbiór elementów podprogowych)."""
    rnd = random.Random(seed)
    over = [synth_addr(rnd) for _ in range(N_PLANTED)]
    sub = [synth_addr(rnd) for _ in range(N_PLANTED)]
    watchlists = [[] for _ in range(n)]
    expected = {}
    for i, element in enumerate(over):
        n_holders = t if i % 2 == 0 else rnd.randint(t, n)
        expected[element] = sorted(rnd.sample(range(n), n_holders))
        for holder in expected[element]:
            watchlists[holder].append(element)
    for element in sub:
        for holder in rnd.sample(range(n), t - 1):
            watchlists[holder].append(element)
    for i in range(n):
        watchlists[i] = fill(watchlists[i], m, rnd)
        rnd.shuffle(watchlists[i])
    return watchlists, expected, set(sub)


def make_leader_list(expected, sub, m, seed):
    """Lista lidera zawiera wszystkie umieszczone elementy, żeby porównanie było uczciwe."""
    return fill([*expected, *sub], m, random.Random(seed ^ 0x5EED))


def make_ecdh_lists(m, seed):
    """Zwraca (lista A, lista B, część wspólna)."""
    rnd = random.Random(seed)
    common = [synth_addr(rnd) for _ in range(N_PLANTED)]
    list_a, list_b = fill(common, m, rnd), fill(common, m, rnd)
    rnd.shuffle(list_a)
    rnd.shuffle(list_b)
    return list_a, list_b, common


# ---------- pojedyncze pomiary ----------

def prf_metrics(result, expected, subthreshold):
    """(precyzja, pełność, liczba ujawnionych elementów podprogowych). Element liczy się
    jako trafiony tylko z poprawnym zbiorem posiadaczy."""
    correct = sum(expected.get(x) == holders for x, holders in result.items())
    return (correct / len(result) if result else 1.0,
            correct / len(expected) if expected else 1.0,
            sum(x in subthreshold for x in result))


def quality(result, expected, subthreshold):
    precision, recall, leaked = prf_metrics(result, expected, subthreshold)
    return {"precision": precision, "recall": recall, "leaked_subthreshold": leaked,
            "n_ground_truth": len(expected)}


def run_symmetric(n, m, t, seed):
    watchlists, expected, sub = make_watchlists(n, m, t, seed)
    result, stats = psi_threshold.run_aggregator(watchlists, secrets.token_bytes(32), t)
    return stats | quality(result, expected, sub)


def run_leader(n, m, t, seed):
    watchlists, expected, sub = make_watchlists(n, m, t, seed)
    leader_list = make_leader_list(expected, sub, m, seed)
    result, stats = psi_leader.run_leader(leader_list, watchlists, t)
    return stats | quality(result, expected, sub)


def run_ecdh(m, seed):
    list_a, list_b, common = make_ecdh_lists(m, seed)
    server = serve_one("127.0.0.1", 0)
    sender = Process(target=psi_ecdh.run_sender, args=(list_b, server, seed))
    sender.start()
    result, stats = psi_ecdh.run_receiver(list_a, "127.0.0.1", server.getsockname()[1])
    sender.join()
    server.close()
    correct = float(result == set(common))
    return {"time_total_s": stats["time_s"], "bytes_recv": stats["bytes_recv"],
            "bytes_sent": stats["bytes_sent"], "precision": correct, "recall": correct,
            "n_ground_truth": len(common), "n_recovered": len(result)}


# ---------- siatka ----------

def grid_row(protocol, axis, n, m, t, rep, seed, stats):
    return {**dict(zip(KEY_FIELDS, (protocol, axis, n, m, t, rep))), "seed": seed,
            **{name: stats[name] for name in FIELDS if name in stats}}


def measure_grid(axes, value=None):
    rows = []
    for axis in axes:
        for n, m, t in GRID[axis]:
            if value is not None and value != {"n": n, "m": m, "t": t}[axis]:
                continue
            for rep in range(REPEATS):
                seed = grid_seed(axis, n, m, t, rep)
                for protocol, run in (("symmetric", run_symmetric), ("leader", run_leader)):
                    rows.append(grid_row(protocol, axis, n, m, t, rep, seed, run(n, m, t, seed)))
            print(f"n={n} m={m} t={t} gotowe", flush=True)
    return rows


def measure_ecdh():
    rows = []
    for m in ECDH_SIZES:
        for rep in range(REPEATS):
            seed = BASE_SEED + 777000 + m + rep
            rows.append(grid_row("ecdh_2p", "m", 2, m, 2, rep, seed, run_ecdh(m, seed)))
        print(f"ECDH m={m} gotowe", flush=True)
    return rows


def write_environment(folder):
    environment = {"platform": platform.platform(), "machine": platform.machine(),
                   "python": platform.python_version(), "cpu_count": os.cpu_count(),
                   "cpu_affinity": (len(os.sched_getaffinity(0))
                                    if hasattr(os, "sched_getaffinity") else None),
                   "base_seed": BASE_SEED, "repeats": REPEATS,
                   "tls": bool(os.environ.get("PSI_TLS"))}
    (folder / "environment.json").write_text(json.dumps(environment, indent=2))


def main(axis=None, value=None):
    rows = []
    if axis != "ecdh":
        rows += measure_grid([axis] if axis in GRID else GRID, value)
    if axis in (None, "ecdh"):
        rows += measure_ecdh()
    folder = results_dir()
    append_csv(folder / "psi_grid.csv", rows, KEY_FIELDS, FIELDS)
    write_environment(folder)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] not in (*GRID, "grid", "ecdh"):
        raise SystemExit(__doc__)
    main(sys.argv[1] if len(sys.argv) > 1 else None,
         int(sys.argv[2]) if len(sys.argv) > 2 else None)
