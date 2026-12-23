"""
amlworld_kotwice.py — czy kotwice z PSI poprawiają detekcję na zbiorze AMLworld?

AMLworld (Altman i in., 2023) to dane syntetyczne, ale każdy rachunek ma w nich
przypisany bank, więc przydziału do instytucji nie trzeba losować. Etykiety mają
transakcje, a elementami list są rachunki. Stąd trzy rozłączne okna:
  dni 1-6   listy banków, kotwice i graf znany bankowi,
  dni 7-8   uczenie,
  dni 9-10  test.
Gdyby listy obejmowały okno uczenia, zdradzałyby modelowi etykiety.

Bank widzi i ocenia tylko transakcje, w których jest stroną. Kotwice dostaje bez
informacji o posiadaczach. Zanim powstanie jakikolwiek model, skrypt sprawdza, czy
nowe dla banku kotwice w ogóle dotyczą ocenianych transakcji.

Uruchomienie: python3 amlworld_kotwice.py [liczba_ziaren]
              python3 amlworld_kotwice.py --zasieg     # tylko zasięg kotwic
              python3 amlworld_kotwice.py --kontrole   # kontrole dodane po poznaniu wyniku
"""
import csv
import secrets
import sys
from dataclasses import dataclass
from datetime import date

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

import psi_threshold
from detection import D_CAP
from evaluation import forest
from results import DATA_DIR, results_dir, write_csv

DATA_FILE = DATA_DIR / "amlworld" / "HI-Small_Trans.csv"
LIST_DAYS, TRAIN_DAYS, TEST_DAYS = (1, 6), (7, 8), (9, 10)
CONSORTIUM_SIZES = (5, 10, 20)
MIN_REACH = 30            # tyle nielegalnych transakcji testu muszą dotyczyć nowe kotwice
MIN_BANK_ILLICIT = 10     # od tylu nielegalnych transakcji banku liczy się jego PR-AUC
ALERT_SHARE = 0.01        # część transakcji, którą bank może sprawdzić ręcznie
MODELS = ("bez", "psi_t2", "psi_t3", "losowe", "suma_list")
METRICS = ("pelnosc", "pr_auc", "precyzja", "f1", "pelnosc_top1proc")
FIRST_SEED = 701
N_BOOTSTRAP = 1000


# ---------- dane ----------

def read_transactions(path):
    """Czyta CSV do tablic. Rachunki, banki, waluty i formaty dostają kolejne numery."""
    accounts, currencies_in, currencies_out, formats, banks = {}, {}, {}, {}, {}

    def number(codes, value):
        return codes.setdefault(value, len(codes))

    rows = []
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)
        for (timestamp, from_bank, from_account, to_bank, to_account, _,
             currency_in, paid, currency_out, payment_format, label) in reader:
            day, hour = timestamp.split(" ")
            rows.append((date(*map(int, day.split("/"))).toordinal(), int(hour[:2]),
                         number(accounts, (from_bank, from_account)),
                         number(accounts, (to_bank, to_account)), float(paid),
                         number(currencies_in, currency_in), number(currencies_out, currency_out),
                         number(formats, payment_format), int(label)))
    names = ("day", "hour", "src", "dst", "paid", "rcur", "pcur", "fmt", "y")
    types = (np.int32, np.int8, np.int32, np.int32, float, np.int8, np.int8, np.int8, np.int8)
    data = {name: np.array(column, dtype) for name, dtype, column in zip(names, types, zip(*rows))}
    data["day"] = (data["day"] - data["day"].min() + 1).astype(np.int16)
    data["bank"] = np.array([number(banks, bank) for bank, _ in accounts], np.int32)
    data["bank_ids"] = np.array(list(banks))
    data["ids"] = np.array(["|".join(account) for account in accounts])
    return data


def load(path):
    """Słownik tablic. Kolumny transakcji: dzień (od 1), godzina, rachunek nadawcy (src)
    i odbiorcy (dst), kwota, waluty, format i etykieta (y). Kolumny rachunków: bank, ids."""
    cache = f"{path}.npz"
    try:
        return dict(np.load(cache))
    except FileNotFoundError:
        data = read_transactions(path)
        np.savez(cache, **data)
        return data


def in_days(data, days):
    first, last = days
    return (data["day"] >= first) & (data["day"] <= last)


def involves(data, bank):
    """Transakcje, w których bank jest stroną."""
    return (data["bank"][data["src"]] == bank) | (data["bank"][data["dst"]] == bank)


# ---------- listy i kotwice ----------

def largest_banks(data, n):
    """Banki o największej liczbie transakcji w oknie list."""
    window = in_days(data, LIST_DAYS)
    sender, receiver = (data["bank"][data[side][window]] for side in ("src", "dst"))
    n_banks = len(data["bank_ids"])
    count = np.bincount(sender, minlength=n_banks) + \
        np.bincount(receiver[sender != receiver], minlength=n_banks)
    return np.argsort(-count, kind="stable")[:n]


def build_watchlists(data, banks):
    """Tablica bank x rachunek: obie strony nielegalnych transakcji banku z okna list."""
    illicit = in_days(data, LIST_DAYS) & (data["y"] == 1)
    watchlists = np.zeros((len(banks), len(data["bank"])), bool)
    for i, bank in enumerate(banks):
        own = illicit & involves(data, bank)
        watchlists[i, data["src"][own]] = watchlists[i, data["dst"][own]] = True
    return watchlists


def find_anchors(data, watchlists, t):
    """Maska rachunków, które protokół PSI odnalazł na co najmniej t listach."""
    lists = [[str(account) for account in data["ids"][watchlist]] for watchlist in watchlists]
    result, _ = psi_threshold.run_aggregator(lists, secrets.token_bytes(32), t)
    assert result == psi_threshold.ground_truth(lists, t), "PSI niezgodne ze stanem faktycznym"
    return watchlists.sum(axis=0) >= t


def random_anchors(data, anchors, rng):
    """Kontrola: losowe rachunki o podobnej liczbie transakcji co kotwice."""
    window = in_days(data, LIST_DAYS)
    degree = np.bincount(np.r_[data["src"][window], data["dst"][window]], minlength=len(anchors))
    group = np.where(degree > 0, np.log2(np.maximum(degree, 1)).astype(int), -1)
    control = np.zeros(len(anchors), bool)
    for g in np.unique(group[anchors]):
        pool = np.flatnonzero((group == g) & ~anchors)
        n = min(int((group[anchors] == g).sum()), len(pool))
        control[rng.choice(pool, n, replace=False)] = True
    return control


# ---------- to, co widzi bank ----------

class BankView:
    """Transakcje banku z okna uczenia i testu oraz graf jego transakcji z okna list."""

    def __init__(self, data, bank):
        self.data = data
        own = involves(data, bank)
        self.train, self.test = (np.flatnonzero(own & in_days(data, days))
                                 for days in (TRAIN_DAYS, TEST_DAYS))
        known = own & in_days(data, LIST_DAYS)
        source, target = data["src"][known], data["dst"][known]
        n = self.n_accounts = len(data["bank"])
        self.sent = np.bincount(source, minlength=n)
        self.received = np.bincount(target, minlength=n)
        between = source != target
        ends = np.r_[source[between], target[between]], np.r_[target[between], source[between]]
        self.adj = coo_matrix((np.ones(len(ends[0]), np.float32), ends), shape=(n, n)).tocsr()
        self.adj.data[:] = 1      # wielokrotne przelewy to jedna krawędź

    def account_features(self, members):
        """Dla każdego rachunku: odległość do zbioru (0 = należy do niego) i liczba
        sąsiadów ze zbioru. Zbiór pochodzi z dni sprzed oceny, więc rachunku nie
        trzeba pomijać."""
        distance = np.full(self.n_accounts, D_CAP + 1, np.float32)
        distance[members] = 0
        front = members.astype(np.float32)
        neighbours = self.adj @ front
        for radius in range(1, D_CAP + 1):
            reached = (self.adj @ front > 0) & (distance > D_CAP)
            distance[reached] = radius
            front = reached.astype(np.float32)
        return np.c_[distance, neighbours]

    def set_features(self, members):
        """Cechy względem zbioru dla obu stron transakcji: (uczenie, test)."""
        values = self.account_features(members)
        return [np.c_[values[self.data["src"][rows]], values[self.data["dst"][rows]]]
                for rows in (self.train, self.test)]

    def base_features(self, watchlist):
        """Cechy transakcji i cechy względem własnej listy banku: (uczenie, test)."""
        data, parts = self.data, []
        for rows, own_list in zip((self.train, self.test), self.set_features(watchlist)):
            source, target = data["src"][rows], data["dst"][rows]
            transaction = np.column_stack([
                np.log1p(data["paid"][rows]), data["hour"][rows], data["rcur"][rows],
                data["pcur"][rows], data["fmt"][rows], data["bank"][source] == data["bank"][target],
                source == target, self.sent[source], self.received[source],
                self.sent[target], self.received[target]]).astype(np.float32)
            parts.append(np.c_[transaction, own_list])
        return parts

    def distance_to(self, members, rows):
        """Odległość bliższej ze stron transakcji do zbioru."""
        distance = self.account_features(members)[:, 0]
        return np.minimum(distance[self.data["src"][rows]], distance[self.data["dst"][rows]])


def fit_predict(view, features, seed):
    """Prawdopodobieństwa klasy nielegalnej dla transakcji testowych banku."""
    X_train, X_test = features
    model = forest(seed).fit(X_train, view.data["y"][view.train])
    assert set(model.classes_) == {0, 1}, "bank bez obu klas w oknie uczenia"
    return model.predict_proba(X_test)[:, 1].astype(np.float32)


# ---------- zasięg kotwic ----------

def count_reached(data, watchlists, banks, anchors):
    """(nielegalne transakcje testu przy nowej dla banku kotwicy, wszystkie nielegalne)"""
    reached = total = 0
    for watchlist, bank in zip(watchlists, banks):
        view = BankView(data, bank)
        illicit = view.test[data["y"][view.test] == 1]
        reached += int((view.distance_to(anchors & ~watchlist, illicit) <= 1).sum())
        total += len(illicit)
    return reached, total


def choose_consortium(data):
    """Najmniejsza liczba banków, przy której badanie może cokolwiek rozstrzygnąć."""
    rows, chosen = [], None
    for n in CONSORTIUM_SIZES:
        banks = largest_banks(data, n)
        watchlists = build_watchlists(data, banks)
        for t in (2, 3):
            anchors = find_anchors(data, watchlists, t)
            reached, total = count_reached(data, watchlists, banks, anchors)
            new = np.mean([(anchors & ~watchlist).sum() for watchlist in watchlists])
            rows.append({"n": n, "t": t,
                         "dlugosci_list": "|".join(map(str, watchlists.sum(axis=1))),
                         "n_kotwic": int(anchors.sum()),
                         "nowe_kotwice_srednio": round(float(new), 1),
                         "illicit_test": total, "illicit_w_zasiegu_nowych": reached,
                         "wystarcza": reached >= MIN_REACH})
            print(*rows[-1].values(), flush=True)
            if t == 2 and reached >= MIN_REACH and chosen is None:
                chosen = n
    return chosen, rows


# ---------- miary ----------

@dataclass
class Ranking:
    """Transakcje testowe banku od najwyższej oceny. Sortuje się je raz, bo w bootstrapie
    zmieniają się tylko wagi."""
    y: np.ndarray
    group: np.ndarray         # grupa, którą losuje bootstrap
    n_alerts: int             # ile transakcji ma ocenę co najmniej 0,5
    n_budget: int             # ile mieści się w ALERT_SHARE
    ends: np.ndarray          # ostatnie pozycje serii o równej ocenie


def rank(y, group, probability):
    order = np.argsort(-probability, kind="stable")
    ordered = probability[order]
    return Ranking(y[order].astype(float), group[order], int((ordered >= 0.5).sum()),
                   max(1, round(ALERT_SHARE * len(ordered))),
                   np.r_[np.flatnonzero(np.diff(ordered)), len(ordered) - 1])


def average_precision(ranking, weight):
    """PR-AUC z wagami obserwacji. Transakcje o równej ocenie tworzą jeden próg."""
    hits = np.cumsum(weight * ranking.y)[ranking.ends]
    flagged = np.cumsum(weight)[ranking.ends]
    if hits[-1] == 0:
        return np.nan
    precision = hits / np.maximum(flagged, 1e-12)
    return float(np.sum(np.diff(np.r_[0, hits]) * precision) / hits[-1])


def consortium_scores(rankings, group_weight=None):
    """Miary w kolejności METRICS. PR-AUC to średnia z banków, pozostałe liczy się łącznie."""
    hits = alerts = illicit = budget_hits = 0.0
    pr_auc = []
    for ranking in rankings:
        weight = np.ones(len(ranking.y)) if group_weight is None else group_weight[ranking.group]
        weighted = weight * ranking.y
        hits += weighted[:ranking.n_alerts].sum()
        alerts += weight[:ranking.n_alerts].sum()
        illicit += weighted.sum()
        budget_hits += weighted[:ranking.n_budget].sum()
        if ranking.y.sum() >= MIN_BANK_ILLICIT:
            pr_auc.append(average_precision(ranking, weight))
    recall, precision = hits / max(illicit, 1e-12), hits / max(alerts, 1e-12)
    return np.array([recall, np.nanmean(pr_auc) if pr_auc else np.nan, precision,
                     2 * recall * precision / max(recall + precision, 1e-12),
                     budget_hits / max(illicit, 1e-12)])


def bootstrap_groups(data):
    """Transakcje, które trzeba losować razem: połączone nielegalne z okna testu, a wśród
    legalnych te od jednego nadawcy."""
    test = in_days(data, TEST_DAYS)
    n = len(data["bank"])
    illicit = test & (data["y"] == 1)
    ends = data["src"][illicit], data["dst"][illicit]
    links = coo_matrix((np.ones(illicit.sum()), ends), (n, n))
    _, component = connected_components(links, directed=False)
    group = np.where(data["y"] == 1, component[data["src"]], n + data["src"])
    numbered = np.full(len(group), -1)
    numbered[test] = np.unique(group[test], return_inverse=True)[1]
    return numbered


# ---------- badanie ----------

def rank_all(data, banks, n_seeds, rng):
    """Uczy wszystkie modele. Zwraca {(model, numer ziarna): [Ranking każdego banku]}."""
    watchlists = build_watchlists(data, banks)
    members = {"psi_t2": find_anchors(data, watchlists, 2),
               "psi_t3": find_anchors(data, watchlists, 3), "suma_list": watchlists.any(axis=0)}
    group = bootstrap_groups(data)
    views = [BankView(data, bank) for bank in banks]
    rankings = {(name, i): [] for name in MODELS for i in range(n_seeds)}
    for i in range(n_seeds):
        members["losowe"] = random_anchors(data, members["psi_t2"], rng)
        for view, watchlist in zip(views, watchlists):
            base = view.base_features(watchlist)
            for name in MODELS:
                features = base
                if name != "bez":
                    extra = view.set_features(members[name])
                    features = [np.c_[part, columns] for part, columns in zip(base, extra)]
                probability = fit_predict(view, features, FIRST_SEED + i)
                rankings[name, i].append(rank(data["y"][view.test], group[view.test], probability))
        print(f"ziarno {i + 1}/{n_seeds}", flush=True)
    return rankings, group.max() + 1


def bootstrap(rankings, n_seeds, n_groups, rng):
    """Tablica losowanie x model x miara. Każde losowanie wybiera grupy i jedno z ziaren."""
    samples = np.empty((N_BOOTSTRAP, len(MODELS), len(METRICS)))
    for b in range(N_BOOTSTRAP):
        weight = np.bincount(rng.integers(0, n_groups, n_groups), minlength=n_groups).astype(float)
        i = int(rng.integers(n_seeds))
        samples[b] = [consortium_scores(rankings[name, i], weight) for name in MODELS]
    return samples


def summarise(values, samples, n_banks, n_illicit):
    """Porównuje modele parami. values: tablica ziarno x model x miara."""
    mean = values.mean(axis=0)
    rows = []
    for name, reference in [(name, "bez") for name in MODELS[1:]] + [("psi_t2", "losowe")]:
        a, b = MODELS.index(name), MODELS.index(reference)
        for j, metric in enumerate(METRICS):
            low, high = np.nanpercentile(samples[:, a, j] - samples[:, b, j], [2.5, 97.5])
            rows.append({"n": n_banks, "wariant": name, "wzgledem": reference, "miara": metric,
                         "wartosc_odniesienia": round(mean[b, j], 4),
                         "wartosc": round(mean[a, j], 4),
                         "zmiana": round(mean[a, j] - mean[b, j], 4),
                         "ci_od": round(low, 4), "ci_do": round(high, 4),
                         "n_illicit_test": n_illicit})
    return rows


def anchors_help(summary):
    """Kotwice pomagają, jeśli rośnie pełność i PR-AUC, a PR-AUC także wobec losowych rachunków."""
    grows = {(row["wariant"], row["wzgledem"], row["miara"]): row["ci_od"] > 0 for row in summary}
    return all(grows[key] for key in (("psi_t2", "bez", "pelnosc"), ("psi_t2", "bez", "pr_auc"),
                                      ("psi_t2", "losowe", "pr_auc")))


def main(n_seeds, path, folder):
    data = load(path)
    n_banks, reach = choose_consortium(data)
    write_csv(folder / "amlworld_zasieg.csv", reach)
    if n_banks is None:
        print("Za mało transakcji w zasięgu nowych kotwic, badanie niczego nie rozstrzygnie")
        return None
    if n_seeds == 0:
        return None

    rng = np.random.default_rng(2026)
    rankings, n_groups = rank_all(data, largest_banks(data, n_banks), n_seeds, rng)
    values = np.array([[consortium_scores(rankings[name, i]) for name in MODELS]
                       for i in range(n_seeds)])
    write_csv(folder / "amlworld_kotwice.csv", [
        {"n": n_banks, "ziarno": FIRST_SEED + i, "wariant": name,
         **dict(zip(METRICS, np.round(values[i, m], 5)))}
        for i in range(n_seeds) for m, name in enumerate(MODELS)])

    n_illicit = int(sum(ranking.y.sum() for ranking in rankings["bez", 0]))
    summary = summarise(values, bootstrap(rankings, n_seeds, n_groups, rng), n_banks, n_illicit)
    write_csv(folder / "amlworld_kotwice_podsumowanie.csv", summary)
    for row in summary:
        print(*row.values())
    helpful = anchors_help(summary)
    print("Hipoteza H2 na AMLworld:", "potwierdzona" if helpful else "nie potwierdzona")
    return helpful


# ---------- kontrole dodane po poznaniu wyniku ----------

def illicit_share_by_distance(data, views, watchlists, anchors):
    """Jak często transakcja testowa jest nielegalna zależnie od odległości do nowej kotwicy."""
    counts = {"nowa_kotwica": [0, 0], "sasiad": [0, 0], "dalej": [0, 0]}
    for view, watchlist in zip(views, watchlists):
        distance = view.distance_to(anchors & ~watchlist, view.test)
        for name, chosen in zip(counts, (distance == 0, distance == 1, distance > 1)):
            counts[name][0] += int(chosen.sum())
            counts[name][1] += int(data["y"][view.test][chosen].sum())
    return [{"kontrola": "udzial_illicit", "grupa": name, "n": n, "illicit": illicit,
             "wartosc": round(illicit / max(n, 1), 5)} for name, (n, illicit) in counts.items()]


def leaked_labels(data, views, watchlists, n_seeds):
    """Kontrola dodatnia: zamiast kotwic rachunki z nielegalnych transakcji uczenia i testu.

    To celowy przeciek etykiet. Gdyby model z niego nie skorzystał, brak wpływu kotwic
    mógłby wynikać z wady metody."""
    illicit = (in_days(data, TRAIN_DAYS) | in_days(data, TEST_DAYS)) & (data["y"] == 1)
    leak = np.zeros(len(data["bank"]), bool)
    leak[data["src"][illicit]] = leak[data["dst"][illicit]] = True
    rankings = {name: [[] for _ in range(n_seeds)] for name in ("bez", "przeciek")}
    for view, watchlist in zip(views, watchlists):
        base = view.base_features(watchlist)
        with_leak = [np.c_[part, extra] for part, extra in zip(base, view.set_features(leak))]
        for name, features in (("bez", base), ("przeciek", with_leak)):
            for i in range(n_seeds):
                probability = fit_predict(view, features, FIRST_SEED + i)
                rankings[name][i].append(rank(data["y"][view.test], view.test, probability))
    rows = []
    for name, by_seed in rankings.items():
        mean = np.mean([consortium_scores(ranking) for ranking in by_seed], axis=0)
        rows += [{"kontrola": f"dodatnia_{metric}", "grupa": name, "n": n_seeds, "illicit": "",
                  "wartosc": round(value, 4)} for metric, value in zip(METRICS, mean)]
    return rows


def controls(path, folder, n_seeds=5):
    data = load(path)
    banks = largest_banks(data, CONSORTIUM_SIZES[0])
    watchlists = build_watchlists(data, banks)
    views = [BankView(data, bank) for bank in banks]
    rows = illicit_share_by_distance(data, views, watchlists, find_anchors(data, watchlists, 2))
    rows += leaked_labels(data, views, watchlists, n_seeds)
    write_csv(folder / "amlworld_kontrole.csv", rows)
    for row in rows:
        print(*row.values())


if __name__ == "__main__":
    argument = sys.argv[1] if len(sys.argv) > 1 else "20"
    if argument == "--kontrole":
        controls(DATA_FILE, results_dir())
    else:
        main(0 if argument == "--zasieg" else int(argument), DATA_FILE, results_dir())
