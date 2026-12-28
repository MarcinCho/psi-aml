"""
detection.py — czy kotwice z PSI poprawiają detekcję na danych syntetycznych?

Generator tworzy graf transakcji pięciu instytucji w 49 krokach czasowych:
  - tło: transakcje legalne połączone z niedawnymi, w 80% z tej samej instytucji,
  - łańcuchy prania pieniędzy długości 8-15, które na każdym ogniwie przechodzą
    do innej instytucji z prawdopodobieństwem HOP_P.

Przebieg badania:
  1. Instytucje tworzą listy z nielegalnych transakcji kroków 1-34.
  2. Protokół PSI wyznacza z list kotwice.
  3. Las losowy ocenia transakcje z kroków 35-49, raz bez kotwic, a raz z nimi.
Topologia grafu jest jawna, jak w blockchainie. Prywatne są tylko etykiety, więc
instytucja zna wyłącznie te ze swojej listy (perspektywa lokalna). Perspektywa
globalna zna wszystkie etykiety z uczenia i służy też do pokazania, o ile wynik
zawyża losowy podział danych.

Uruchomienie: python3 detection.py             # wynik główny, 5 ziaren
              python3 detection.py --checks    # 20 nowych ziaren i losowe kotwice
              python3 detection.py --matched   # porównanie przy tej samej precyzji
"""
import random
import secrets
import statistics
import sys
from collections import defaultdict, deque
from dataclasses import dataclass

from sklearn.metrics import (average_precision_score, precision_recall_curve,
                             precision_recall_fscore_support)

import psi_threshold
from evaluation import forest, mean_ci
from results import results_dir, write_csv

T_STEPS = 49
TRAIN_MAX = 34            # ostatni krok okna uczenia
N_SILOS = 5
BG_PER_STEP = 60          # legalne transakcje na krok i instytucję
N_CHAINS = 120            # łańcuchy prania pieniędzy
HOP_P = 0.4               # prawdopodobieństwo przejścia do innej instytucji
RECENT = 300              # z tylu ostatnich transakcji instytucji losuje się poprzednika
PSI_T = 2
D_CAP = 4                 # zasięg przeszukiwania grafu, "poza zasięgiem" = D_CAP + 1
SEEDS = range(101, 106)
CHECK_SEEDS = range(201, 221)
SCORE_NAMES = ("precision", "recall", "f1", "pr_auc")


@dataclass
class Scenario:
    nodes: dict           # transakcja -> (instytucja, krok, etykieta 1 = nielegalna)
    watchlists: list
    anchors: set
    adj: dict
    indeg: dict
    outdeg: dict


# ---------- generator ----------

def generate(seed, hop_p=HOP_P, cut_at=None, n_chains=N_CHAINS, bg_per_step=BG_PER_STEP):
    """Zwraca (nodes, edges). Przy podanym cut_at łańcuch rozpoczęty do tego kroku
    nie wychodzi poza niego."""
    rnd = random.Random(seed)
    nodes, edges = {}, []
    recent = defaultdict(list)

    def add_node(silo, step, label):
        node = len(nodes)
        nodes[node] = (silo, step, label)
        recent[silo].append(node)
        return node

    def link_to_recent(silo, node):
        pool = recent[silo][-RECENT:]
        if pool:
            edges.append((rnd.choice(pool), node))

    for step in range(1, T_STEPS + 1):
        for silo in range(N_SILOS):
            for _ in range(bg_per_step):
                node = add_node(silo, step, 0)
                for _ in range(rnd.randint(1, 2)):
                    source = silo if rnd.random() < 0.8 else rnd.randrange(N_SILOS)
                    link_to_recent(source, node)

    for _ in range(n_chains):
        start = rnd.randint(1, T_STEPS - 8)
        silo = rnd.randrange(N_SILOS)
        previous = None
        for step in range(start, start + rnd.randint(8, 15)):
            if step > T_STEPS or (cut_at and start <= cut_at < step):
                break
            node = add_node(silo, step, 1)
            if previous is not None:
                edges.append((previous, node))
            link_to_recent(silo, node)      # wtopienie łańcucha w tło
            previous = node
            if rnd.random() < hop_p:
                silo = rnd.choice([other for other in range(N_SILOS) if other != silo])
    return nodes, edges


def build_watchlists(nodes, edges, train_max):
    """Na listę instytucji trafiają nielegalne transakcje własne i sąsiadujące z własnymi."""
    neighbour_silos = defaultdict(set)
    for a, b in edges:
        neighbour_silos[a].add(nodes[b][0])
        neighbour_silos[b].add(nodes[a][0])
    watchlists = [set() for _ in range(N_SILOS)]
    for node, (silo, step, label) in nodes.items():
        if label == 1 and step <= train_max:
            for k in {silo} | neighbour_silos[node]:
                watchlists[k].add(str(node))
    return [sorted(watchlist) for watchlist in watchlists]


def build_adj(edges):
    adj, indeg, outdeg = defaultdict(set), defaultdict(int), defaultdict(int)
    for a, b in edges:
        adj[a].add(b)
        adj[b].add(a)
        outdeg[a] += 1
        indeg[b] += 1
    return adj, indeg, outdeg


def prepare(seed, t=PSI_T, **generator):
    """Graf, listy instytucji i kotwice wyznaczone przez protokół."""
    nodes, edges = generate(seed, **generator)
    watchlists = build_watchlists(nodes, edges, TRAIN_MAX)
    result, _ = psi_threshold.run_aggregator(watchlists, secrets.token_bytes(32), t)
    assert result == psi_threshold.ground_truth(watchlists, t), "PSI niezgodne ze stanem faktycznym"
    return Scenario(nodes, watchlists, {int(x) for x in result}, *build_adj(edges))


def random_anchors(nodes, n, seed):
    """Kontrola: tyle samo losowych transakcji z okna uczenia zamiast kotwic."""
    pool = sorted(node for node, (_, step, _) in nodes.items() if step <= TRAIN_MAX)
    return set(random.Random(seed ^ 0xA5C).sample(pool, n))


# ---------- cechy ----------

def dist_excluding_self(adj, sources, cap=D_CAP):
    """Odległość każdego węzła do najbliższego źródła INNEGO niż on sam.

    Przeszukiwanie wszerz pamięta dla węzła dwa najbliższe różne źródła. Bez pominięcia
    samego węzła znana transakcja nielegalna miałaby odległość 0, więc cecha
    powtarzałaby etykietę i model niczego więcej by się nie nauczył.
    """
    nearest = defaultdict(list)       # węzeł -> najwyżej dwie pary (odległość, źródło)
    queue = deque()
    for source in sources:
        nearest[source].append((0, source))
        queue.append((source, source, 0))
    while queue:
        node, source, dist = queue.popleft()
        if dist >= cap:
            continue
        for neighbour in adj[node]:
            found = nearest[neighbour]
            if len(found) < 2 and all(other != source for _, other in found):
                found.append((dist + 1, source))
                queue.append((neighbour, source, dist + 1))
    result = {}
    for node, found in nearest.items():
        others = [dist for dist, source in found if source != node]
        if others:
            result[node] = min(others)
    return result


def features(scenario, anchors, known_illicit):
    """Zwraca {transakcja: (cechy bazowe, cechy z kotwic)}.

    Odległość do znanej transakcji nielegalnej liczy się tak samo jak do kotwicy. Dzięki
    temu przyrost jakości pokazuje wiedzę od innych instytucji, a nie nową postać cechy.
    """
    to_known = dist_excluding_self(scenario.adj, known_illicit)
    to_anchor = dist_excluding_self(scenario.adj, anchors)
    result = {}
    for node, (silo, _, _) in scenario.nodes.items():
        neighbours = scenario.adj[node]
        other_silo = sum(scenario.nodes[v][0] != silo for v in neighbours)
        known = sum(v in known_illicit for v in neighbours)
        base = [scenario.indeg[node], scenario.outdeg[node], len(neighbours), other_silo,
                known / max(1, len(neighbours)), to_known.get(node, D_CAP + 1)]
        from_anchors = [to_anchor.get(node, D_CAP + 1), sum(v in anchors for v in neighbours)]
        result[node] = (base, from_anchors)
    return result


# ---------- ocena ----------

def split_data(nodes, feats, split, with_anchors, seed, silo=None):
    """Dane uczące i testowe jednej instytucji albo wszystkich (silo=None)."""
    rnd = random.Random(seed)
    X_train, y_train, X_test, y_test = [], [], [], []
    for node, (node_silo, step, label) in nodes.items():
        if silo is not None and node_silo != silo:
            continue
        base, from_anchors = feats[node]
        in_train = step <= TRAIN_MAX if split == "temporal" else rnd.random() < 0.7
        (X_train if in_train else X_test).append(base + from_anchors if with_anchors else base)
        (y_train if in_train else y_test).append(label)
    return X_train, y_train, X_test, y_test


def fit_and_score(data, seed):
    """Zwraca (miary w kolejności SCORE_NAMES, prawdopodobieństwa klasy nielegalnej)."""
    X_train, y_train, X_test, y_test = data
    model = forest(seed).fit(X_train, y_train)
    # predict() nie zgłasza transakcji ocenionej dokładnie na 0,5, a evaluation.scores() zgłasza.
    # Zapisane wyniki powstały przy tej regule. Druga daje nieco inne miary, ale te same wnioski.
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, model.predict(X_test), average="binary", zero_division=0)
    probability = model.predict_proba(X_test)[:, 1]
    return (precision, recall, f1, average_precision_score(y_test, probability)), probability


def local_results(scenario, anchors, seed):
    """Dla każdej instytucji: (etykiety testowe, wynik bez kotwic, wynik z kotwicami)."""
    results = []
    for silo, watchlist in enumerate(scenario.watchlists):
        feats = features(scenario, anchors, {int(x) for x in watchlist})
        data = [split_data(scenario.nodes, feats, "temporal", with_anchors, seed, silo)
                for with_anchors in (False, True)]
        results.append((data[0][3], *(fit_and_score(d, seed) for d in data)))
    return results


def local_scores(scenario, anchors, seed):
    """Miary bez kotwic i z kotwicami, uśrednione po instytucjach."""
    results = local_results(scenario, anchors, seed)
    return [tuple(statistics.mean(result[i][0][m] for result in results)
                  for m in range(len(SCORE_NAMES))) for i in (1, 2)]


# ---------- wynik główny ----------

def rounded(values, suffix=""):
    return {name + suffix: round(value, 4) for name, value in zip(SCORE_NAMES, values)}


def run_seed(seed):
    """Wiersze wyników jednego ziarna w perspektywie globalnej i lokalnej."""
    scenario = prepare(seed)
    nodes, anchors = scenario.nodes, scenario.anchors
    size = {"n_nodes": len(nodes), "n_edges": sum(scenario.indeg.values()),
            "n_illicit": sum(label for _, _, label in nodes.values()),
            "n_anchors": len(anchors),
            "n_watchlist_avg": sum(map(len, scenario.watchlists)) / N_SILOS}

    def row(perspective, split, with_anchors, values):
        return {"seed": seed, "perspective": perspective, "split": split,
                "anchors": int(with_anchors), **size, **rounded(values)}

    known = {node for node, (_, step, label) in nodes.items() if label == 1 and step <= TRAIN_MAX}
    feats = features(scenario, anchors, known)
    rows = []
    for split in ("temporal", "random"):
        for with_anchors in (False, True):
            values, _ = fit_and_score(split_data(nodes, feats, split, with_anchors, seed), seed)
            rows.append(row("global", split, with_anchors, values))
    for with_anchors, values in enumerate(local_scores(scenario, anchors, seed)):
        rows.append(row("local", "temporal", with_anchors, values))
    return rows


def summarise(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["perspective"], row["split"], row["anchors"]].append(row)
    summary = []
    for (perspective, split, anchors), group in sorted(groups.items()):
        mean = {name: round(statistics.mean(row[name] for row in group), 4) for name in SCORE_NAMES}
        summary.append({"perspective": perspective, "split": split, "anchors": anchors,
                        "f1_mean": mean["f1"],
                        "f1_std": round(statistics.stdev(row["f1"] for row in group), 4),
                        "precision_mean": mean["precision"], "recall_mean": mean["recall"],
                        "pr_auc_mean": mean["pr_auc"]})
    return summary


def main(folder):
    rows = [row for seed in SEEDS for row in run_seed(seed)]
    write_csv(folder / "detection_bridge.csv", rows)
    summary = summarise(rows)
    write_csv(folder / "detection_summary.csv", summary)
    for row in summary:
        print(*row.values())


# ---------- --checks: nowe ziarna i losowe kotwice ----------

def check_seed(seed):
    scenario = prepare(seed)
    kinds = {"psi": scenario.anchors,
             "random_anchors": random_anchors(scenario.nodes, len(scenario.anchors), seed)}
    rows = []
    for kind, anchors in kinds.items():
        without, with_anchors = map(rounded, local_scores(scenario, anchors, seed))
        row = {"seed": seed, "check": kind, "hop_p": HOP_P, "n_anchors": len(anchors)}
        for name in ("recall", "precision", "f1", "pr_auc"):
            row[f"{name}_without"], row[f"{name}_with"] = without[name], with_anchors[name]
        rows.append(row)
    return rows


def paired_difference(with_anchors, without):
    """Średnie obu serii i ich różnica z 95-procentowym przedziałem ufności."""
    difference, low, high = mean_ci([a - b for a, b in zip(with_anchors, without)])
    return {"without_mean": round(statistics.mean(without), 4),
            "with_mean": round(statistics.mean(with_anchors), 4),
            "diff_mean": round(difference, 4), "ci95_low": round(low, 4),
            "ci95_high": round(high, 4), "n_seeds": len(without)}


def summarise_checks(rows):
    summary = []
    for kind in ("psi", "random_anchors"):
        group = [row for row in rows if row["check"] == kind]
        for name in ("recall", "pr_auc", "precision", "f1"):
            summary.append({"check": kind, "hop_p": HOP_P, "metric": name, **paired_difference(
                [row[f"{name}_with"] for row in group], [row[f"{name}_without"] for row in group])})
    return summary


def checks(folder):
    """Wzrost pełności tylko przy prawdziwych kotwicach oznaczałby, że niosą one informację."""
    rows = [row for seed in CHECK_SEEDS for row in check_seed(seed)]
    write_csv(folder / "detection_checks.csv", rows)
    summary = summarise_checks(rows)
    write_csv(folder / "detection_checks_summary.csv", summary)
    for row in summary:
        print(*row.values())


# ---------- --matched: porównanie przy tej samej precyzji lub pełności ----------

def operating_point(y, probability, target, fixed):
    """Próg modelu, który utrzymuje precyzję (fixed="precision") lub pełność
    (fixed="recall") co najmniej na poziomie target i maksymalizuje drugą miarę.
    Zwraca (próg, precyzja, pełność) albo None."""
    best = None
    for precision, recall, threshold in zip(*precision_recall_curve(y, probability)):
        held, other = (precision, recall) if fixed == "precision" else (recall, precision)
        if held >= target and (best is None or (other, threshold) > best[0]):
            best = (other, threshold), (threshold, precision, recall)
    return best and best[1]


def matched_seed(seed):
    scenario = prepare(seed)
    rows = []
    results = local_results(scenario, scenario.anchors, seed)
    for silo, (y, (without, probability), (with_anchors, _)) in enumerate(results):
        row = {"seed": seed, "silo": silo, "n_anchors": len(scenario.anchors),
               "n_test": len(y), "n_test_illicit": sum(y),
               "precision_with": round(with_anchors[0], 4),
               "recall_with": round(with_anchors[1], 4),
               "precision_without_05": round(without[0], 4),
               "recall_without_05": round(without[1], 4)}
        for fixed, target, suffix in (("precision", with_anchors[0], "matchP"),
                                      ("recall", with_anchors[1], "matchR")):
            point = operating_point(y, probability, target, fixed)
            for i, name in enumerate(("thr", "precision", "recall")):
                row[f"{name}_without_{suffix}"] = round(point[i], 4) if point else ""
        rows.append(row)
    return rows


def summarise_matched(rows):
    def seed_means(column):
        by_seed = defaultdict(list)
        for row in rows:
            if row[column] != "":
                by_seed[row["seed"]].append(row[column])
        return [statistics.mean(values) for values in by_seed.values()]

    comparisons = (
        ("recall_at_matched_precision", "recall_with", "recall_without_matchP"),
        ("precision_achieved_matchP", "precision_with", "precision_without_matchP"),
        ("precision_at_matched_recall", "precision_with", "precision_without_matchR"),
        ("recall_achieved_matchR", "recall_with", "recall_without_matchR"),
        ("recall_at_threshold_05", "recall_with", "recall_without_05"),
        ("precision_at_threshold_05", "precision_with", "precision_without_05"))
    columns = ("with_mean", "without_mean", "diff_mean", "ci95_low", "ci95_high", "n_seeds")
    summary = []
    for name, with_anchors, without in comparisons:
        result = paired_difference(seed_means(with_anchors), seed_means(without))
        summary.append({"comparison": name, **{column: result[column] for column in columns}})
    return summary


def matched(folder):
    """Czy kotwice dają coś ponad samo obniżenie progu decyzyjnego?

    Próg modelu bez kotwic dobiera się na oknie testowym, co działa na jego korzyść."""
    rows = [row for seed in CHECK_SEEDS for row in matched_seed(seed)]
    write_csv(folder / "detection_matched_precision.csv", rows)
    summary = summarise_matched(rows)
    write_csv(folder / "detection_matched_precision_summary.csv", summary)
    for row in summary:
        print(*row.values())


if __name__ == "__main__":
    modes = {"--checks": checks, "--matched": matched}
    modes.get(sys.argv[1] if len(sys.argv) > 1 else "", main)(results_dir())
