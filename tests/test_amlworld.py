"""Test AMLworld na małym, sztucznym pliku w formacie zbioru."""
import csv
import random

import numpy as np
import pytest
from sklearn.metrics import average_precision_score

import amlworld_kotwice as am

HEADER = ["Timestamp", "From Bank", "Account", "To Bank", "Account", "Amount Received",
          "Receiving Currency", "Amount Paid", "Payment Currency", "Payment Format",
          "Is Laundering"]


@pytest.fixture
def data_file(tmp_path):
    """24 banki po 30 rachunków. Mała grupa rachunków stale pierze pieniądze."""
    rnd = random.Random(1)
    launderers = [(bank, account) for bank in range(24) for account in range(3)]
    path = tmp_path / "t.csv"
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(HEADER)
        for day in range(1, 13):
            for _ in range(1500):
                illicit = rnd.random() < 0.1
                sender, receiver = (rnd.sample(launderers, 2) if illicit else
                                    [(rnd.randrange(24), rnd.randrange(30)) for _ in range(2)])
                writer.writerow([f"2022/09/{day:02d} {rnd.randrange(24):02d}:00",
                                 f"{sender[0]:03d}", f"A{sender[1]}",
                                 f"{receiver[0]:03d}", f"A{receiver[1]}", 5, "Euro",
                                 rnd.randrange(1, 999), "Euro", "ACH", int(illicit)])
    return path


def test_watchlists_do_not_leak_later_labels(data_file):
    data = am.load(data_file)
    windows = [am.in_days(data, days) for days in (am.LIST_DAYS, am.TRAIN_DAYS, am.TEST_DAYS)]
    assert sum(window.astype(int) for window in windows).max() == 1 and data["day"].max() == 12
    banks = am.largest_banks(data, 5)
    before = am.build_watchlists(data, banks)
    outside = ~windows[0]
    data["y"][outside] = 1 - data["y"][outside]     # etykiety spoza okna list nic nie zmieniają
    assert (am.build_watchlists(data, banks) == before).all()
    # bank ma na liście tylko rachunki z transakcji, w których był stroną
    for watchlist, bank in zip(before, banks):
        own = windows[0] & (data["y"] == 1) & am.involves(data, bank)
        assert set(np.flatnonzero(watchlist)) == set(data["src"][own]) | set(data["dst"][own])


def test_account_features_match_plain_search(data_file):
    data = am.load(data_file)
    view = am.BankView(data, am.largest_banks(data, 1)[0])
    members = np.zeros(view.n_accounts, bool)
    members[[3, 50]] = True
    features = view.account_features(members)
    adj = [set(view.adj[i].indices) for i in range(view.n_accounts)]
    expected = {3: 0, 50: 0}
    front = [3, 50]
    for radius in range(1, am.D_CAP + 1):
        front = [v for v in {w for u in front for w in adj[u]} if v not in expected]
        expected.update(dict.fromkeys(front, radius))
    for account in range(view.n_accounts):
        assert features[account, 0] == expected.get(account, am.D_CAP + 1)
        assert features[account, 1] == len(adj[account] & {3, 50})


def test_average_precision_matches_sklearn():
    rng = np.random.default_rng(0)
    y = rng.random(500) < 0.1
    probability = np.round(rng.random(500), 1)      # dużo równych ocen
    ranking = am.rank(y, np.arange(500), probability)
    assert am.average_precision(ranking, np.ones(500)) == \
        pytest.approx(average_precision_score(y, probability))
    weight = rng.integers(0, 4, 500).astype(float)
    assert am.average_precision(ranking, weight[ranking.group]) == \
        pytest.approx(average_precision_score(y, probability, sample_weight=weight))


def test_whole_study(data_file, tmp_path, monkeypatch):
    monkeypatch.setattr(am, "N_BOOTSTRAP", 20)
    assert am.main(2, data_file, tmp_path) in (True, False)
    with open(tmp_path / "amlworld_kotwice_podsumowanie.csv") as f:
        assert len(list(csv.DictReader(f))) == 25
