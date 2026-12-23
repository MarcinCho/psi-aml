"""Szybka wersja odległości (Graph) musi dawać to samo co dist_excluding_self."""
import random

import numpy as np
import pytest

from detection import D_CAP, build_adj, dist_excluding_self
from ellipticpp_kotwice import Graph


@pytest.mark.parametrize("seed", range(20))
def test_graph_matches_plain_search(seed):
    rnd = random.Random(seed)
    n = 60
    pairs = [(rnd.randrange(n), rnd.randrange(n)) for _ in range(70)]
    edges = [(a, b) for a, b in pairs if a != b]
    sources = set(rnd.sample(range(n), 6))
    adj, _, _ = build_adj(edges)
    expected = dist_excluding_self(adj, sources)
    member = np.zeros(n, bool)
    member[list(sources)] = True
    features = Graph(np.array(edges), n).features(member)
    for node in range(n):
        assert features[node, 0] == expected.get(node, D_CAP + 1)
        assert features[node, 1] == len(adj[node] & sources)
