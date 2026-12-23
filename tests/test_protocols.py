"""Testy pytest: poprawność trzech protokołów i kluczowe niezmienniki.

Uruchomienie:  python3 -m pytest tests -q
Testy nie zapisują niczego do wyniki/.
"""
import hashlib
import hmac
import inspect
import secrets
import threading
import zlib
from multiprocessing import Process

import pytest

import atak_wspolny_k as ak
import common
import experiment
import psi_ecdh
import psi_leader
import psi_threshold
from common import PRIME_321, LABEL_BYTES
from net import serve_one


# ---------- ECDH-PSI ----------

def _run_ecdh(sa, sb, cardinality_only=False):
    srv = serve_one("127.0.0.1", 0)
    th = threading.Thread(target=psi_ecdh.run_sender, args=(sb, srv, 1))
    th.start()
    res, st = psi_ecdh.run_receiver(sa, "127.0.0.1", srv.getsockname()[1],
                                    cardinality_only=cardinality_only)
    th.join()
    srv.close()
    return res, st


def test_ecdh_intersection_and_bytes():
    common_ = [f"w{i}" for i in range(30)]
    sa = common_ + [f"a{i}" for i in range(70)]
    sb = common_ + [f"b{i}" for i in range(50)]
    res, st = _run_ecdh(sa, sb)
    assert res == set(common_)
    # A wysyła: ramka trybu (4+4) + ramka listy (4 + 32*|A|)
    assert st["bytes_sent"] == 8 + 4 + 32 * len(sa)
    assert st["bytes_recv"] == 4 + 32 * len(sa) + 4 + 32 * len(sb)


def test_ecdh_cardinality_only():
    sa = ["x", "y", "z", "q"]
    sb = ["y", "q", "r"]
    card, _ = _run_ecdh(sa, sb, cardinality_only=True)
    assert card == 2


def test_ecdh_disjoint():
    res, _ = _run_ecdh(["a1", "a2"], ["b1", "b2"])
    assert res == set()


def test_ecdh_sender_in_separate_process():
    """Jak w experiment.run_ecdh: strona B w odrębnym procesie."""
    srv = serve_one("127.0.0.1", 0)
    p = Process(target=psi_ecdh.run_sender, args=(["k", "l"], srv, 3))
    p.start()
    res, _ = psi_ecdh.run_receiver(["k", "m"], "127.0.0.1", srv.getsockname()[1])
    p.join()
    srv.close()
    assert res == {"k"} and p.exitcode == 0


# ---------- symetryczne nadprogowe PSI ----------

WLS = [
    ["a1", "a2", "wsp3", "wsp2a", "sub1"],
    ["b1", "wsp3", "wsp2a", "sub2"],
    ["c1", "c2", "wsp3", "sub1"],
]


@pytest.mark.parametrize("t", [2, 3])
def test_threshold_matches_ground_truth(t):
    key = secrets.token_bytes(32)
    res, st = psi_threshold.run_aggregator(WLS, key, t)
    assert res == psi_threshold.ground_truth(WLS, t)
    assert st["n_recovered"] == len(res)


def test_threshold_t3_hides_two_party_elements():
    res, _ = psi_threshold.run_aggregator(WLS, secrets.token_bytes(32), 3)
    assert res == {"wsp3": [0, 1, 2]}


def test_threshold_record_size_and_bytes():
    key = secrets.token_bytes(32)
    rec = psi_threshold._party_records(["abc"], 0, key, 2)
    assert len(rec) == psi_threshold.REC == 59
    _, st = psi_threshold.run_aggregator(WLS, key, 2)
    n_items = sum(len(w) for w in WLS)
    # każda strona: ramka (4 + 2 B id + 59 B * |lista|); ACK: 4 + 3 B
    assert st["bytes_recv"] == sum(4 + 2 + 59 * len(w) for w in WLS)
    assert st["bytes_sent"] == len(WLS) * 7
    assert st["n_buckets"] == len({x for w in WLS for x in w}) <= n_items


def _buckets(elems_per_party, key, t):
    b = {}
    for i, elems in enumerate(elems_per_party):
        r = psi_threshold._party_records(elems, i, key, t)
        for off in range(0, len(r), psi_threshold.REC):
            rec = r[off:off + psi_threshold.REC]
            zeta = int.from_bytes(rec[LABEL_BYTES:LABEL_BYTES + 2], "big")
            b.setdefault(rec[:LABEL_BYTES], {})[zeta] = int.from_bytes(
                rec[LABEL_BYTES + 2:], "big")
    return b


def test_aggregator_has_no_key_parameter():
    assert "key" not in inspect.signature(psi_threshold.aggregate).parameters


def test_corrupted_share_rejected():
    key = secrets.token_bytes(32)
    b = _buckets([["wsp3"]] * 3, key, 3)
    assert psi_threshold.aggregate(b, 3) == {"wsp3": [0, 1, 2]}
    lab = next(iter(b))
    b[lab][2] = (b[lab][2] + 1) % PRIME_321
    assert psi_threshold.aggregate(b, 3) == {}


def test_subthreshold_bucket_not_reconstructed():
    key = secrets.token_bytes(32)
    b = _buckets([["sub"], ["sub"], []], key, 3)  # t-1 = 2 udziały
    assert psi_threshold.aggregate(b, 3) == {}


def test_holder_vector_longer_than_threshold():
    key = secrets.token_bytes(32)
    b = _buckets([["x"], ["x"], ["x"], ["x"]], key, 2)
    assert psi_threshold.aggregate(b, 2) == {"x": [0, 1, 2, 3]}


# ---------- limit 36 B i suma kontrolna ----------

def test_element_limit_36_bytes():
    ok = "1" + "A" * 35
    assert len(ok.encode()) == psi_threshold.MAX_ELEM_BYTES == 36
    v = psi_threshold.encode_secret(ok)
    assert v < PRIME_321
    assert psi_threshold.decode_secret(v) == ok
    with pytest.raises(ValueError):
        psi_threshold.encode_secret(ok + "B")
    with pytest.raises(ValueError):
        psi_threshold.encode_secret("")


def test_largest_encoding_fits_field():
    # 40 B o wartości maksymalnej < 2^320 < P
    assert (1 << 320) - 1 < PRIME_321


def test_multibyte_utf8_counts_bytes():
    s = "ą" * 18  # 36 B w UTF-8
    assert psi_threshold.decode_secret(psi_threshold.encode_secret(s)) == s
    with pytest.raises(ValueError):
        psi_threshold.encode_secret(s + "a")


def test_bad_checksum_decodes_to_none():
    v = psi_threshold.encode_secret("adres")
    assert psi_threshold.decode_secret(v ^ 1) is None


# ---------- licznik w hmac_int ----------

def test_hmac_int_uses_incrementing_counter():
    key, msg, p = b"k" * 32, b"msg", PRIME_321
    need = (p.bit_length() + 7) // 8 + 8
    assert need > 32  # potrzebne co najmniej dwa bloki
    blocks = b"".join(hmac.new(key, msg + c.to_bytes(4, "big"),
                               hashlib.sha256).digest() for c in range(2))
    assert common.hmac_int(key, msg, p) == int.from_bytes(blocks[:need], "big") % p
    # stały licznik dawałby dwa identyczne bloki
    assert blocks[:32] != blocks[32:64]


def test_hmac_int_in_field_and_deterministic():
    a = common.hmac_int(b"k", b"m", common.MERSENNE_127)
    assert a == common.hmac_int(b"k", b"m", common.MERSENNE_127)
    assert 0 <= a < common.MERSENNE_127


def test_shamir_lagrange_roundtrip():
    p = PRIME_321
    coeffs = [12345, 678, 9]
    pts = [(x, common.shamir_eval(coeffs, x, p)) for x in (1, 4, 7)]
    assert common.lagrange_zero(pts, p) == 12345


# ---------- protokół liderowy ----------

def test_leader_matches_ground_truth():
    s0 = [f"lead_{i}" for i in range(20)] + ["wsp_a", "wsp_b", "raz"]
    dbs = [["wsp_a", "wsp_b", "x1"], ["wsp_a", "wsp_b", "raz"], ["wsp_a", "y1"]]
    for t in (2, 3):
        res, st = psi_leader.run_leader(s0, dbs, t)
        assert res == psi_leader.ground_truth(s0, dbs, t)
    # w dół: 48 B na element S_0 na stronę (+ prefiks ramki)
    assert st["bytes_sent"] == sum(4 + 48 * len(s0) for _ in dbs)


def test_leader_scope_limited_to_s0():
    dbs = [["poza_s0", "a"], ["poza_s0", "a"]]
    res, _ = psi_leader.run_leader(["a"], dbs, 2)
    assert res == {"a": [0, 1]}


def test_leader_downlink_record_size():
    assert psi_leader.DOWN_REC == 48 and psi_leader.UP_REC == 50


# ---------- siatka pomiarów ----------

def test_grid_seed_deterministic():
    s = experiment.grid_seed("m", 5, 1000, 3, 0)
    assert s == experiment.BASE_SEED + zlib.crc32(b"m|5|1000|3") % 10**6


def test_small_grid_point_both_protocols():
    for fn in (experiment.run_symmetric, experiment.run_leader):
        st = fn(4, 400, 3, seed=11)
        assert st["precision"] == st["recall"] == 1.0
        assert st["leaked_subthreshold"] == 0


# ---------- atak przy wspólnym K ----------

def test_shared_key_attack_recovers_all_subthreshold():
    wls = [["a", "w", "s1"], ["b", "w", "s2"], ["c", "w", "s1"]]
    universe = ["a", "b", "c", "w", "s1", "s2", "nieobecny"]
    row = ak.run(wls, universe, t=3)
    # bez K: tylko element u 3 stron; z K: wszystkie podprogowe z posiadaczami
    assert row["control_match_gt"] and row["control_leaked_sub"] == 0
    assert row["n_subthreshold"] == 5
    assert row["dict_recovered_sub"] == row["single_recovered_sub"] == 5
    assert row["dict_wrong"] == row["single_wrong"] == 0


def test_single_share_attack_needs_correct_key():
    key = secrets.token_bytes(32)
    b = ak.published_view([["tylko_u_mnie"], []], key, 2)
    assert ak.attack_single_share(b, key, 2) == {"tylko_u_mnie": [0]}
    assert ak.attack_single_share(b, secrets.token_bytes(32), 2) == {}


def test_ecdh_ristretto255_kanoniczne_punkty():
    """Wartości maskowane są poprawnymi punktami grupy rzędu pierwszego."""
    s = psi_ecdh._new_scalar()
    p = psi_ecdh._mask(s, psi_ecdh._hash_point("adres"))
    assert len(p) == psi_ecdh.REC == 32
    assert psi_ecdh._SODIUM.crypto_core_ristretto255_is_valid_point(p) == 1
    # komutatywność: a(bH) == b(aH)
    t = psi_ecdh._new_scalar()
    h = psi_ecdh._hash_point("x")
    assert psi_ecdh._mask(s, psi_ecdh._mask(t, h)) == psi_ecdh._mask(t, psi_ecdh._mask(s, h))
