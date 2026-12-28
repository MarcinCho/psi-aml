"""
psi_threshold.py — symetryczne nadprogowe wielostronne PSI ze śledzalnością,
przez TCP, z pomiarem faktycznej komunikacji.

Konstrukcja (rdzeń rodziny ET/ST-OT-MP-PSI [Yang i in., NDSS 2026]):
  1. Strony dzielą sesyjny klucz K (UPROSZCZENIE: modeluje wynik rozproszonego
     OPRF; w pełnym protokole K nie istnieje w całości u żadnej strony).
  2. Dla elementu x: etykieta b = HMAC_K("BUCKET"|x) — pseudolosowa, wspólna
     dla posiadaczy x, nieobliczalna dla nie-posiadaczy.
  3. Współczynniki wielomianu Shamira stopnia t-1 wyprowadzane z (K, b);
     wyraz wolny f_b(0) = x || SHA-256("CHK"|x)[:4] (element z sumą kontrolną).
     Strona j publikuje (b, j, f_b(j)).
  4. Agregator grupuje po b; dla >= t różnych udziałów interpoluje f_b(0),
     sprawdza sumę kontrolną -> odzyskuje x ORAZ listę posiadaczy (śledzalność).

AGREGATOR NIE ZNA K. To warunek konieczny: współczynniki zależą wyłącznie od
(K, b), więc posiadacz K odtwarza x z JEDNEGO udziału (y - sum a_k zeta^k).
Rolę agregatora pełni więc neutralny koordynator spoza grona posiadaczy K
(np. FIU); poprawność rekonstrukcji weryfikuje suma kontrolna, nie HMAC_K.

Rekord udziału: etykieta 16 B + współrzędna 2 B + udział 41 B = 59 B.
Elementy podprogowe: < t udziałów wobec agregatora bez K. Ukrycie jest
obliczeniowe (pseudolosowość współczynników z PRF_K), nie teorioinformacyjne,
bo wielomian jest deterministyczny; teorioinformacyjne byłoby przy losowych
współczynnikach uzgadnianych bez K (pełny ST-OT-MP-PSI z OPRF/OLE).
"""
import hashlib
import secrets
import time
from multiprocessing import Process

from common import (PRIME_321, SHARE_BYTES_321, LABEL_BYTES,
                    hmac_bytes, derive_coeffs, shamir_eval, lagrange_zero)
from net import TIMEOUT_S, CountingConn, serve_one, connect

REC = LABEL_BYTES + 2 + SHARE_BYTES_321  # 59 B
CHK_BYTES = 4
MAX_ELEM_BYTES = 36  # 36 + 4 B = 40 B = 320 bit < 2^321 - 9


def encode_secret(x: str) -> int:
    """x -> liczba z sumą kontrolną: bajty(x) || SHA-256("CHK"|x)[:4]."""
    raw = x.encode("utf-8")
    if not 0 < len(raw) <= MAX_ELEM_BYTES:
        raise ValueError(f"identyfikator musi mieć 1..{MAX_ELEM_BYTES} B: {x!r}")
    chk = hashlib.sha256(b"CHK|" + raw).digest()[:CHK_BYTES]
    return int.from_bytes(raw + chk, "big")


def decode_secret(v: int):
    """Odwrotność encode_secret; None, gdy suma kontrolna się nie zgadza."""
    n = (v.bit_length() + 7) // 8
    if n <= CHK_BYTES or n > MAX_ELEM_BYTES + CHK_BYTES:
        return None
    b = v.to_bytes(n, "big")
    raw, chk = b[:-CHK_BYTES], b[-CHK_BYTES:]
    if hashlib.sha256(b"CHK|" + raw).digest()[:CHK_BYTES] != chk:
        return None
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return None


def _party_records(watchlist, party_idx, key, t):
    """Udziały strony party_idx (współrzędna zeta = party_idx + 1)."""
    zeta = party_idx + 1
    out = []
    for x in watchlist:
        label = hmac_bytes(key, b"BUCKET|" + x.encode(), LABEL_BYTES)
        coeffs = derive_coeffs(key, label, encode_secret(x), t, PRIME_321)
        y = shamir_eval(coeffs, zeta, PRIME_321)
        out.append(label + zeta.to_bytes(2, "big") + y.to_bytes(SHARE_BYTES_321, "big"))
    return b"".join(out)


def _party_proc(watchlist, party_idx, key, t, host, port):
    payload = _party_records(watchlist, party_idx, key, t)
    conn = connect(host, port)
    conn.send_msg(party_idx.to_bytes(2, "big") + payload)
    conn.recv_msg()  # ACK — domyka sesję
    conn.close()


def aggregate(buckets, t):
    """Rekonstrukcja po stronie agregatora. Celowo BEZ parametru klucza K.

    buckets = {etykieta: {zeta: udział}}. Dla >= t udziałów interpoluje f(0)
    i przyjmuje wynik tylko przy zgodnej sumie kontrolnej (odrzuca kolizje
    etykiet i uszkodzone udziały). Zwraca {element: sorted(posiadacze)}.
    """
    result = {}
    for shares in buckets.values():
        if len(shares) >= t:
            pts = sorted(shares.items())[:t]
            elem = decode_secret(lagrange_zero(pts, PRIME_321))
            if elem is not None:
                result[elem] = sorted(z - 1 for z in shares)
    return result


def run_aggregator(watchlists, key, t, host="127.0.0.1", port=0, start=None):
    """Uruchamia n stron jako osobne procesy; agreguje udziały i rekonstruuje.

    Klucz K trafia wyłącznie do procesów stron (_party_proc); kod agregatora
    (pętla zbierania + aggregate) go nie używa. `start` (siec.py): funkcja, która
    uruchamia strony na innych maszynach zamiast procesów lokalnych (key=None).

    Zwraca (result, stats): result = {element: sorted(posiadacze)},
    stats = czasy faz + bajty zmierzone na gniazdach agregatora.
    """
    n = len(watchlists)
    srv = serve_one(host, port)
    srv.settimeout(TIMEOUT_S)  # strona mogła paść przed połączeniem
    port = srv.getsockname()[1]

    t0 = time.perf_counter()
    procs = [Process(target=_party_proc, args=(watchlists[i], i, key, t, host, port),
                     daemon=True)
             for i in range(n)] if start is None else []
    for p in procs:
        p.start()
    if start:
        start()

    buckets = {}
    bytes_recv = bytes_sent = 0
    conns = []
    for _ in range(n):
        sock, _ = srv.accept()
        conn = CountingConn(sock)
        conns.append(conn)
        data = conn.recv_msg()
        body = data[2:]
        for off in range(0, len(body), REC):
            rec = body[off:off + REC]
            label = rec[:LABEL_BYTES]
            zeta = int.from_bytes(rec[LABEL_BYTES:LABEL_BYTES + 2], "big")
            y = int.from_bytes(rec[LABEL_BYTES + 2:], "big")
            buckets.setdefault(label, {})[zeta] = y
    t1 = time.perf_counter()  # koniec fazy zbierania

    result = aggregate(buckets, t)  # agregator dostaje tylko udziały, bez K
    t2 = time.perf_counter()  # koniec rekonstrukcji

    for conn in conns:
        conn.send_msg(b"ACK")
        bytes_recv += conn.bytes_recv
        bytes_sent += conn.bytes_sent
        conn.close()
    for p in procs:
        p.join()
    srv.close()

    stats = {"time_collect_s": t1 - t0, "time_reconstruct_s": t2 - t1,
             "time_total_s": time.perf_counter() - t0,
             "bytes_recv": bytes_recv, "bytes_sent": bytes_sent,
             "n_buckets": len(buckets), "n_recovered": len(result)}
    return result, stats


def ground_truth(watchlists, t):
    """Wynik oczekiwany, policzony wprost z list, do sprawdzania protokołu."""
    holders = {}
    for i, watchlist in enumerate(watchlists):
        for x in set(watchlist):
            holders.setdefault(x, []).append(i)
    return {x: parties for x, parties in holders.items() if len(parties) >= t}


def example():
    watchlists = [["adres_1", "adres_2", "adres_3"], ["adres_2", "adres_3"], ["adres_3", "adres_4"]]
    for t in (2, 3):
        result, stats = run_aggregator(watchlists, secrets.token_bytes(32), t)
        assert result == ground_truth(watchlists, t)
        print(f"t={t}: {result}, odebrano {stats['bytes_recv']} B")


if __name__ == "__main__":
    example()
